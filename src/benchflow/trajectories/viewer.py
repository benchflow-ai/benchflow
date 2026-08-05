"""Trajectory viewer — renders Claude Code stream-json as HTML.

Works directly with raw turn*.txt files. No ATIF conversion.
"""

import html
import json
import sys
from pathlib import Path

_THINKING_PREVIEW = 600  # max chars for thinking block preview
_ARGS_PREVIEW = 300  # max chars for tool args display
_CONTENT_PREVIEW = 200  # max chars for write/agent content preview
_RESULT_PREVIEW = 300  # max chars for result summary
_SUMMARY_PREVIEW = 120  # short preview in collapsed <summary> labels


def render_turn(events: list[dict], turn_number: int, prompt: str = "") -> str:
    """Render one turn's events as HTML blocks."""
    blocks = []

    # Prompt
    if prompt:
        blocks.append(
            f'<div class="step prompt">'
            f'<div class="step-header"><span class="label prompt">PROMPT (turn {turn_number})</span></div>'
            f'<div class="msg">{html.escape(prompt)}</div>'
            f"</div>"
        )

    # Group: thinking → text → tool_use → tool_result → thinking → ...
    pending_thinking = ""
    pending_text = ""

    for event in events:
        etype = event.get("type", "")

        if etype == "assistant":
            for block in event.get("message", {}).get("content", []):
                btype = block.get("type", "")

                if btype == "thinking":
                    pending_thinking += block.get("thinking", "")

                elif btype == "text":
                    pending_text += block.get("text", "")

                elif btype == "tool_use":
                    # Emit accumulated thinking+text, then the tool call
                    parts = []
                    if pending_thinking:
                        parts.append(
                            f'<div class="thinking">{html.escape(pending_thinking[:_THINKING_PREVIEW])}'
                            f"{'...' if len(pending_thinking) > _THINKING_PREVIEW else ''}</div>"
                        )
                        pending_thinking = ""
                    if pending_text:
                        parts.append(
                            f'<div class="msg">{html.escape(pending_text)}</div>'
                        )
                        pending_text = ""

                    name = html.escape(block.get("name", ""))
                    args = block.get("input", {})
                    # Format args nicely
                    if name == "Bash":
                        arg_display = html.escape(args.get("command", ""))
                    elif name in ("Read", "Write", "Edit"):
                        arg_display = html.escape(
                            args.get("file_path", args.get("path", ""))
                        )
                        if name == "Write" and "content" in args:
                            content_preview = args["content"][:_CONTENT_PREVIEW]
                            arg_display += f"\n{html.escape(content_preview)}{'...' if len(args['content']) > _CONTENT_PREVIEW else ''}"
                    elif name == "Agent":
                        arg_display = html.escape(
                            str(args.get("prompt", ""))[:_CONTENT_PREVIEW]
                        )
                    else:
                        arg_display = html.escape(
                            json.dumps(args, indent=2)[:_ARGS_PREVIEW]
                        )

                    parts.append(
                        f'<div class="tool">'
                        f'<span class="tool-name">{name}</span>'
                        f'<pre class="tool-args">{arg_display}</pre>'
                        f"</div>"
                    )

                    blocks.append(f'<div class="step agent">{"".join(parts)}</div>')

        elif etype == "user":
            content = event.get("message", {}).get("content", "")
            if isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_result":
                        raw = str(block.get("content", ""))[:500]
                        # Detect binary
                        printable = sum(
                            1 for c in raw if c.isprintable() or c in "\n\t"
                        )
                        if len(raw) > 20 and printable / len(raw) < 0.7:
                            display = "[binary content]"
                        else:
                            display = html.escape(raw[:400])
                        blocks.append(
                            f'<div class="step output"><pre>{display}</pre></div>'
                        )

        elif etype == "result":
            # Final summary
            cost = event.get("total_cost_usd", 0)
            turns = event.get("num_turns", "?")
            result_text = html.escape(event.get("result", "")[:_RESULT_PREVIEW])
            blocks.append(
                f'<div class="step result">'
                f'<div class="step-header"><span class="label result">RESULT</span>'
                f'<span class="meta-inline">turns={turns} cost=${cost:.4f}</span></div>'
                f'<div class="msg">{result_text}</div>'
                f"</div>"
            )

    # Flush remaining text
    if pending_thinking or pending_text:
        parts = []
        if pending_thinking:
            parts.append(
                f'<div class="thinking">{html.escape(pending_thinking[:_THINKING_PREVIEW])}</div>'
            )
        if pending_text:
            parts.append(f'<div class="msg">{html.escape(pending_text)}</div>')
        blocks.append(f'<div class="step agent">{"".join(parts)}</div>')

    return "\n".join(blocks)


# Sentinel HTML returned by render_rollout when a directory holds no trajectory
# files. serve() keys off it to fail fast instead of writing/serving a blank page.
_NO_TRAJECTORIES_HTML = "<p>No trajectory files found</p>"


def render_rollout(rollout_dir: Path, prompts: list[str] | None = None) -> str:
    """Render a full trial (multiple turns) as HTML.

    Auto-detects format:
    - turn*.txt → Claude Code stream-json
    - trajectory/acp_trajectory.jsonl → ACP session events
    - prompts.json → used for prompt labels if available
    """
    # Try loading prompts from prompts.json if not provided. A corrupt file is
    # auxiliary (it only supplies prompt labels) — degrade to default labels
    # rather than crashing the whole view with a raw JSONDecodeError traceback.
    if prompts is None and (rollout_dir / "prompts.json").exists():
        try:
            prompts = json.loads((rollout_dir / "prompts.json").read_text())
        except (json.JSONDecodeError, OSError):
            prompts = None

    # Auto-detect format
    turn_files = sorted(rollout_dir.glob("turn*.txt"))
    acp_traj = rollout_dir / "trajectory" / "acp_trajectory.jsonl"

    if not turn_files and acp_traj.exists():
        return _render_acp_trajectory(rollout_dir, acp_traj, prompts)

    if not turn_files:
        # The given dir has no trajectory of its own. If it's a job directory
        # (the natural value from `eval run`'s "Artifacts:" line), point at its
        # rollout subdirectories instead of showing a blank page.
        try:
            rollouts = sorted(
                d.name
                for d in rollout_dir.iterdir()
                if d.is_dir()
                and (
                    any(d.glob("turn*.txt"))
                    or (d / "trajectory" / "acp_trajectory.jsonl").exists()
                )
            )
        except OSError:
            rollouts = []
        if rollouts:
            items = "".join(f"<li><code>{html.escape(r)}</code></li>" for r in rollouts)
            return (
                f"<p>No trajectory here — <code>{html.escape(rollout_dir.name)}</code> "
                f"looks like a job directory with {len(rollouts)} rollout(s). "
                f"View one with <code>bench eval view {html.escape(rollout_dir.name)}/"
                f"&lt;rollout&gt;</code>:</p><ul>{items}</ul>"
            )
        return _NO_TRAJECTORIES_HTML

    # Default prompts
    if prompts is None:
        prompts = [
            f"(turn {i + 1} prompt — not captured in stream)"
            for i in range(len(turn_files))
        ]

    # Pad prompts if fewer than turns
    while len(prompts) < len(turn_files):
        prompts.append("")

    # Extract session info from first turn
    def _parse_jsonl(text: str) -> list[dict]:
        events = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events

    first_events = _parse_jsonl(turn_files[0].read_text())
    sys_event = next((e for e in first_events if e.get("type") == "system"), {})
    total_cost = 0
    total_turns_count = 0

    all_blocks = []
    for i, tf in enumerate(turn_files):
        events = _parse_jsonl(tf.read_text())
        all_blocks.append(render_turn(events, i + 1, prompts[i]))
        for e in events:
            if e.get("type") == "result":
                total_cost += e.get("total_cost_usd", 0)
                total_turns_count += e.get("num_turns", 0)

    # `or "?"` (not just a .get default): a present-but-null value in the
    # stream-json (e.g. "session_id": null) bypasses the default and would crash
    # html.escape() / the [:16] slice below with a raw TypeError.
    session_id = str(sys_event.get("session_id") or "?")
    model = str(sys_event.get("model") or "?")
    version = str(sys_event.get("claude_code_version") or "?")

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>benchflow — {rollout_dir.name}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9; padding: 20px; max-width: 960px; margin: 0 auto; }}
.header {{ border-bottom: 1px solid #30363d; padding-bottom: 16px; margin-bottom: 24px; }}
.header h1 {{ font-size: 20px; color: #f0f6fc; margin-bottom: 8px; }}
.meta {{ display: flex; gap: 12px; flex-wrap: wrap; font-size: 13px; color: #8b949e; }}
.meta span {{ background: #161b22; padding: 4px 10px; border-radius: 6px; border: 1px solid #30363d; }}
.step {{ margin-bottom: 4px; padding: 10px 14px; border-radius: 6px; }}
.step.prompt {{ background: #0d1f3c; border: 1px solid #1f3a5f; margin-bottom: 12px; }}
.step.agent {{ background: #161b22; border: 1px solid #30363d; }}
.step.output {{ background: #0d1117; border-left: 3px solid #238636; padding: 6px 14px; }}
.step.output pre {{ color: #7ee787; font-size: 12px; white-space: pre-wrap; word-break: break-word; }}
.step.result {{ background: #1a2f1a; border: 1px solid #238636; margin-top: 12px; }}
.step-header {{ display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }}
.label {{ padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 11px; text-transform: uppercase; }}
.label.prompt {{ background: #1f3a5f; color: #58a6ff; }}
.label.result {{ background: #1a2f1a; color: #3fb950; }}
.meta-inline {{ font-size: 12px; color: #8b949e; }}
.msg {{ font-size: 14px; line-height: 1.6; white-space: pre-wrap; word-break: break-word; }}
.thinking {{ font-size: 13px; color: #8b949e; font-style: italic; margin-bottom: 6px; padding: 8px; background: #0d1117; border-radius: 4px; border-left: 3px solid #484f58; }}
.tool {{ margin-bottom: 4px; }}
.tool-name {{ background: #2d333b; color: #f0883e; padding: 2px 8px; border-radius: 4px; font-family: monospace; font-size: 13px; font-weight: 600; }}
.tool-args {{ margin-top: 4px; font-size: 12px; color: #c9d1d9; background: #0d1117; padding: 8px; border-radius: 4px; white-space: pre-wrap; word-break: break-word; }}
.turn-divider {{ border-top: 2px solid #30363d; margin: 20px 0; padding-top: 8px; }}
</style>
</head>
<body>
<div class="header">
<h1>{html.escape(rollout_dir.name)}</h1>
<div class="meta">
<span>model: {html.escape(model)}</span>
<span>session: {html.escape(session_id[:16])}...</span>
<span>claude code: {html.escape(version)}</span>
<span>turns: {len(turn_files)}</span>
<span>total cost: ${total_cost:.4f}</span>
</div>
</div>
{_join_with_divider(all_blocks)}
</body>
</html>"""


def _render_acp_trajectory(
    rollout_dir: Path, acp_path: Path, prompts: list[str] | None
) -> str:
    """Render an ACP trajectory JSONL file as HTML."""
    # Skip malformed/truncated lines (mirroring _parse_jsonl for turn files) so a
    # single bad line does not abort the view with a raw JSONDecodeError.
    events = []
    for line in acp_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    # Load result.json for metadata; a corrupt file degrades to no metadata
    # rather than crashing.
    result_data = {}
    result_path = rollout_dir / "result.json"
    if result_path.exists():
        try:
            result_data = json.loads(result_path.read_text())
        except (json.JSONDecodeError, OSError):
            result_data = {}

    blocks = []

    # Show prompts at top only if trajectory has no inline user_message events
    has_inline_prompts = any(e.get("type") == "user_message" for e in events)
    if not has_inline_prompts:
        for i, prompt in enumerate(prompts or []):
            blocks.append(
                f'<div class="step prompt">'
                f'<div class="step-header"><span class="label prompt">PROMPT {i + 1}</span></div>'
                f'<div class="msg">{html.escape(prompt[:500])}</div>'
                f"</div>"
            )

    # Show events
    prompt_counter = 0
    for event in events:
        etype = event.get("type", "")
        if etype == "user_message":
            prompt_counter += 1
            text = html.escape(event.get("text", ""))
            blocks.append(
                f'<div class="step prompt">'
                f'<div class="step-header"><span class="label prompt">PROMPT {prompt_counter}</span></div>'
                f'<div class="msg">{text[:500]}</div>'
                f"</div>"
            )
        elif etype == "tool_call":
            kind = html.escape(event.get("kind", ""))
            title = html.escape(event.get("title", ""))
            status = event.get("status", "")
            blocks.append(
                f'<div class="step agent">'
                f'<div class="tool"><span class="tool-name">{kind}</span> {title}</div>'
                f'<div class="metrics">{status}</div>'
                f"</div>"
            )
        elif etype == "agent_message":
            text = html.escape(event.get("text", ""))
            blocks.append(
                f'<div class="step agent"><div class="msg">{text[:500]}</div></div>'
            )
        elif etype == "agent_thought":
            text = html.escape(event.get("text", ""))
            blocks.append(
                f'<div class="step agent"><div class="thinking">{text[:500]}</div></div>'
            )

    # Result summary
    if result_data:
        agent = html.escape(result_data.get("agent_name", "?"))
        rewards = result_data.get("rewards", {})
        n_tools = result_data.get("n_tool_calls", 0)
        n_prompts = result_data.get("n_prompts", 0)
        blocks.append(
            f'<div class="step result">'
            f'<div class="step-header"><span class="label result">RESULT</span></div>'
            f'<div class="msg">Agent: {agent} | Rewards: {rewards} | '
            f"Tool calls: {n_tools} | Prompts: {n_prompts}</div>"
            f"</div>"
        )

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>benchflow — {html.escape(rollout_dir.name)}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, sans-serif; background: #0d1117; color: #c9d1d9; padding: 20px; max-width: 960px; margin: 0 auto; }}
.header {{ border-bottom: 1px solid #30363d; padding-bottom: 16px; margin-bottom: 24px; }}
.header h1 {{ font-size: 20px; color: #f0f6fc; }}
.step {{ margin-bottom: 4px; padding: 10px 14px; border-radius: 6px; }}
.step.prompt {{ background: #0d1f3c; border: 1px solid #1f3a5f; margin-bottom: 12px; }}
.step.agent {{ background: #161b22; border: 1px solid #30363d; }}
.step.result {{ background: #1a2f1a; border: 1px solid #238636; margin-top: 12px; }}
.step-header {{ margin-bottom: 6px; }}
.label {{ padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 11px; text-transform: uppercase; }}
.label.prompt {{ background: #1f3a5f; color: #58a6ff; }}
.label.result {{ background: #1a2f1a; color: #3fb950; }}
.msg {{ font-size: 14px; line-height: 1.6; white-space: pre-wrap; word-break: break-word; }}
.thinking {{ font-size: 13px; color: #8b949e; font-style: italic; padding: 8px; background: #0d1117; border-radius: 4px; border-left: 3px solid #484f58; }}
.tool {{ margin-bottom: 4px; }}
.tool-name {{ background: #2d333b; color: #f0883e; padding: 2px 8px; border-radius: 4px; font-family: monospace; font-size: 13px; font-weight: 600; }}
.metrics {{ font-size: 11px; color: #484f58; margin-top: 4px; }}
</style></head><body>
<div class="header"><h1>{html.escape(rollout_dir.name)}</h1></div>
{"".join(blocks)}
</body></html>"""


def _find_trial_dir(path: Path) -> Path:
    """Locate the trial directory that owns a trajectory file.

    Trajectory files normally live in ``<trial>/trajectory/*.jsonl`` while
    ``result.json``/``prompts.json`` sit one level up in the trial root. Walk
    up at most one level to find them.
    """
    for cand in (path.parent, path.parent.parent):
        if (cand / "result.json").exists() or (cand / "prompts.json").exists():
            return cand
    return path.parent


def render_jsonl_file(path: Path, prompts: list[str] | None = None) -> str:
    """Render a single trajectory ``.jsonl`` file as HTML.

    Routes by filename: ``llm_trajectory.jsonl`` (raw LiteLLM HTTP captures,
    OpenAI Chat Completions shape) and ``acp_trajectory.jsonl`` (high-level
    ACP events) each have their own renderer. Any other ``.jsonl`` is treated
    as a raw LLM capture.
    """
    trial_dir = _find_trial_dir(path)
    if path.name == "acp_trajectory.jsonl":
        return _render_acp_trajectory(trial_dir, path, prompts)
    return _render_llm_trajectory(trial_dir, path, prompts)


def _stringify_content(content) -> str:
    """Flatten an OpenAI message ``content`` (str | list of parts) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    out.append(part.get("text", ""))
                else:
                    out.append(json.dumps(part, ensure_ascii=False))
            else:
                out.append(str(part))
        return "\n".join(out)
    return str(content)


def _msg_preview(msg: dict) -> str:
    """One-line preview for a message's collapsed <summary>."""
    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        names = ", ".join(
            str((tc.get("function") or {}).get("name", "?")) for tc in tool_calls
        )
        return f"[{len(tool_calls)} tool_call → {names}]"
    text = _stringify_content(msg.get("content")).strip().replace("\n", " ")
    return text[:_SUMMARY_PREVIEW] + ("…" if len(text) > _SUMMARY_PREVIEW else "")


def _details(summary: str, inner: str, open_attr: bool = False, cls: str = "") -> str:
    """A native collapsible <details> block (no JS needed)."""
    open_flag = " open" if open_attr else ""
    class_attr = f' class="{cls}"' if cls else ""
    return (
        f"<details{class_attr}{open_flag}><summary>{summary}</summary>"
        f"{inner}</details>"
    )


def _render_llm_message(msg: dict) -> str:
    """Render one request message as a collapsible block with full content."""
    role = msg.get("role", "?")
    inner = []
    tool_call_id = msg.get("tool_call_id")
    if tool_call_id is not None:
        inner.append(
            '<div class="kv"><span class="k">tool_call_id</span>'
            f'<span class="v">{html.escape(str(tool_call_id))}</span></div>'
        )
    name = msg.get("name")
    if name:
        inner.append(
            '<div class="kv"><span class="k">name</span>'
            f'<span class="v">{html.escape(str(name))}</span></div>'
        )
    content_text = _stringify_content(msg.get("content"))
    if content_text:
        inner.append(f'<pre class="full">{html.escape(content_text)}</pre>')
    for tc in msg.get("tool_calls", []) or []:
        fn = tc.get("function", {}) or {}
        inner.append(
            '<div class="kv"><span class="k">tool_call</span>'
            f' <span class="tool-name">{html.escape(str(fn.get("name", "?")))}</span>'
            f' <span class="muted">{html.escape(str(tc.get("id", "")))}</span></div>'
        )
        inner.append(f'<pre class="full">{html.escape(str(fn.get("arguments", "")))}</pre>')
    summary = (
        f'<span class="role {html.escape(role)}">{html.escape(role)}</span> '
        f'<span class="muted">{html.escape(_msg_preview(msg))}</span>'
    )
    return _details(summary, "".join(inner), cls="msg-block")


def _render_llm_trajectory(
    rollout_dir: Path, llm_path: Path, prompts: list[str] | None
) -> str:
    """Render a LiteLLM LLM trajectory JSONL (raw HTTP captures) as full HTML.

    Each line is one request→response exchange in OpenAI Chat Completions
    shape. Everything is shown verbatim — the complete system prompt, every
    message in the accumulated history, the full tool definitions, the
    model's reasoning_content, tool results, and per-exchange token usage.
    Long sections live behind <details> so the page stays navigable; expand
    on demand.
    """
    exchanges = [
        json.loads(line)
        for line in llm_path.read_text().splitlines()
        if line.strip()
    ]

    result_data = {}
    result_path = rollout_dir / "result.json"
    if result_path.exists():
        result_data = json.loads(result_path.read_text())

    blocks = []
    total_prompt = 0
    total_completion = 0

    for idx, ex in enumerate(exchanges, 1):
        request = ex.get("request", {}) or {}
        response = ex.get("response", {}) or {}
        body = request.get("body", {}) or {}
        resp_body = response.get("body", {}) if isinstance(response, dict) else {}
        usage = resp_body.get("usage", {}) or {}
        prompt_tok = usage.get("prompt_tokens") or 0
        comp_tok = usage.get("completion_tokens") or 0
        total_prompt += prompt_tok
        total_completion += comp_tok

        model = html.escape(str(body.get("model", "?")))
        status = response.get("status_code", "?")
        dur = ex.get("duration_ms", "?")

        inner = []

        # Request params (everything in body except messages/tools/input).
        # `input` is LiteLLM's Responses-style echo of `messages` minus the
        # system message — pure redundancy, so exclude it to avoid confusion.
        req_meta = {
            k: v for k, v in body.items() if k not in ("messages", "tools", "input")
        }
        if req_meta:
            inner.append(
                _details(
                    '<span class="sec">request</span>',
                    f'<pre class="full">{html.escape(json.dumps(req_meta, indent=2, ensure_ascii=False))}</pre>',
                    open_attr=True,
                    cls="section",
                )
            )

        # Tools — full definitions, collapsed (large, stable across turns).
        tools = body.get("tools", []) or []
        if tools:
            inner.append(
                _details(
                    '<span class="sec">tools</span> '
                    f'<span class="muted">({len(tools)})</span>',
                    f'<pre class="full">{html.escape(json.dumps(tools, indent=2, ensure_ascii=False))}</pre>',
                    cls="section",
                )
            )

        # Messages — full accumulated history incl. system, each folded.
        messages = body.get("messages", []) or []
        if messages:
            mblocks = "".join(_render_llm_message(m) for m in messages)
            inner.append(
                _details(
                    '<span class="sec">messages</span> '
                    f'<span class="muted">({len(messages)})</span>',
                    mblocks,
                    open_attr=True,
                    cls="section",
                )
            )

        # Response — assistant output, expanded by default.
        rinner = []
        choices = resp_body.get("choices", []) or []
        if choices:
            msg = choices[0].get("message", {}) or {}
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning:
                rinner.append(
                    _details(
                        '<span class="role thinking">reasoning</span>',
                        f'<pre class="full thinking-pre">{html.escape(str(reasoning))}</pre>',
                        cls="section",
                    )
                )
            content_text = _stringify_content(msg.get("content"))
            if content_text:
                rinner.append(
                    '<div class="kv"><span class="role assistant">content</span></div>'
                    f'<pre class="full">{html.escape(content_text)}</pre>'
                )
            for tc in msg.get("tool_calls", []) or []:
                fn = tc.get("function", {}) or {}
                rinner.append(
                    '<div class="kv"><span class="role tool">tool_call</span>'
                    f' <span class="tool-name">{html.escape(str(fn.get("name", "?")))}</span>'
                    f' <span class="muted">{html.escape(str(tc.get("id", "")))}</span></div>'
                    f'<pre class="full">{html.escape(str(fn.get("arguments", "")))}</pre>'
                )
            finish = choices[0].get("finish_reason")
            if finish:
                rinner.append(
                    '<div class="kv"><span class="k">finish_reason</span>'
                    f'<span class="v">{html.escape(str(finish))}</span></div>'
                )
        if usage:
            rinner.append(
                '<div class="kv"><span class="k">usage</span>'
                f'<span class="v">{html.escape(json.dumps(usage, ensure_ascii=False))}</span></div>'
            )
        inner.append(
            _details(
                '<span class="sec">response</span>',
                "".join(rinner),
                open_attr=True,
                cls="section",
            )
        )

        summary = (
            f"exchange {idx} · {model} · HTTP {status} · {dur} ms · "
            f"in={prompt_tok} out={comp_tok}"
        )
        blocks.append(
            _details(html.escape(summary), "".join(inner), open_attr=True, cls="exchange")
        )

    # Result summary
    if result_data:
        agent = html.escape(str(result_data.get("agent_name", "?")))
        rewards = result_data.get("rewards", {})
        n_tools = result_data.get("n_tool_calls", 0)
        blocks.append(
            '<div class="step result">'
            '<div class="step-header"><span class="label result">RESULT</span></div>'
            f'<div class="msg">Agent: {agent} | Rewards: {rewards} | '
            f"Tool calls: {n_tools}</div></div>"
        )

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>benchflow — {html.escape(llm_path.name)}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9; padding: 20px; max-width: 1080px; margin: 0 auto; }}
.header {{ border-bottom: 1px solid #30363d; padding-bottom: 16px; margin-bottom: 24px; }}
.header h1 {{ font-size: 20px; color: #f0f6fc; margin-bottom: 8px; }}
.meta {{ display: flex; gap: 12px; flex-wrap: wrap; font-size: 13px; color: #8b949e; }}
.meta span {{ background: #161b22; padding: 4px 10px; border-radius: 6px; border: 1px solid #30363d; }}
details {{ margin: 6px 0; background: #161b22; border: 1px solid #30363d; border-radius: 6px; }}
details > summary {{ cursor: pointer; padding: 8px 12px; font-size: 13px; color: #c9d1d9; user-select: none; }}
details[open] > summary {{ border-bottom: 1px solid #30363d; margin-bottom: 6px; }}
details.exchange {{ background: #0d1117; }}
details.exchange > summary {{ font-weight: 600; color: #f0f6fc; background: #161b22; }}
details.section {{ margin: 6px 12px; background: #0d1117; }}
details.msg-block {{ margin: 4px 12px; background: #0d1117; border-left: 3px solid #30363d; }}
details.msg-block > summary {{ font-size: 12px; }}
.sec {{ color: #58a6ff; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: .5px; }}
.role {{ font-family: monospace; font-size: 11px; font-weight: 600; padding: 1px 6px; border-radius: 4px; text-transform: uppercase; }}
.role.system {{ background: #2d333b; color: #79c0ff; }}
.role.user {{ background: #1f3a5f; color: #58a6ff; }}
.role.assistant {{ background: #1a2f1a; color: #3fb950; }}
.role.tool {{ background: #3b2a1a; color: #f0883e; }}
.role.thinking {{ background: #2a1f3a; color: #bc8cff; font-style: italic; }}
.muted {{ color: #8b949e; }}
.kv {{ display: flex; gap: 8px; align-items: baseline; padding: 2px 12px; font-size: 12px; }}
.kv .k {{ color: #8b949e; min-width: 90px; }}
.kv .v {{ color: #c9d1d9; word-break: break-word; }}
.tool-name {{ background: #2d333b; color: #f0883e; padding: 1px 6px; border-radius: 4px; font-family: monospace; font-size: 11px; font-weight: 600; }}
pre.full {{ font-size: 12px; color: #c9d1d9; background: #010409; padding: 10px 12px; margin: 4px 12px; border-radius: 4px; white-space: pre-wrap; word-break: break-word; max-height: 600px; overflow: auto; }}
pre.full.thinking-pre {{ color: #bc8cff; font-style: italic; border-left: 3px solid #484f58; }}
.step.result {{ background: #1a2f1a; border: 1px solid #238636; border-radius: 6px; padding: 10px 14px; margin-top: 16px; }}
.step-header {{ margin-bottom: 6px; }}
.label {{ padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 11px; text-transform: uppercase; }}
.label.result {{ background: #1a2f1a; color: #3fb950; }}
.msg {{ font-size: 14px; line-height: 1.6; white-space: pre-wrap; word-break: break-word; }}
</style></head><body>
<div class="header">
<h1>{html.escape(llm_path.name)}</h1>
<div class="meta">
<span>exchanges: {len(exchanges)}</span>
<span>prompt tokens: {total_prompt}</span>
<span>completion tokens: {total_completion}</span>
</div>
</div>
{"".join(blocks)}
</body></html>"""


def _join_with_divider(blocks: list[str]) -> str:
    return '<div class="turn-divider"></div>'.join(blocks)


def serve(
    rollout_path: str, port: int = 8888, prompts: list[str] | None = None
) -> None:
    """Serve a trial directory or a single trajectory .jsonl file as a web page."""
    from http.server import HTTPServer, SimpleHTTPRequestHandler

    path = Path(rollout_path)

    if path.is_file() and path.suffix == ".jsonl":
        html_content = render_jsonl_file(path, prompts)
        out_dir = path.parent
    elif path.is_dir():
        html_content = render_rollout(path, prompts)
        if html_content == _NO_TRAJECTORIES_HTML:
            # Don't write a blank trajectory.html into an unrelated directory or
            # start a server for nothing — fail fast like the not-a-directory path.
            print(f"No trajectories found in {path}")
            sys.exit(1)
        out_dir = path
    else:
        if not path.exists():
            print(
                f"路径不存在: {path}\n"
                "  (检查路径拼写,或 SynologyDrive 按需同步是否已完成下载)"
            )
            sys.exit(1)
        print(f"类型不支持(需为目录或 .jsonl 文件): {path}")
        sys.exit(1)

    (out_dir / "trajectory.html").write_text(html_content)

    print(f"Trajectory viewer: http://localhost:{port}")
    print(f"Trial: {path}")
    print("Press Ctrl+C to stop\n")

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html_content.encode())

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("localhost", port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


def _write_trajectory_html(jsonl_path: Path) -> Path:
    """Render one trajectory .jsonl to a sibling .html and return its path."""
    html_content = render_jsonl_file(jsonl_path)
    out = jsonl_path.with_suffix(".html")
    out.write_text(html_content)
    return out


def _write_trajectory_json(jsonl_path: Path) -> Path:
    """把一个 trajectory .jsonl（每行一个紧凑 JSON）格式化为同名 .json 数组。

    便于在 IDE 中折叠/展开阅读——原始 .jsonl 每行是一个紧凑单行 JSON，
    而 llm_trajectory 单行可包含整个请求历史，不可读。
    """
    records = [
        json.loads(line)
        for line in jsonl_path.read_text().splitlines()
        if line.strip()
    ]
    out = jsonl_path.with_suffix(".json")
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    return out


def _find_trajectory_jsonls(root: Path) -> list[Path]:
    """All ``*.jsonl`` inside directories named ``trajectory`` under ``root``.

    Matches ``<root>/trajectory/*.jsonl`` (root is a rollout) and
    ``<root>/**/trajectory/*.jsonl`` (root is a run/job directory). Files in
    sibling folders such as ``agent/`` are intentionally excluded.
    """
    traj_dirs: list[Path] = []
    if root.name == "trajectory" and root.is_dir():
        traj_dirs.append(root)
    traj_dirs.extend(p for p in root.rglob("trajectory") if p.is_dir())
    files: list[Path] = []
    for td in sorted(set(traj_dirs)):
        files.extend(td.glob("*.jsonl"))
    return sorted(set(files))


def _resolve_trajectory_files(target: str) -> list[Path]:
    """Resolve ``target`` to the list of trajectory ``.jsonl`` files to render.

    Shared by :func:`generate_html` and :func:`generate_json` so both produce
    artifacts for the same set of files. A ``.jsonl`` file maps to itself; a
    directory maps to every ``.jsonl`` inside ``trajectory/`` folders beneath
    it. Files outside ``trajectory/`` (``agent/acp_trajectory.jsonl``,
    ``results.jsonl``, ``rewards.jsonl``) are skipped.
    """
    path = Path(target)
    if path.is_file() and path.suffix == ".jsonl":
        return [path]
    if path.is_dir():
        traj_files = _find_trajectory_jsonls(path)
        if not traj_files:
            print(f"No trajectory/*.jsonl files under {path}")
            sys.exit(1)
        return traj_files
    if not path.exists():
        print(
            f"路径不存在: {path}\n"
            "  (检查路径拼写,或 SynologyDrive 按需同步是否已完成下载)"
        )
        sys.exit(1)
    print(f"类型不支持(需为目录或 .jsonl 文件): {path}")
    sys.exit(1)


def generate_html(target: str) -> list[Path]:
    """Render trajectory .jsonl file(s) to HTML without starting a server."""
    return [_write_trajectory_html(p) for p in _resolve_trajectory_files(target)]


def generate_json(target: str) -> list[Path]:
    """Render trajectory .jsonl file(s) to formatted, human-readable JSON."""
    return [_write_trajectory_json(p) for p in _resolve_trajectory_files(target)]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m benchflow.trajectories.viewer <dir or .jsonl>")
        sys.exit(1)
    for out in generate_html(sys.argv[1]):
        print(f"wrote {out}")
    for out in generate_json(sys.argv[1]):
        print(f"wrote {out}")
