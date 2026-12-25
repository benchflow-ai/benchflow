"""Tool-call content and raw I/O capture (issue #1099).

codex-acp reports a command as ``rawInput`` on the opening ``tool_call``, its
output as ``rawOutput`` on the completing ``tool_call_update``, and file-change
diffs as ``content`` on the opening ``tool_call``. Before the fix every one of
those was dropped and the trajectory kept only the title.
"""

from __future__ import annotations

import json
from pathlib import Path

from benchflow.acp.session import ACPSession
from benchflow.acp.types import AgentInfo
from benchflow.trajectories._capture import _events_to_trajectory
from benchflow.trajectories.viewer.payload import _build_acp_payload, _raw_io_texts


def _codex_exec_session() -> ACPSession:
    session = ACPSession("s")
    session.handle_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "call_1",
            "title": "ls /root",
            "kind": "execute",
            "status": "in_progress",
            "rawInput": {"command": "ls /root", "cwd": "/root"},
        }
    )
    session.handle_update(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "call_1",
            "status": "completed",
            "rawOutput": {"formatted_output": "a.py\nb.py\n", "exit_code": 0},
        }
    )
    return session


def test_session_keeps_raw_input_and_output() -> None:
    """Guards the fix for issue #1099: rawInput from the opening tool_call and
    rawOutput from the completing update both survive on the record."""
    record = _codex_exec_session().tool_calls[0]
    assert record.raw_input == {"command": "ls /root", "cwd": "/root"}
    assert record.raw_output == {"formatted_output": "a.py\nb.py\n", "exit_code": 0}


def test_session_keeps_content_sent_on_the_opening_tool_call() -> None:
    """Guards the fix for issue #1099: codex-acp file-change diffs arrive as
    content on the opening tool_call, not on an update."""
    session = ACPSession("s")
    diff = {"type": "diff", "path": "/root/a.py", "oldText": None, "newText": "x = 1\n"}
    session.handle_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "call_2",
            "title": "Editing files",
            "kind": "edit",
            "status": "completed",
            "content": [diff],
        }
    )
    assert session.tool_calls[0].content == [diff]


def test_opening_call_status_is_honored() -> None:
    """Guards the follow-up on #1099 review: a file edit that codex-acp reports
    completed in its opening tool_call (no later update) is terminal, so it
    never lingers in pending_tool_call_ids(); an opening call without a status
    stays pending as before."""
    session = ACPSession("s")
    session.handle_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "done",
            "title": "Editing files",
            "kind": "edit",
            "status": "completed",
            "content": [
                {"type": "diff", "path": "/a", "oldText": None, "newText": "x"}
            ],
        }
    )
    session.handle_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "open",
            "title": "ls",
            "kind": "execute",
        }
    )
    session.handle_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "odd",
            "title": "t",
            "kind": "other",
            "status": "not-a-status",
        }
    )
    assert session.pending_tool_call_ids() == ["open", "odd"]
    assert session.tool_calls[0].finished_at is not None


def test_trajectory_emits_raw_fields_only_when_present() -> None:
    """Guards the fix for issue #1099 without changing the shape agents that
    send no raw I/O produce: the keys appear only when set."""
    with_raw = _events_to_trajectory(_codex_exec_session().events)[0]
    assert with_raw["raw_input"] == {"command": "ls /root", "cwd": "/root"}
    assert with_raw["raw_output"]["exit_code"] == 0

    bare = ACPSession("s")
    bare.handle_update(
        {"sessionUpdate": "tool_call", "toolCallId": "t", "title": "t", "kind": "read"}
    )
    assert set(_events_to_trajectory(bare.events)[0]) == {
        "receipt",
        "started_at",
        "type",
        "tool_call_id",
        "kind",
        "title",
        "status",
        "content",
    }


def test_raw_io_texts_render_commands_outputs_and_exit_codes() -> None:
    """Execute calls read as command then output; a nonzero exit is stated;
    other shapes fall back to JSON so nothing recorded is hidden."""
    texts = _raw_io_texts(
        "execute",
        {"command": ["python", "-c", "print(1)"], "cwd": "/"},
        {"formatted_output": "boom\n", "exit_code": 2},
    )
    assert texts == ["python -c print(1)", "boom\n[exit code 2]"]
    assert _raw_io_texts("other", {"server": "mcp", "tool": "t"}, None) == [
        '{"server": "mcp", "tool": "t"}'
    ]
    assert _raw_io_texts("execute", None, None) == []


def test_payload_falls_back_to_raw_io_when_content_is_empty(tmp_path: Path) -> None:
    """Guards the viewer side of issue #1099: a codex-style tool call with no
    content blocks still renders its command and output; content wins when
    both exist."""
    traj = tmp_path / "trajectory"
    traj.mkdir()
    events = [
        {
            "type": "tool_call",
            "tool_call_id": "c1",
            "kind": "execute",
            "title": "ls /root",
            "status": "completed",
            "content": [],
            "raw_input": {"command": "ls /root", "cwd": "/root"},
            "raw_output": {"formatted_output": "a.py\n", "exit_code": 0},
        },
        {
            "type": "tool_call",
            "tool_call_id": "c2",
            "kind": "execute",
            "title": "cat x",
            "status": "completed",
            "content": [{"type": "content", "content": {"type": "text", "text": "x"}}],
            "raw_output": {"formatted_output": "ignored", "exit_code": 0},
        },
    ]
    (traj / "acp_trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (tmp_path / "result.json").write_text("{}")
    steps = _build_acp_payload(tmp_path, None).to_payload()["steps"]
    tools = [s["tool"] for s in steps if s["kind"] == "tool"]
    assert tools[0]["content"] == ["ls /root", "a.py\n"]
    assert tools[1]["content"] == ["x"]


# codex-acp 2.0.1 reports, recorded verbatim from BenchFlow's ACP client driving
# the adapter (cwd shortened). Its tool call contract sends a client without
# terminal capabilities the command output only in ``_meta``.
_CODEX_2_SHELL = [
    {
        "sessionUpdate": "tool_call",
        "toolCallId": "call_shell",
        "name": "exec_command",
        "kind": "execute",
        "title": "echo hello-from-mock; echo second-line; exit 3",
        "status": "in_progress",
        "content": [{"type": "terminal", "terminalId": "call_shell"}],
        "rawInput": {
            "command": "echo hello-from-mock; echo second-line; exit 3",
            "cwd": "/app",
        },
        "_meta": {"terminal_info": {"cwd": "/app", "terminal_id": "call_shell"}},
    },
    {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call_shell",
        "status": "failed",
        "_meta": {
            "terminal_output_delta": {
                "data": "hello-from-mock\nsecond-line\n",
                "terminal_id": "call_shell",
            },
            "terminal_exit": {
                "exit_code": 3,
                "signal": None,
                "terminal_id": "call_shell",
            },
        },
    },
]
_CODEX_2_READ = [
    {
        "sessionUpdate": "tool_call",
        "toolCallId": "call_read",
        "name": "exec_command",
        "kind": "read",
        "title": "Read file '/app/probe.txt'",
        "status": "in_progress",
        "locations": [{"path": "/app/probe.txt"}],
    },
    {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call_read",
        "status": "completed",
        "rawOutput": {"exit_code": 0},
        "_meta": {
            "terminal_output_delta": {
                "data": "probe-file-line-1\nprobe-file-line-2\n",
                "terminal_id": "call_read",
            }
        },
    },
]


def _session_from(updates: list[dict], agent: str | None = None) -> ACPSession:
    session = ACPSession("s")
    if agent is not None:
        session.agent_info = AgentInfo(name=agent, version="2.17.0")
    for update in updates:
        session.handle_update(update)
    return session


def test_codex_2_shell_output_and_exit_code_survive_from_meta() -> None:
    """codex-acp 2.0.1 ends a shell command with no rawOutput; the output and
    exit code arrive only as terminal chunks. The record keeps the 1.x shape."""
    session = _session_from(_CODEX_2_SHELL)
    record = session.tool_calls[0]
    assert record.status.value == "failed"
    assert record.raw_output == {
        "formatted_output": "hello-from-mock\nsecond-line\n",
        "exit_code": 3,
    }
    traj = _events_to_trajectory(session.events)[0]
    assert traj["raw_output"]["formatted_output"] == "hello-from-mock\nsecond-line\n"
    texts = _raw_io_texts("execute", traj["raw_input"], traj["raw_output"])
    assert texts[-1] == "hello-from-mock\nsecond-line\n[exit code 3]"


# How codex-acp 2.17.0 sends the command ``printf 'Hello, world!\n' > /app/hello.txt``
# (its title is the script itself), from the deterministic tier's hello-pass trial.
_CODEX_SCRIPT = "printf 'Hello, world!\\n' > /app/hello.txt"
_CODEX_WRAPPED = "/bin/bash -lc \"printf 'Hello, world\"'!'\"\\\\n' > /app/hello.txt\""


def _shell_call(command: object) -> list[dict]:
    return [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "call_1",
            "kind": "execute",
            "title": _CODEX_SCRIPT,
            "status": "in_progress",
            "rawInput": {"command": command, "cwd": "/app"},
        }
    ]


def test_codex_acp_command_is_recorded_as_the_model_wrote_it() -> None:
    """Guards PR #1279: from codex-acp 2.17.0 rawInput.command is the shell
    command Codex ran, where 2.0.1 sent the script. The trajectory keeps the
    script, as the native harness's does; the update itself is not changed."""
    codex = "@agentclientprotocol/codex-acp"
    updates = _shell_call(_CODEX_WRAPPED)
    traj = _events_to_trajectory(_session_from(updates, codex).events)[0]
    assert traj["raw_input"] == {"command": _CODEX_SCRIPT, "cwd": "/app"}
    assert updates[0]["rawInput"]["command"] == _CODEX_WRAPPED
    # A script that calls a shell itself loses only Codex's own wrapper, and
    # what is no wrapped command stays as sent.
    for sent, kept in (
        ("/bin/bash -lc \"bash -lc 'ls /app'\"", "bash -lc 'ls /app'"),
        ("ls /app", "ls /app"),
        (["ls", "/app"], ["ls", "/app"]),
    ):
        record = _session_from(_shell_call(sent), codex).tool_calls[0]
        assert record.raw_input == {"command": kept, "cwd": "/app"}


def test_another_agents_shell_command_is_kept_as_sent() -> None:
    """Only codex-acp adds a shell of its own; elsewhere it is the model's."""
    for agent in (None, "@agentclientprotocol/claude-agent-acp"):
        record = _session_from(_shell_call(_CODEX_WRAPPED), agent).tool_calls[0]
        assert record.raw_input["command"] == _CODEX_WRAPPED


def test_codex_2_read_command_keeps_its_output() -> None:
    """A read / search / list command ends with rawOutput {"exit_code": 0} and
    its output in a terminal chunk; both end up in raw_output."""
    record = _session_from(_CODEX_2_READ).tool_calls[0]
    assert record.raw_output == {
        "formatted_output": "probe-file-line-1\nprobe-file-line-2\n",
        "exit_code": 0,
    }


def test_streamed_chunks_join_in_order() -> None:
    """Output streamed across updates is joined; the completion then carries
    only the exit (the adapter does not resend streamed output)."""
    start, _ = _CODEX_2_SHELL
    chunks = [
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "call_shell",
            "_meta": {
                "terminal_output_delta": {"data": part, "terminal_id": "call_shell"}
            },
        }
        for part in ("a", "b\n", "c\n")
    ]
    end = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call_shell",
        "status": "completed",
        "_meta": {
            "terminal_exit": {
                "exit_code": 0,
                "signal": None,
                "terminal_id": "call_shell",
            }
        },
    }
    record = _session_from([start, *chunks, end]).tool_calls[0]
    assert record.raw_output == {"formatted_output": "ab\nc\n", "exit_code": 0}


def test_agent_formatted_output_wins_over_terminal_chunks() -> None:
    """codex-acp 1.x streamed the same chunks and then sent formatted_output;
    the agent's own value is kept, not a second copy."""
    start, _ = _CODEX_2_SHELL
    chunk = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call_shell",
        "_meta": {
            "terminal_output_delta": {"data": "x\n", "terminal_id": "call_shell"}
        },
    }
    end = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call_shell",
        "status": "completed",
        "rawOutput": {"formatted_output": "x\n", "exit_code": 0},
        "_meta": {
            "terminal_exit": {
                "exit_code": 0,
                "signal": None,
                "terminal_id": "call_shell",
            }
        },
    }
    record = _session_from([start, chunk, end]).tool_calls[0]
    assert record.raw_output == {"formatted_output": "x\n", "exit_code": 0}


def test_payload_renders_codex_2_shell_output_behind_a_terminal_block(
    tmp_path: Path,
) -> None:
    """A codex shell call's only content block is a terminal reference; the
    viewer shows the command and the output rebuilt from _meta, not the id."""
    traj = tmp_path / "trajectory"
    traj.mkdir()
    events = _events_to_trajectory(_session_from(_CODEX_2_SHELL).events)
    (traj / "acp_trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (tmp_path / "result.json").write_text("{}")
    steps = _build_acp_payload(tmp_path, None).to_payload()["steps"]
    tool = next(s["tool"] for s in steps if s["kind"] == "tool")
    assert tool["content"] == [
        "echo hello-from-mock; echo second-line; exit 3",
        "hello-from-mock\nsecond-line\n[exit code 3]",
    ]


# a downstream harness patch: pi-acp 0.0.34's bash output, as its dist/index.js sends it.
def _pi_bash(*chunks: tuple[str, str]) -> list[dict]:
    """A Pi bash call: its opening tool_call, then one update per (status, data)
    chunk of ``_meta.terminal_output``; the last one carries the exit."""
    updates = [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "pi_1",
            "title": "ls /root",
            "kind": "execute",
            "status": "pending",
            "content": [{"type": "terminal", "terminalId": "pi_1"}],
            "_meta": {"terminal_info": {"terminal_id": "pi_1", "cwd": "/root"}},
        }
    ]
    for index, (status, data) in enumerate(chunks):
        meta: dict = {"terminal_output": {"terminal_id": "pi_1", "data": data}}
        if index == len(chunks) - 1:
            meta["terminal_exit"] = {
                "terminal_id": "pi_1",
                "exit_code": 1,
                "signal": None,
            }
        updates.append(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "pi_1",
                "status": status,
                "_meta": meta,
            }
        )
    return updates


def test_pi_acp_bash_output_is_kept() -> None:
    """pi-acp sends a bash call's output only as ``_meta.terminal_output``
    chunks; the record kept ``formatted_output: ""``."""
    session = _session_from(
        _pi_bash(
            ("in_progress", "line-1\n"),
            ("in_progress", "line-2\n"),
            ("failed", "\nCommand exited with code 1"),
        )
    )
    record = session.tool_calls[0]
    assert record.raw_output == {
        "formatted_output": "line-1\nline-2\n\nCommand exited with code 1",
        "exit_code": 1,
    }
    traj = _events_to_trajectory(session.events)[0]
    assert traj["raw_output"]["formatted_output"].startswith("line-1\nline-2\n")


def test_pi_acp_bash_output_past_the_window_is_pis_last_window() -> None:
    """Past Pi's 2000-line window the snapshot drops lines at its head and
    pi-acp sends it whole: it replaces the text; the final notice is appended."""
    first = "".join(f"l{n}\n" for n in range(2000))
    second = "".join(f"l{n}\n" for n in range(1, 2001))
    notice = "\n[Showing lines 2-2001 of 2001. Full output: /tmp/pi-bash.log]"
    session = ACPSession("s")
    updates = _pi_bash(
        ("in_progress", first), ("in_progress", second), ("failed", notice)
    )
    session.handle_update(updates[0])
    session.handle_update(updates[1])
    record = session.tool_calls[0]
    before = record.recorded_state()
    session.handle_update(updates[2])
    assert record.recorded_state() != before
    session.handle_update(updates[3])
    assert record.raw_output == {"formatted_output": second + notice, "exit_code": 1}
