"""ACP session lifecycle management."""

import logging
import os
import time
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime
from typing import TYPE_CHECKING, Any

from benchflow._utils.shell_command import unwrap_shell
from benchflow.trajectories.metrics import is_skill_invocation_event

from .types import StopReason, ToolCallStatus

if TYPE_CHECKING:
    # SDK-backed (benchflow.acp.types loads the ACP schema for them): only
    # annotations here, so trajectory capture, which every rollout imports,
    # does not load it.
    from .types import AgentCapabilities, AgentInfo

logger = logging.getLogger(__name__)

# Console progress heartbeat contract. ``BENCHFLOW_PROGRESS`` is the operator
# switch (on/off); unset defers to ``BENCHFLOW_PROGRESS_AUTO``, which the
# Evaluation layer sets to "0" for multi-concurrency jobs where interleaved
# per-task lines would be noise. ``bench eval run --quiet`` sets the explicit
# off value.
_PROGRESS_ENV = "BENCHFLOW_PROGRESS"
_PROGRESS_AUTO_ENV = "BENCHFLOW_PROGRESS_AUTO"
_PROGRESS_INTERVAL_SEC = 45.0
_PROGRESS_OFF_VALUES = frozenset({"off", "0", "false", "none"})
_PROGRESS_ON_VALUES = frozenset({"on", "1", "true"})


def _console_progress_enabled() -> bool:
    raw = os.environ.get(_PROGRESS_ENV, "").strip().lower()
    if raw in _PROGRESS_OFF_VALUES:
        return False
    if raw in _PROGRESS_ON_VALUES:
        return True
    return os.environ.get(_PROGRESS_AUTO_ENV, "1").strip() != "0"


# The name codex-acp gives itself in ``agentInfo``.
_CODEX_ACP = "@agentclientprotocol/codex-acp"

ACPUsageSnapshot = dict[str, int | None]

_ACP_USAGE_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_read_tokens",
    "cached_write_tokens",
    "thought_tokens",
)


def _coerce_usage_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float | str | bytes | bytearray):
        try:
            return int(value)
        except ValueError:
            return None
    try:
        return int(str(value))
    except ValueError:
        return None


def _usage_mapping(usage: object) -> dict[str, Any]:
    if isinstance(usage, dict):
        return {str(key): value for key, value in usage.items()}
    dump = getattr(usage, "model_dump", None)
    if callable(dump):
        data = dump(by_alias=False, exclude_none=True)
        if isinstance(data, dict):
            alias_data = dump(by_alias=True, exclude_none=True)
            if isinstance(alias_data, dict):
                data = {**alias_data, **data}
            return data
    return {
        field: getattr(usage, field)
        for field in _ACP_USAGE_FIELDS
        if hasattr(usage, field)
    }


def normalize_acp_usage(usage: object | None) -> ACPUsageSnapshot | None:
    """Normalize SDK ACP usage into BenchFlow's snake_case token counters."""
    if usage is None:
        return None
    raw = _usage_mapping(usage)
    if not raw:
        return None
    aliases = {
        "input_tokens": ("input_tokens", "inputTokens"),
        "output_tokens": ("output_tokens", "outputTokens"),
        "total_tokens": ("total_tokens", "totalTokens"),
        "cached_read_tokens": ("cached_read_tokens", "cachedReadTokens"),
        "cached_write_tokens": ("cached_write_tokens", "cachedWriteTokens"),
        "thought_tokens": ("thought_tokens", "thoughtTokens"),
    }
    snapshot: ACPUsageSnapshot = {}
    for field, names in aliases.items():
        value = None
        for name in names:
            if name in raw:
                value = raw[name]
                break
        snapshot[field] = _coerce_usage_int(value)
    if all(value is None for value in snapshot.values()):
        return None
    return snapshot


def _is_skill_tool_call(
    kind: object, title: object = "", content: object = None
) -> bool:
    """Classify a live ACP tool call via the shared trajectory classifier.

    Builds a synthetic trajectory event so live capture and historical rescans
    apply one identical definition of "skill invocation". Crucially, the tool's
    own ``kind`` gates content sniffing, so a ``read`` / ``execute`` / ``search``
    tool whose output quotes a legacy ``invoke_skill`` envelope is not
    reclassified as a skill.
    """
    return is_skill_invocation_event(
        {"type": "tool_call", "kind": kind, "title": title, "content": content}
    )


def _canonical_tool_kind(kind: object, title: object = "") -> str:
    raw_kind = kind if isinstance(kind, str) and kind else "other"
    if _is_skill_tool_call(kind, title):
        return "skill"
    return raw_kind


def _tool_display_title(title: str, kind: str) -> str:
    """A tool call's display title: first line of ``title``, else ``kind``.

    ``split`` not ``splitlines`` so a whitespace-only title strips to ``""``
    instead of raising on an empty line list. Shared by the heartbeat/dashboard
    snapshot and the distinct-title tracker so "distinct" means exactly
    "renders differently".
    """
    return (title or kind or "").strip().split("\n", 1)[0]


def _parent_tool_call_id(update: dict) -> str | None:
    """Read only the explicit attribution claude-agent-acp emits.

    The shape, ``_meta.claudeCode.parentToolUseId``, is the same from 0.73.0
    through 0.81.2.
    """
    meta = update.get("_meta")
    claude = meta.get("claudeCode") if isinstance(meta, dict) else None
    parent = claude.get("parentToolUseId") if isinstance(claude, dict) else None
    return parent if isinstance(parent, str) and parent else None


def _same_text_stream(left: dict, right: dict) -> bool:
    return left["type"] == right["type"] and left.get(
        "parent_tool_call_id"
    ) == right.get("parent_tool_call_id")


_TERMINAL_TOOL_STATUSES = frozenset(
    {ToolCallStatus.COMPLETED, ToolCallStatus.FAILED, ToolCallStatus.CANCELLED}
)


def live_output_note(chars: int) -> str:
    """What the live trajectory holds in place of a tool output of *chars*."""
    return (
        f"[{chars} characters of tool output are not in the live trajectory; "
        "the final trajectory has them]"
    )


def _without_long_strings(value: object, limit: int) -> object:
    """*value* with a note in place of each string longer than *limit*."""
    if isinstance(value, str):
        return live_output_note(len(value)) if len(value) > limit else value
    if isinstance(value, dict):
        return {key: _without_long_strings(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_long_strings(item, limit) for item in value]
    return value


# pi-acp's bash snapshot is Pi's output tail, at most this window (Pi 1.0.0's
# truncate DEFAULT_MAX_LINES / DEFAULT_MAX_BYTES); Pi's final text adds a
# truncation notice and the exit status, a few lines and bytes more.
_PI_WINDOW_LINES = 2000
_PI_WINDOW_BYTES = 50 * 1024
_PI_NOTICE_LINES = 4
_PI_NOTICE_BYTES = 1024


def _line_count(text: str) -> int:
    """Lines as Pi counts them: a trailing newline opens none."""
    return text.count("\n") + (0 if not text or text.endswith("\n") else 1)


class _RecordedOutputState:
    """Compare serialized output without joining the growing stream per update.

    Terminal chunks are append-only. Capture their boundary and the effective
    non-text fields; two snapshots of that stream differ only if a new chunk
    is nonempty or a field changes. Materialize only when comparing a streamed
    value with an explicit replacement, which may serialize identically.
    """

    def __init__(self, record: "ToolCallRecord"):
        self._raw = record._raw_output
        self._chunks: list[str] | None = None
        self._end = 0
        self._fields: dict = {}
        if not record._terminal_output and record._terminal_exit is None:
            return
        raw = self._raw
        if raw is not None and (not isinstance(raw, dict) or "formatted_output" in raw):
            return
        self._chunks = record._terminal_output
        self._end = len(self._chunks)
        self._fields = dict(raw) if isinstance(raw, dict) else {}
        if record._terminal_exit is not None:
            self._fields["exit_code"] = record._terminal_exit.get("exit_code")
        self._fields.setdefault("exit_code", None)

    def _value(self) -> object:
        if self._chunks is None:
            return self._raw
        return {
            "formatted_output": "".join(self._chunks[: self._end]),
            **self._fields,
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _RecordedOutputState):
            return NotImplemented
        if self._chunks is not None and other._chunks is not None:
            if self._fields != other._fields:
                return False
            if self._chunks is other._chunks:
                start, end = sorted((self._end, other._end))
                return not any(self._chunks[i] for i in range(start, end))
        return self._value() == other._value()


class ToolCallRecord:
    """Record of a single tool call within a session.

    Tracks identity (tool_call_id, title, kind), lifecycle status, captured
    content blocks, and wall-clock timing.
    """

    def __init__(self, tool_call_id: str, title: str, kind: str):
        self.tool_call_id = tool_call_id
        self.title = title
        self.kind = kind
        self.status = ToolCallStatus.PENDING
        self.trajectory_revision = 0
        self.content: list[dict] = []
        # ACP ``rawInput`` / ``rawOutput``: the agent's own view of the call.
        # codex-acp puts the command here; its output lands in ``raw_output``
        # (see the property for codex-acp 2.x, which streams it in ``_meta``).
        self.raw_input: object | None = None
        self._raw_output: object | None = None
        self._terminal_output: list[str] = []
        self._terminal_output_chars = 0
        self._terminal_exit: dict | None = None
        self.parent_tool_call_id: str | None = None
        # The agent's own tool name (Claude ACP: _meta.claudeCode.toolName),
        # e.g. "Write" where the title says "Write hello.txt".
        self.tool_name: str | None = None
        self.started_at = datetime.now()
        self.finished_at: datetime | None = None
        # Host receipt (unix ns string) of the update that moved the call into
        # its current terminal status; None while the call is not terminal.
        self.finished_observed_ns: str | None = None

    def update_status(
        self,
        status: ToolCallStatus,
        content: list[dict] | None = None,
        observed_ns: str | None = None,
    ) -> None:
        was_terminal = self.status in _TERMINAL_TOOL_STATUSES
        self.status = status
        if content:
            self.content.extend(content)
        if status in _TERMINAL_TOOL_STATUSES:
            self.finished_at = datetime.now()
            if not was_terminal:
                self.finished_observed_ns = observed_ns
        else:
            self.finished_observed_ns = None

    def absorb_tool_name(self, update: dict) -> None:
        """Keep the agent-reported tool name, when the adapter sends one."""
        meta = update.get("_meta")
        claude = meta.get("claudeCode") if isinstance(meta, dict) else None
        name = claude.get("toolName") if isinstance(claude, dict) else None
        if isinstance(name, str) and name:
            self.tool_name = name

    def absorb_parent_attribution(self, update: dict) -> None:
        """Retain Claude ACP's explicit child-tool attribution, not arbitrary meta.

        claude-agent-acp (0.73.0 through 0.81.2) emits this even without its
        optional native subagent-session capability. It is adapter-reported
        parentage, not evidence that the child's complete transcript was
        captured. A call named as its own parent is not attributed: the
        adapter's ``tool_progress`` heartbeat for an Agent call whose subagent
        is running reports that call with its own id as ``parentToolUseId``,
        and a self-parented call would detach its whole subagent tree from
        the root agent (the ATIF export drops unreachable scopes).
        """
        parent = _parent_tool_call_id(update)
        if parent is None or parent == self.tool_call_id:
            return
        if self.parent_tool_call_id is None:
            self.parent_tool_call_id = parent
        elif self.parent_tool_call_id != parent:
            logger.warning("Ignoring conflicting ACP child-tool parent attribution")

    def absorb_title(self, update: dict) -> bool:
        """Take the title an update sends; True when it changed.

        ACP update fields replace the call's, and agents rely on it:
        claude-agent-acp opens a call with a provisional title ("Preparing
        file…", "Edit") and sends "<verb> <path>" once the input has arrived.
        An absent, empty or whitespace-only title keeps the current one.
        """
        title = update.get("title")
        if not isinstance(title, str) or not title.strip() or title == self.title:
            return False
        self.title = title
        return True

    @property
    def raw_output(self) -> object | None:
        """The agent's ``rawOutput``, completed from terminal chunks if it lacks the output.

        codex-acp 1.x ended a command with ``rawOutput`` ``{"formatted_output",
        "exit_code"}``. codex-acp 2.x (its tool call contract, upstream #530)
        sends a client that declares no terminal capability the output only as
        ``_meta.terminal_output_delta`` chunks and the exit code only in
        ``_meta.terminal_exit``: a shell command ends with no ``rawOutput``, a
        read / search / list command with ``{"exit_code": n}``. Rebuild the 1.x
        shape from those chunks so the trajectory and viewer keep the output;
        an agent-sent ``formatted_output`` always wins.
        """
        raw = self._raw_output
        if not self._terminal_output and self._terminal_exit is None:
            return raw
        if raw is None:
            raw = {}
        if not isinstance(raw, dict) or "formatted_output" in raw:
            return raw
        folded = {"formatted_output": "".join(self._terminal_output), **raw}
        if self._terminal_exit is not None:
            folded["exit_code"] = self._terminal_exit.get("exit_code")
        folded.setdefault("exit_code", None)
        return folded

    @raw_output.setter
    def raw_output(self, value: object | None) -> None:
        self._raw_output = value

    def live_raw_output(self, limit: int) -> object | None:
        """:attr:`raw_output` for the live trajectory file: each output
        string longer than *limit* characters gives way to a note.

        A live write serializes and redacts a changed tool call whole, and a
        command's output grows with every chunk, so one printing tens of MB
        made each write slower than the chunks came and stalled the runner.
        The streamed output is measured here, never joined; the final
        trajectory keeps it whole.
        """
        raw = self._raw_output
        streamed = bool(self._terminal_output or self._terminal_exit is not None)
        if (
            streamed
            and (
                raw is None or (isinstance(raw, dict) and "formatted_output" not in raw)
            )
            and self._terminal_output_chars > limit
        ):
            folded = {
                "formatted_output": live_output_note(self._terminal_output_chars),
                **(raw or {}),
            }
            if self._terminal_exit is not None:
                folded["exit_code"] = self._terminal_exit.get("exit_code")
            folded.setdefault("exit_code", None)
            return _without_long_strings(folded, limit)
        return _without_long_strings(self.raw_output, limit)

    def absorb_raw_io(self, update: dict) -> None:
        """Keep the latest ``rawInput`` / ``rawOutput`` and the terminal chunks an update carries."""
        if update.get("rawInput") is not None:
            self.raw_input = update["rawInput"]
        if update.get("rawOutput") is not None:
            self._raw_output = update["rawOutput"]
        meta = update.get("_meta")
        if not isinstance(meta, dict):
            return
        chunk = meta.get("terminal_output_delta")
        snapshot = meta.get("terminal_output")
        if isinstance(chunk, dict) and isinstance(chunk.get("data"), str):
            self._terminal_output.append(chunk["data"])
            self._terminal_output_chars += len(chunk["data"])
        elif isinstance(snapshot, dict) and isinstance(snapshot.get("data"), str):
            self._absorb_snapshot_delta(snapshot["data"], "terminal_exit" in meta)
        terminal_exit = meta.get("terminal_exit")
        if isinstance(terminal_exit, dict):
            self._terminal_exit = terminal_exit

    def _absorb_snapshot_delta(self, data: str, final: bool) -> None:
        """Fold one pi-acp ``_meta.terminal_output`` chunk (Zed's name).

        pi-acp 0.0.34 sends the new part of each bash snapshot when it extends
        the last one, else the whole snapshot; past Pi's window the snapshot
        drops lines at its head and so arrives whole. A chunk that takes the
        text past the window (plus Pi's notices on the final update) replaces
        it, any other is appended, so the record ends as Pi's final text, the
        one its model read. A replacement is a new list, never the old one
        emptied: :class:`_RecordedOutputState` reads the list as append-only.
        """
        joined = "".join(self._terminal_output) + data
        lines = _PI_WINDOW_LINES + (_PI_NOTICE_LINES if final else 0)
        size = _PI_WINDOW_BYTES + (_PI_NOTICE_BYTES if final else 0)
        if (
            _line_count(joined) <= lines
            and len(joined.encode("utf-8", "surrogatepass")) <= size
        ):
            self._terminal_output.append(data)
            self._terminal_output_chars += len(data)
        else:
            self._terminal_output = [data]
            self._terminal_output_chars = len(data)

    def recorded_state(self) -> tuple:
        """The mutable fields a trajectory serializes, for change detection."""
        return (
            self.status,
            self.title,
            self.kind,
            len(self.content),
            self.raw_input,
            _RecordedOutputState(self),
            self.parent_tool_call_id,
        )


def _host_receipt() -> dict[str, str]:
    """Host observation times, not model/tool execution times.

    Decimal nanosecond strings preserve precision in JSON/JavaScript. Unix wall
    time is not monotonic or synchronized to a robot/video clock. First/last
    refer to arrival order; do not infer execution duration from this range.
    Trajectory capture also renders these times as the ISO-8601 ``ts`` /
    ``started_at`` / ``finished_at`` fields proposed in GH #1033, which the
    trajectory viewer (PR #1034) reads.

    ``first_observed_ns`` is when the event's first update arrived. For merged
    text it is the first chunk and ``last_observed_ns`` the last chunk. For a
    tool call ``last_observed_ns`` is the arrival of the latest update that
    changed the call's recorded state (status, kind, content, raw I/O, parent);
    an unchanged status poll does not advance it, so repeated polls leave the
    serialized trajectory byte-identical and the writer skips the rewrite.
    """
    now = str(time.time_ns())
    return {
        "source": "benchflow_host",
        "clock": "unix",
        "first_observed_ns": now,
        "last_observed_ns": now,
    }


def _merge_text_receipt(current: dict, event: dict) -> None:
    """Retain the first and last chunk observations without mutating inputs."""
    current["receipt"] = {
        **current["receipt"],
        "last_observed_ns": event["receipt"]["last_observed_ns"],
    }


def merge_text_runs(chunks: list[dict]) -> list[dict]:
    """Merge consecutive chunks of one text stream into one event per run.

    Each run is joined once, so the cost is linear in the streamed text;
    growing a run with ``+=`` copied everything streamed so far on every
    chunk, quadratic in the chunk count of a long streamed thought. ``chunks``
    is left untouched; each event keeps the other keys of its run's first
    chunk, and its receipt the run's first and last observations.
    """
    merged: list[dict] = []
    start = 0
    for end in range(1, len(chunks) + 1):
        if end < len(chunks) and _same_text_stream(chunks[end], chunks[start]):
            continue
        event = dict(chunks[start])
        if end - start > 1:
            event["text"] = "".join(chunk["text"] for chunk in chunks[start:end])
            _merge_text_receipt(event, chunks[end - 1])
        merged.append(event)
        start = end
    return merged


class ACPSession:
    """Tracks mutable state for one ACP session.

    Accumulates streaming chunks (message_chunks, thought_chunks) and
    tool-call records as session/update notifications arrive.  Use
    ``full_message`` / ``full_thought`` to read the assembled text.

    The ``events`` list records every significant event in chronological
    order (user prompts, tool calls, message/thought boundaries) so that
    ``_capture_session_trajectory`` can produce a faithful interleaved
    trajectory instead of a flat blob.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.model_request_activity: Callable[[], tuple[int, float, float]] | None = (
            None
        )
        self.agent_info: AgentInfo | None = None
        self.agent_capabilities: AgentCapabilities | None = None
        self.model_state: dict | None = None
        self.config_options: list[dict] = []
        # The reasoning effort the session runs at, by its own word (the
        # model[effort] id it took, the effort option it answered with), set
        # when the connection is configured; None when nothing said.
        self.effort_applied: str | None = None
        self.message_chunks: list[str] = []
        self.thought_chunks: list[str] = []
        # Chunk lists count all received activity for the idle watchdog. These
        # indices exclude child text from the root answer without discarding
        # legacy flat chunks supplied by older shims. Lists are append-only.
        self._child_message_chunk_indices: set[int] = set()
        self._child_thought_chunk_indices: set[int] = set()
        self.tool_calls: list[ToolCallRecord] = []
        self._tool_call_map: dict[str, ToolCallRecord] = {}
        # Total update count is diagnostic. Per-call pending versions let the
        # idle watchdog distinguish relevant streaming progress from repeated
        # terminal updates for another call (PR #1066).
        self.tool_call_update_count: int = 0
        self._pending_tool_call_update_counts: dict[str, int] = {}
        # Distinct display titles across recorded tool calls, maintained
        # incrementally at record creation so the eval dashboard can detect
        # single-tool agents (prime-agent funnels everything through one
        # IPython tool — a constant "last: IPython cell" carries no
        # information) in O(1) at render time.
        self._seen_tool_titles: set[str] = set()
        # Each prompt turn's stop reason, in order: None for a turn that has
        # not ended (a timeout or an error ended the prompt instead).
        self.stop_reasons: list[str | None] = []
        self._turn_open = False
        self._stop_reason: StopReason | None = None
        self.usage_snapshots: list[ACPUsageSnapshot] = []
        self.usage_update_count = 0
        self._last_usage_update: dict | None = None
        self.created_at = datetime.now()
        self.events: list[dict] = []
        self._pending_text: list[dict] = []
        self._tool_receipts: dict[str, dict[str, str]] = {}
        self._events_active: bool = False
        # Optional sink invoked after every public state mutation so callers
        # can stream a trajectory snapshot to disk without polling.
        self.on_change: Callable[[ACPSession], None] | None = None
        # Console progress heartbeat. Without it a first-run user stares at
        # total silence between "Prompt 1/1: ..." and the verifier — observed
        # 18 minutes on a passing rollout (fresh-user dogfood 2026-08-09) with
        # no way to distinguish "working" from "hung". The throttle keys off
        # _notify_change, which fires on every streamed update.
        self._progress_enabled = _console_progress_enabled()
        self._prompt_started_at: float | None = None
        self._last_progress_at = 0.0

    @property
    def stop_reason(self) -> StopReason | None:
        """How the last prompt ended, as the agent reported it."""
        return self._stop_reason

    @stop_reason.setter
    def stop_reason(self, reason: StopReason | None) -> None:
        # Every client sets it when a prompt ends; that ends the open turn.
        self._stop_reason = reason
        if reason is None:
            return
        value = str(getattr(reason, "value", reason))
        if self._turn_open:
            self.stop_reasons[-1] = value
            self._turn_open = False
        else:
            self.stop_reasons.append(value)

    def _notify_change(self, *, final: bool = False) -> None:
        self._maybe_log_progress()
        if self.on_change is None:
            return
        try:
            flush = getattr(self.on_change, "flush", None) if final else None
            (flush if callable(flush) else self.on_change)(self)
        except Exception as e:
            # error (not warning): a failing callback means trajectory
            # streaming is silently degraded for the rest of the run,
            # which is otherwise easy to miss in a 64-concurrency log.
            logger.error(f"ACPSession on_change callback failed: {e}")

    def progress_snapshot(self) -> tuple[int, str]:
        """(tool-call count, last tool title) — the console heartbeat's
        counters, also polled by the live eval dashboard's activity cell.

        The title is the raw first line (untruncated — display width belongs
        to each render site; see :func:`_tool_display_title`).
        """
        title = ""
        if self.tool_calls:
            last = self.tool_calls[-1]
            title = _tool_display_title(last.title, last.kind)
        return len(self.tool_calls), title

    @property
    def distinct_tool_titles(self) -> int:
        """Count of distinct display titles across recorded tool calls.

        O(1) read for the eval dashboard: ``1`` with several calls means a
        single-tool agent, whose activity cell drops the constant ``last:``
        suffix in favour of the token count.
        """
        return len(self._seen_tool_titles)

    def _maybe_log_progress(self) -> None:
        if not self._progress_enabled or self._prompt_started_at is None:
            return
        now = time.monotonic()
        if now - self._last_progress_at < _PROGRESS_INTERVAL_SEC:
            return
        self._last_progress_at = now
        elapsed_min = (now - self._prompt_started_at) / 60.0
        calls, title = self.progress_snapshot()
        line = f"  … {elapsed_min:.1f}min, {calls} tool calls"
        if title:
            line += f" (last: {title[:60]})"
        logger.info(line)

    def record_user_prompt(self, text: str) -> None:
        """Record a user prompt. Call before sending each ACP prompt."""
        self.stop_reason = None
        self.stop_reasons.append(None)
        self._turn_open = True
        self._events_active = True
        self._prompt_started_at = time.monotonic()
        # Grace period: the first heartbeat waits a full interval so short
        # prompts stay single-line.
        self._last_progress_at = time.monotonic()
        self._flush_agent_text()
        self.events.append(
            {"type": "user_message", "text": text, "receipt": _host_receipt()}
        )
        self._notify_change()

    def mark_prompt_end(self) -> None:
        """Flush pending agent text after a prompt completes."""
        self._prompt_started_at = None
        self._flush_agent_text()
        self._notify_change(final=True)

    def pending_tool_call_ids(self) -> list[str]:
        """Return tool calls that have not reached a terminal status."""
        pending_statuses = {ToolCallStatus.PENDING, ToolCallStatus.IN_PROGRESS}
        return [
            record.tool_call_id
            for record in self.tool_calls
            if record.status in pending_statuses
        ]

    def pending_tool_call_state(self) -> tuple[tuple[str, int], ...]:
        """Return stable pending-call identities with progress versions."""
        pending_statuses = {ToolCallStatus.PENDING, ToolCallStatus.IN_PROGRESS}
        return tuple(
            sorted(
                (
                    record.tool_call_id,
                    self._pending_tool_call_update_counts.get(record.tool_call_id, 0),
                )
                for record in self.tool_calls
                if record.status in pending_statuses
            )
        )

    def record_agent_timeout(
        self,
        *,
        timeout_sec: float,
        pending_tool_call_ids: list[str],
        terminal_trajectory_complete: bool,
    ) -> None:
        """Append BenchFlow's terminal timeout marker to the ACP event stream."""
        self._events_active = True
        self._flush_agent_text()
        self.events.append(
            {
                "type": "agent_timeout",
                "reason": "wall_clock_timeout",
                "receipt": _host_receipt(),
                "timeout_sec": timeout_sec,
                "pending_tool_call_ids": list(pending_tool_call_ids),
                "terminal_trajectory_complete": terminal_trajectory_complete,
            }
        )
        self._notify_change()

    def record_prompt_usage(self, usage: object | None) -> None:
        """Record cumulative ACP token usage returned by session/prompt."""
        snapshot = normalize_acp_usage(usage)
        if snapshot is None:
            return
        self.usage_snapshots.append(snapshot)
        self._notify_change()

    def latest_usage_totals(self) -> ACPUsageSnapshot | None:
        """Return the latest cumulative ACP usage snapshot, if any."""
        if not self.usage_snapshots:
            return None
        return dict(self.usage_snapshots[-1])

    def _flush_agent_text(self) -> None:
        """Flush pending text events, merging consecutive same-type chunks."""
        if not self._pending_text:
            return
        self.events.extend(merge_text_runs(self._pending_text))
        self._pending_text.clear()

    def _record_tool_call(
        self, record: ToolCallRecord, receipt: dict[str, str]
    ) -> None:
        """Register a newly created tool-call record in every live structure.

        Single bookkeeping site for the two creation paths in
        :meth:`handle_update` (``tool_call``, and the ``tool_call_update``
        fallback for unseen ids), so the distinct-title tracker can never
        drift from the record list. A later update can retitle a call, and an
        empty-title record's display title follows ``kind``, which the
        legacy-skill upgrade can rewrite; both sites re-register the new
        display title (over-counting fails safe).
        """
        self.tool_calls.append(record)
        self._tool_call_map[record.tool_call_id] = record
        self._seen_tool_titles.add(_tool_display_title(record.title, record.kind))
        self._tool_receipts[record.tool_call_id] = receipt
        self.events.append({"type": "tool_call", "record": record, "receipt": receipt})

    def _absorb_raw_io(self, record: ToolCallRecord, update: dict) -> None:
        """Record an update's raw I/O, a Codex command as the model wrote it.

        codex-acp 2.17.0 sends ``rawInput.command`` as the shell command Codex
        ran, ``/bin/bash -lc '<script>'``, where 2.0.1 sent the script. The
        title is still the script, and the native harness records the script.
        Other agents' input is kept as sent: a ``bash -lc`` there is the
        model's own.
        """
        raw = update.get("rawInput")
        if (
            self.agent_info is not None
            and self.agent_info.name == _CODEX_ACP
            and isinstance(raw, dict)
            and isinstance(raw.get("command"), str)
        ):
            raw = {**raw, "command": unwrap_shell(raw["command"])}
            update = {**update, "rawInput": raw}
        record.absorb_raw_io(update)

    def _record_text(
        self, text: str, event_type: str, update: dict, receipt: dict[str, str]
    ) -> None:
        parent = _parent_tool_call_id(update)
        thought = event_type == "agent_thought"
        chunks = self.thought_chunks if thought else self.message_chunks
        child_indices = (
            self._child_thought_chunk_indices
            if thought
            else self._child_message_chunk_indices
        )
        event: dict = {"type": event_type, "text": text, "receipt": receipt}
        if parent is not None:
            child_indices.add(len(chunks))
            event["parent_tool_call_id"] = parent
        chunks.append(text)
        self._pending_text.append(event)

    def _record_notice(self, update: dict, receipt: dict[str, str]) -> None:
        """Record an ACP session notice as its own event.

        A notice is what the adapter composed (a Codex warning, a model
        fallback or reroute), not what the agent said: it never joins the
        message or thought chunks, so it is not the agent's answer, not
        activity for the idle watchdog, and not work for the integration
        check (:mod:`benchflow.integration_health`).
        """
        title = str(update.get("title") or "").strip()
        if not title:
            return
        severity = str(update.get("severity") or "info").strip() or "info"
        description = str(update.get("description") or "").strip()
        log = logger.info if severity == "info" else logger.warning
        log("Agent notice (%s): %s", severity, title)
        self._flush_agent_text()
        event: dict = {
            "type": "notice",
            "severity": severity,
            "title": title,
            "receipt": receipt,
        }
        if description:
            event["description"] = description
        self.events.append(event)

    _RECOGNIZED_UPDATE_TYPES = frozenset(
        {
            "tool_call",
            "tool_call_update",
            "agent_message_chunk",
            "text_update",
            "agent_thought",
            "agent_thought_chunk",
            "notice",
            "usage_update",
        }
    )

    def handle_update(
        self, update: dict, *, _receipt: dict[str, str] | None = None
    ) -> None:
        """Process an update with an optional trusted, host-captured replay receipt.

        ``_receipt`` is client bookkeeping, never read from the remote payload.
        Direct callers continue to timestamp their observation here.
        """
        self._events_active = True
        update_type = update.get("sessionUpdate")
        # Unknown update types (future ACP versions, agent-specific
        # extensions) mutate no state and must not trigger a no-op
        # snapshot. Mark events_active so the snapshot path stays on
        # the modern branch, but skip _notify_change for unrecognized
        # types.
        if update_type not in self._RECOGNIZED_UPDATE_TYPES:
            return

        receipt = dict(_receipt) if _receipt is not None else _host_receipt()
        if update_type == "tool_call":
            self._flush_agent_text()
            record = ToolCallRecord(
                tool_call_id=update.get("toolCallId", ""),
                title=update.get("title", ""),
                kind=_canonical_tool_kind(
                    update.get("kind", "other"), update.get("title", "")
                ),
            )
            # The opening notification may already carry content (codex-acp
            # sends file-change diffs this way) and raw I/O.
            initial_content = update.get("content")
            if isinstance(initial_content, list) and initial_content:
                record.content.extend(initial_content)
            self._absorb_raw_io(record, update)
            record.absorb_parent_attribution(update)
            record.absorb_tool_name(update)
            # An opening call may already be terminal (codex-acp file edits
            # arrive completed with no later update); honor its status so it
            # never lingers in pending_tool_call_ids().
            if update.get("status") is not None:
                try:
                    record.update_status(
                        ToolCallStatus(update["status"]),
                        observed_ns=receipt["last_observed_ns"],
                    )
                except ValueError:
                    logger.warning(f"Unknown tool call status: {update.get('status')}")
            self._record_tool_call(record, receipt)

        elif update_type == "tool_call_update":
            self.tool_call_update_count += 1
            tc_id = update.get("toolCallId", "")
            record = self._tool_call_map.get(tc_id)
            if not record:
                self._flush_agent_text()
                record = ToolCallRecord(
                    tool_call_id=tc_id,
                    title=update.get("title", ""),
                    kind=_canonical_tool_kind(
                        update.get("kind", "tool"), update.get("title", "")
                    ),
                )
                record.status = ToolCallStatus.IN_PROGRESS
                self._record_tool_call(record, receipt)
            state_before = record.recorded_state()
            record.trajectory_revision += 1
            if record.absorb_title(update):
                self._seen_tool_titles.add(
                    _tool_display_title(record.title, record.kind)
                )
            # An update without a usable status never reopens a finished call
            # (SWEEP-acp-providers-sol-7); on a live call it means it runs.
            unchanged = (
                record.status
                if record.status in _TERMINAL_TOOL_STATUSES
                else ToolCallStatus.IN_PROGRESS
            )
            try:
                status = (
                    ToolCallStatus(update["status"])
                    if "status" in update
                    else unchanged
                )
            except ValueError:
                logger.warning(f"Unknown tool call status: {update.get('status')}")
                status = unchanged
            content = update.get("content")
            record.update_status(
                status, content, observed_ns=receipt["last_observed_ns"]
            )
            self._absorb_raw_io(record, update)
            record.absorb_parent_attribution(update)
            record.absorb_tool_name(update)
            if status in (ToolCallStatus.PENDING, ToolCallStatus.IN_PROGRESS):
                self._pending_tool_call_update_counts[tc_id] = (
                    self._pending_tool_call_update_counts.get(tc_id, 0) + 1
                )
            # Canonicalize legacy OpenHands invoke_skill calls using the same
            # classifier the rescan path uses. Only upgrade to "skill"; never
            # downgrade, and never reclassify a tool that already has a real
            # ACP kind (its output may merely quote a skill envelope).
            if record.kind != "skill" and _is_skill_tool_call(
                record.kind, record.title, record.content
            ):
                record.kind = "skill"
                # An empty-title record's DISPLAY title falls back to kind, so
                # this upgrade can change what renders. Re-register the new
                # display title: the set may now over-count (creation-time
                # fallback + "skill"), which fails safe — the cell keeps the
                # last: suffix instead of falsely claiming a single tool.
                self._seen_tool_titles.add(
                    _tool_display_title(record.title, record.kind)
                )
            if record.recorded_state() != state_before:
                tool_receipt = self._tool_receipts[tc_id]
                tool_receipt["last_observed_ns"] = receipt["last_observed_ns"]

        elif update_type == "agent_message_chunk":
            content = update.get("content", {})
            if content.get("type") == "text":
                text = content.get("text", "")
                self._record_text(text, "agent_message", update, receipt)

        elif update_type == "text_update":
            # Some ACP agents send full text rather than chunks.
            text = update.get("text", "")
            if text:
                self._record_text(text, "agent_message", update, receipt)

        elif update_type == "agent_thought":
            # Some ACP agents send full thoughts rather than chunks.
            text = update.get("text", "")
            if text:
                self._record_text(text, "agent_thought", update, receipt)

        elif update_type == "agent_thought_chunk":
            content = update.get("content", {})
            if content.get("type") == "text":
                text = content.get("text", "")
                self._record_text(text, "agent_thought", update, receipt)

        elif update_type == "usage_update":
            # Context/cost reports are activity, not prompt token totals.
            # Repeated reports must not keep a stalled session alive (#1203).
            payload = {
                key: value for key, value in update.items() if key != "sessionUpdate"
            }
            if not payload or payload == self._last_usage_update:
                return
            self._last_usage_update = deepcopy(payload)
            self.usage_update_count += 1

        elif update_type == "notice":
            self._record_notice(update, receipt)

        self._notify_change()

    @property
    def full_message(self) -> str:
        """Concatenated root-agent text, excluding explicitly attributed child chunks."""
        return "".join(
            text
            for index, text in enumerate(self.message_chunks)
            if index not in self._child_message_chunk_indices
        )

    @property
    def full_thought(self) -> str:
        """Concatenated root-agent reasoning, excluding attributed child chunks."""
        return "".join(
            text
            for index, text in enumerate(self.thought_chunks)
            if index not in self._child_thought_chunk_indices
        )
