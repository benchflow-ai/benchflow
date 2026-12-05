"""Structured diagnostics for rollout failures (issues #503, #504).

The Single Source of Truth for diagnostic events that need to surface in
``result.json``, the job summary, and the e2e check_results auditor. Each
diagnostic kind owns its own dataclass; the dataclass owns its JSON field
name, the error_category it pairs with, the summary warning template, and
the per-task issue line check_results renders.

Adding a new diagnostic is therefore a single edit: declare a new subclass
of :class:`Diagnostic` with ``field``/``category``/``summary_description``/
``format_issue`` set. The result builder, summary, and check_results all
discover it through :data:`DIAGNOSTIC_REGISTRY`.

The diagnostics are emitted at the source as typed exceptions
(:class:`IdleTimeoutError`, :class:`TransportClosedError`,
:class:`SandboxStartupError`) carrying a structured ``.diagnostic`` attribute,
so downstream consumers never reverse-engineer fields from
human-readable error strings. This replaces the regex-based
``rollout._parse_transport_error`` shim that issue #504 flagged as brittle.

The module has no optional-dep imports — base installs can reach the typed
exceptions without pulling Daytona/Modal SDKs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar, Literal

DIAGNOSTIC_REASON_IDLE_TIMEOUT = "idle_timeout"
DIAGNOSTIC_REASON_WALL_CLOCK_TIMEOUT = "wall_clock_timeout"
DIAGNOSTIC_REASON_SANDBOX_STARTUP_FAILED = "sandbox_startup_failed"
DIAGNOSTIC_REASON_TRANSPORT_CLOSED = "transport_closed"

DiagnosticReason = Literal[
    "idle_timeout",
    "wall_clock_timeout",
    "sandbox_startup_failed",
    "transport_closed",
]

# Trainer diagnostics projection adapted from PR #1038 by yangziao56
# (issue #1037).
ResultsJsonlFieldKind = Literal[
    "bool",
    "http_failure_status",
    "integer",
    "nonnegative_integer",
    "nonnegative_number",
]


def _finite_results_number(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# Diagnostic value objects


class AgentPromptTimeoutError(TimeoutError):
    """BenchFlow-owned prompt wall-clock timeout with captured ACP state.

    This is distinct from provider/client ``TimeoutError`` exceptions. It is
    raised only when BenchFlow's prompt budget expires and the ACP prompt task
    can be cancelled/drained cleanly enough to snapshot the session. The
    attached diagnostic says whether that snapshot is a complete terminal
    timeout trajectory or still has pending tool calls and must remain partial.
    """

    def __init__(
        self,
        message: str,
        *,
        trajectory: list[dict],
        diagnostic: AgentPromptTimeoutDiagnostic,
        executed_prompts: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.trajectory = trajectory
        self.diagnostic = diagnostic
        self.n_tool_calls = diagnostic.n_tool_calls
        self.terminal_trajectory_complete = diagnostic.terminal_trajectory_complete
        self.executed_prompts = executed_prompts or []


class AgentDeadlineTimeoutError(TimeoutError):
    """The host hard deadline stopped a still-running agent phase.

    For a task with no agent ``timeout_sec`` that deadline is the agent's only
    clock, so the agent ran out of time as under
    :class:`AgentPromptTimeoutError`.
    """


@dataclass
class Diagnostic:
    """Base class for structured diagnostic events.

    Subclasses declare the JSON field name they serialize to, the
    ``error_category`` from :mod:`benchflow._utils.scoring` that produces
    them, and how they render into summary warnings and check_results
    invalidation lines.
    """

    # Class-level metadata (overridden by subclasses)
    # Field name under which to_dict() lands in result.json.
    field: ClassVar[str] = ""
    # error_category (from _utils.scoring) that this diagnostic backs.
    # ``None`` means the diagnostic doesn't surface a top-level error
    # category (e.g. verifier_timeout's category lives on verifier_error,
    # not on the agent's ``error`` channel).
    category: ClassVar[str | None] = None
    # Channel the category lives on — "error" or "verifier_error".
    channel: ClassVar[str] = "error"
    # Human description for the summary warning ("hit idle timeout",
    # "lost transport (pipe closed / rc=255)" …).
    summary_description: ClassVar[str] = ""
    # Explicit allowlist of numeric / boolean fields that are safe to copy to
    # the canonical trainer-facing results.jsonl artifact. Full diagnostic
    # serialization remains in result.json; arbitrary strings are excluded
    # here because they may contain provider output, paths, or credentials.
    results_jsonl_fields: ClassVar[
        tuple[tuple[str, ResultsJsonlFieldKind], ...] | None
    ] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize for result.json — drops Nones is the caller's choice."""
        return asdict(self)

    def to_results_jsonl_details(self) -> dict[str, Any]:
        """Return the explicitly safe subset for trainer-facing artifacts.

        New diagnostic classes fail closed to an empty details mapping until
        they explicitly define ``results_jsonl_fields``. Each field declares
        its value kind so invalid booleans, negative counters, and non-finite
        values cannot enter the stable trainer schema. Subclasses must
        normalize any enum or mapping they intentionally expose.
        """
        details: dict[str, Any] = {}
        for name, kind in self.results_jsonl_fields or ():
            value = getattr(self, name, None)
            valid = (
                (kind == "bool" and isinstance(value, bool))
                or (
                    kind == "integer"
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                    and _finite_results_number(value)
                )
                or (
                    kind == "nonnegative_integer"
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                    and _finite_results_number(value)
                    and value >= 0
                )
                or (
                    kind == "nonnegative_number"
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and _finite_results_number(value)
                    and value >= 0
                )
                or (
                    kind == "http_failure_status"
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                    and 400 <= value <= 599
                )
            )
            if valid:
                details[name] = value
        return details

    def format_issue(self, task_name: str) -> str:
        """Render the per-task line check_results emits for this diagnostic."""
        raise NotImplementedError

    @classmethod
    def format_issue_from_dict(cls, task_name: str, info: dict[str, Any]) -> str:
        """Render a per-task issue line from a deserialized dict.

        check_results works off the round-tripped result.json, not the live
        dataclass; this lets it reuse the dataclass's formatting rules
        without having to reconstruct the instance.
        """
        return cls(
            **{k: v for k, v in info.items() if k in cls._init_fields()}
        ).format_issue(task_name)

    @classmethod
    def _init_fields(cls) -> set[str]:
        """Names of fields the dataclass actually takes — drops legacy/extra keys."""
        return {f.name for f in fields(cls)}


@dataclass
class IdleTimeoutDiagnostic(Diagnostic):
    """Agent went silent — no tool call, message, or thought arrived in time."""

    reason: Literal["idle_timeout"] = DIAGNOSTIC_REASON_IDLE_TIMEOUT
    idle_timeout_sec: int = 0
    idle_duration_sec: int = 0
    wall_clock_elapsed_sec: int = 0
    n_tool_calls: int = 0
    n_message_chunks: int = 0
    n_thought_chunks: int = 0
    last_activity_at: str = ""
    # Pending-grace truth (PR #1066): when the fire happened because a
    # pending tool call exhausted the grace window, these say so instead of
    # letting the fields above imply pure silence. Additive — older
    # result.json dicts round-trip through format_issue_from_dict with the
    # defaults below.
    pending_tool_call_ids: list[str] = field(default_factory=list)
    expired_pending_tool_call_ids: list[str] = field(default_factory=list)
    pending_grace_sec: int | None = None
    pending_set_last_changed_at: str | None = None
    last_tool_update_at: str | None = None
    n_tool_call_updates: int = 0
    n_pending_tool_call_updates: int = 0
    n_expired_pending_tool_call_updates: int = 0
    # Pending calls that got no update after later tool calls started: their
    # terminal update was probably lost rather than still coming (#1141).
    lost_update_tool_call_ids: list[str] = field(default_factory=list)
    model_requests_in_flight: int = 0
    model_request_age_sec: float = 0.0

    field: ClassVar[str] = "idle_timeout_info"
    category: ClassVar[str | None] = "idle_timeout"
    summary_description: ClassVar[str] = "hit idle timeout"
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("idle_timeout_sec", "nonnegative_integer"),
        ("idle_duration_sec", "nonnegative_integer"),
        ("wall_clock_elapsed_sec", "nonnegative_integer"),
        ("n_tool_calls", "nonnegative_integer"),
        ("n_message_chunks", "nonnegative_integer"),
        ("n_thought_chunks", "nonnegative_integer"),
    )

    def format_issue(self, task_name: str) -> str:
        line = (
            f"{task_name}: idle timeout after "
            f"{self.idle_duration_sec}s idle "
            f"({self.n_tool_calls} tool calls, "
            f"{self.wall_clock_elapsed_sec}s wall)"
        )
        if self.pending_tool_call_ids:
            line += (
                f" — {len(self.pending_tool_call_ids)} pending tool call(s) "
                f"exceeded the {self.pending_grace_sec}s pending grace"
            )
        if self.lost_update_tool_call_ids:
            line += (
                f" (lost update: {len(self.lost_update_tool_call_ids)} of them "
                f"got no update after later tool calls started)"
            )
        return line


@dataclass
class AgentPromptTimeoutDiagnostic(Diagnostic):
    """BenchFlow hit the prompt wall-clock budget and wrote timeout evidence."""

    reason: Literal["wall_clock_timeout"] = DIAGNOSTIC_REASON_WALL_CLOCK_TIMEOUT
    # None when the budget is unknown (a fallback record).
    timeout_sec: float | None = 0.0
    n_tool_calls: int = 0
    pending_tool_call_ids: list[str] = field(default_factory=list)
    terminal_event_recorded: bool = False
    terminal_trajectory_complete: bool = False

    field: ClassVar[str] = "agent_timeout_info"
    category: ClassVar[str | None] = "timeout"
    summary_description: ClassVar[str] = "hit agent wall-clock timeout"
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("timeout_sec", "nonnegative_number"),
        ("n_tool_calls", "nonnegative_integer"),
        ("terminal_event_recorded", "bool"),
        ("terminal_trajectory_complete", "bool"),
    )

    def to_results_jsonl_details(self) -> dict[str, Any]:
        details = super().to_results_jsonl_details()
        if isinstance(self.pending_tool_call_ids, list):
            details["pending_tool_call_count"] = len(self.pending_tool_call_ids)
        return details

    def format_issue(self, task_name: str) -> str:
        pending = len(self.pending_tool_call_ids)
        complete = "complete" if self.terminal_trajectory_complete else "partial"
        return (
            f"{task_name}: agent wall-clock timeout after "
            f"{self.timeout_sec}s ({complete}, {self.n_tool_calls} tool calls, "
            f"{pending} pending)"
        )


@dataclass
class PhaseTimeoutDiagnostic(Diagnostic):
    """A step of the trial that is not the agent's turn ran out of time.

    ``step`` is the step (setup, start, install, agent set-up, step set-up,
    soft verify, agent tear-down, verify). ``timeout_sec`` is the limit of the operation that timed out when its
    exception carries one, else None: a bare ``TimeoutError`` does not say.
    ``elapsed_sec`` is the trial's seconds at the timeout, None when the
    trial's clock had not started.
    """

    step: str = ""
    timeout_sec: float | None = None
    elapsed_sec: float | None = None

    field: ClassVar[str] = "phase_timeout_info"
    category: ClassVar[str | None] = "phase_timeout"
    summary_description: ClassVar[str] = (
        "had a step other than the agent's turn time out"
    )
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("timeout_sec", "nonnegative_number"),
        ("elapsed_sec", "nonnegative_number"),
    )

    def format_issue(self, task_name: str) -> str:
        when = (
            f"after {self.elapsed_sec:g}s of the trial"
            if self.elapsed_sec is not None
            else "after an unknown time"
        )
        limit = (
            f" (limit {self.timeout_sec:g}s)" if self.timeout_sec is not None else ""
        )
        return (
            f"{task_name}: the {self.step or 'unknown'} step timed out {when}"
            f"{limit} — infrastructure, retried"
        )


@dataclass
class PostTurnFailureDiagnostic(Diagnostic):
    """A step after the agent's turn failed once the turn had ended the trial.

    The turn's ending (its time limit, the host deadline that stopped it, the
    trial budget, a model refusal, an output-cap ending, a script stopped at
    its limit) stays the trial's ``error`` and ``error_category``, and the
    trial is not retried: another attempt would run and pay for the agent
    again. Its reward stays when the verify step had recorded one, else the
    trial is unscored. ``step`` is the step that failed (verify, cleanup,
    agent tear-down), ``kind`` what ended it (``timeout``, ``exec_timeout``,
    ``connection_lost``, ``host_deadline``, ``verifier_crash``, ``error``)
    and ``detail`` its text, masked as result.json's error text is. It
    decides no category.
    """

    step: str = ""
    kind: str = ""
    detail: str = ""

    field: ClassVar[str] = "post_turn_failure_info"
    summary_description: ClassVar[str] = (
        "had a step fail after the agent's turn ended the trial"
    )
    # Only the channel reaches trainer artifacts; the fields are free text.
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = ()

    def format_issue(self, task_name: str) -> str:
        return (
            f"{task_name}: the {self.step or 'unknown'} step failed "
            f"({self.kind or 'error'}) after the agent's turn ended the trial "
            "— the trial keeps that ending, not retried"
        )


@dataclass
class SandboxStartupDiagnostic(Diagnostic):
    """Sandbox creation failed before the rollout ever ran."""

    reason: Literal["sandbox_startup_failed"] = DIAGNOSTIC_REASON_SANDBOX_STARTUP_FAILED
    sandbox_id: str | None = None
    sandbox_state: str | None = None
    attempts: int = 0
    build_timeout_sec: float | None = None
    raw_message: str = ""

    field: ClassVar[str] = "sandbox_startup_info"
    category: ClassVar[str | None] = "sandbox_setup"
    summary_description: ClassVar[str] = "failed during sandbox startup"
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("attempts", "nonnegative_integer"),
        ("build_timeout_sec", "nonnegative_number"),
    )

    def format_issue(self, task_name: str) -> str:
        return (
            f"{task_name}: sandbox startup failed (sandbox_id={self.sandbox_id or '?'}, "
            f"state={self.sandbox_state or '?'}, attempts={self.attempts}, "
            f"build_timeout_sec={self.build_timeout_sec if self.build_timeout_sec is not None else '?'})"
        )


@dataclass
class TransportClosedDiagnostic(Diagnostic):
    """ACP transport pipe closed — process died or remote session was killed.

    Replaces the regex-parsed dict that ``_parse_transport_error`` used to
    reconstruct from the stringified ``ConnectionError`` (issue #504).
    """

    reason: Literal["transport_closed"] = DIAGNOSTIC_REASON_TRANSPORT_CLOSED
    raw_message: str = ""
    process_exit_code: int | None = None
    process_pid: int | None = None
    transport_diagnosis: str = "unknown"
    stderr_snippet: str | None = None
    # Populated by Rollout._probe_sandbox_health() — sandbox liveness
    # checks happen after the exception lands so they live alongside the
    # source-emitted fields here.
    sandbox_reachable: bool | None = None
    sandbox_probe_rc: int | None = None
    sandbox_probe_stdout: str | None = None
    sandbox_probe_error: str | None = None
    sandbox_probe_error_type: str | None = None
    sandbox_probe_traceback: str | None = None
    # The kills the sandbox cgroup's OOM killer counted (memory.events
    # oom_kill), read by the same probe; None when it could not say. An exit
    # is named a memory kill only with this evidence.
    oom_kills: int | None = None

    field: ClassVar[str] = "transport_error_info"
    category: ClassVar[str | None] = "pipe_closed"
    summary_description: ClassVar[str] = "lost transport (pipe closed / rc=255)"
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("process_exit_code", "integer"),
        ("sandbox_reachable", "bool"),
        ("sandbox_probe_rc", "integer"),
        ("oom_kills", "nonnegative_integer"),
    )

    def format_issue(self, task_name: str) -> str:
        rc = self.process_exit_code if self.process_exit_code is not None else "?"
        reachable = "?" if self.sandbox_reachable is None else self.sandbox_reachable
        return (
            f"{task_name}: transport closed (rc={rc}, "
            f"diagnosis={self.transport_diagnosis}, sandbox_reachable={reachable})"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize, dropping fields that were never populated.

        The legacy regex-parser only included fields it could match — drop
        the same way so result.json stays compact and tests that compare
        explicit dicts continue to work.
        """
        raw = asdict(self)
        out: dict[str, Any] = {}
        for k, v in raw.items():
            if v is None and k in {
                "stderr_snippet",
                "process_pid",
                "sandbox_reachable",
                "sandbox_probe_rc",
                "sandbox_probe_stdout",
                "sandbox_probe_error",
                "sandbox_probe_error_type",
                "sandbox_probe_traceback",
                "oom_kills",
            }:
                continue
            if k == "raw_message" and not v:
                continue
            out[k] = v
        return out

    def to_results_jsonl_details(self) -> dict[str, Any]:
        details = super().to_results_jsonl_details()
        allowed_diagnoses = {
            "unknown",
            "process_exited",
            "remote_session_killed",
            "pty_startup_timeout",
            "pty_error",
            "pty_closed",
            "acp_launcher_not_found",
            "acp_initialize_timeout",
            "acp_session_new_timeout",
        }
        details["transport_diagnosis"] = (
            self.transport_diagnosis
            if isinstance(self.transport_diagnosis, str)
            and self.transport_diagnosis in allowed_diagnoses
            else "unknown"
        )
        return details


@dataclass
class VerifierTimeoutDiagnostic(Diagnostic):
    """Verifier exceeded its timeout budget.

    ``scored`` says how the trial counts it: True, a score of 0 (the test
    command had been issued and had not recorded that its tests ended, so
    the timeout is the submission's); False, unscored (``verifier_error``
    names why: the command never started, or the sandbox did not answer
    whether its tests had ended). Records from before ``scored`` read False.

    A scored timeout kills the tests' process tree and keeps what they wrote
    in ``verifier/``, with each reward file renamed ``timeout-<name>``:
    ``processes_killed`` counts the processes killed (None when the sandbox
    did not say), ``partial_output_files`` and ``partial_output_bytes`` the
    regular files in ``verifier/`` afterwards, and ``partial_output_error``
    says why keeping them failed. All four stay None on an unscored timeout.
    """

    timeout_budget_sec: float = 0.0
    elapsed_sec: float = 0.0
    task_name: str = ""
    scored: bool = False
    processes_killed: int | None = None
    partial_output_files: int | None = None
    partial_output_bytes: int | None = None
    partial_output_error: str | None = None

    field: ClassVar[str] = "verifier_timeout_info"
    category: ClassVar[str | None] = "verifier_timeout"
    channel: ClassVar[str] = "verifier_error"
    summary_description: ClassVar[str] = "had verifier timeouts"
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("timeout_budget_sec", "nonnegative_number"),
        ("elapsed_sec", "nonnegative_number"),
    )

    def format_issue(self, task_name: str) -> str:
        if self.scored:
            return (
                f"{task_name}: verifier timed out "
                f"(budget={self.timeout_budget_sec}s, elapsed={self.elapsed_sec}s) — "
                "the test command ran past its deadline; scored 0"
            )
        return (
            f"{task_name}: verifier timed out "
            f"(budget={self.timeout_budget_sec}s, elapsed={self.elapsed_sec}s) — "
            f"measurement invalid (verifier never produced reward)"
        )


@dataclass
class RewardOutOfRangeDiagnostic(Diagnostic):
    """The verifier wrote a reward outside the task's range (#1178).

    The trial is unscored and the number is kept as written: ``key`` is the
    reward key (``reward``, a metric, or ``metrics.<name>``), ``value`` the
    raw number, ``reward_range`` the range it was checked against
    (``declared`` when the task's ``[verifier] reward_range`` set it), and
    ``file`` the reward file in the trial folder. A regrade, or a task that
    declares the wider range it means, can score it later.
    """

    key: str = "reward"
    value: float = 0.0
    reward_range: tuple[float, float] = (0.0, 1.0)
    declared: bool = False
    file: str | None = None
    # Integrity audit or off: the reward is the number as test.sh wrote it
    # and this is its note; strict scores 0 (False).
    recorded_as_written: bool = False

    field: ClassVar[str] = "reward_out_of_range_info"
    category: ClassVar[str | None] = "reward_out_of_range"
    channel: ClassVar[str] = "verifier_error"
    summary_description: ClassVar[str] = "had rewards out of range"
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("declared", "bool"),
    )

    @classmethod
    def from_error(cls, error: Any) -> RewardOutOfRangeDiagnostic:
        """Build from a :class:`benchflow.rewards.validation.RewardOutOfRange`."""
        lo, hi = error.reward_range
        return cls(
            key=str(error.key),
            value=float(error.value),
            reward_range=(float(lo), float(hi)),
            declared=bool(error.declared),
            file=getattr(error, "file", None),
        )

    def note(self) -> str:
        """The trial's note on a reward recorded as written."""
        lo, hi = self.reward_range
        where = f"the task's reward_range [{lo}, {hi}]" if self.declared else "0-1"
        return (
            f"reward outside {where}: {self.key} = {self.value!r}, "
            "recorded as test.sh wrote it"
        )

    def format_issue(self, task_name: str) -> str:
        if self.recorded_as_written:
            return f"{task_name}: {self.note()}"
        lo, hi = self.reward_range
        return (
            f"{task_name}: reward out of range ({self.key}={self.value!r}, "
            f"outside [{lo}, {hi}]) — unscored, the raw value is kept"
        )


@dataclass
class ProviderApiErrorDiagnostic(Diagnostic):
    """Every captured provider API request failed — no model response ever
    reached the agent (rate limit, auth rejection, quota, model-not-found,
    5xx) — or the agent's turn ended on a call that failed with 429 or a 5xx
    (its model never answered that call). Proxy-proven: built from the usage
    proxy's captured exchange status codes only (#546/#564 — bodies/headers
    are never read)."""

    subcategory: str = "provider_error"
    transient: bool = False
    dominant_status: int | None = None
    status_counts: dict[str, int] | None = None
    total_requests: int = 0
    failed_requests: int = 0
    fingerprint: str = ""
    # What the verifier gave a trial whose agent's last call failed: the
    # model never answered it, so that reward is not the model's score.
    reward_withheld: dict[str, Any] | None = None

    field: ClassVar[str] = "api_error_info"
    category: ClassVar[str | None] = "api_error"
    summary_description: ClassVar[str] = "failed on provider API errors"
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("transient", "bool"),
        ("dominant_status", "http_failure_status"),
        ("total_requests", "nonnegative_integer"),
        ("failed_requests", "nonnegative_integer"),
    )

    def to_results_jsonl_details(self) -> dict[str, Any]:
        details = super().to_results_jsonl_details()
        allowed_subcategories = {
            "auth",
            "quota",
            "model_not_found",
            "rate_limit",
            "provider_error",
            "rejected_request",
        }
        details["subcategory"] = (
            self.subcategory
            if isinstance(self.subcategory, str)
            and self.subcategory in allowed_subcategories
            else "provider_error"
        )
        if isinstance(self.status_counts, dict):
            status_counts: dict[str, int] = {}
            for status, count in self.status_counts.items():
                if not isinstance(status, (str, int)) or isinstance(status, bool):
                    continue
                try:
                    status_code = int(status)
                except (TypeError, ValueError, OverflowError):
                    continue
                if (
                    400 <= status_code <= 599
                    and isinstance(count, int)
                    and not isinstance(count, bool)
                    and count >= 0
                    and _finite_results_number(count)
                ):
                    status_counts[str(status_code)] = count
            if status_counts:
                details["status_counts"] = status_counts
        return details

    def format_issue(self, task_name: str) -> str:
        kind = "transient" if self.transient else "permanent"
        return (
            f"{task_name}: provider api error [{self.subcategory}/{kind}] "
            f"HTTP {self.dominant_status} on "
            f"{self.failed_requests}/{self.total_requests} requests — "
            f"measurement invalid (agent never got a model response)"
        )


@dataclass
class SuspectedApiErrorDiagnostic(Diagnostic):
    """Zero-signal rollout: the agent ended its turn with zero tokens AND
    zero tool calls and no error — the signature of a provider API failure
    swallowed inside the agent (e.g. a model id rejected against the agent's
    own catalog before any request is issued)."""

    total_tokens: int = 0
    n_tool_calls: int = 0
    total_requests: int = 0
    failed_requests: int = 0

    field: ClassVar[str] = "suspected_api_error_info"
    category: ClassVar[str | None] = "suspected_api_error"
    summary_description: ClassVar[str] = (
        "ended with zero model/tool activity (suspected provider api error)"
    )
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("total_tokens", "nonnegative_integer"),
        ("n_tool_calls", "nonnegative_integer"),
        ("total_requests", "nonnegative_integer"),
        ("failed_requests", "nonnegative_integer"),
    )

    def format_issue(self, task_name: str) -> str:
        return (
            f"{task_name}: suspected provider api error — agent ended with "
            f"{self.total_tokens} tokens and {self.n_tool_calls} tool calls "
            f"({self.failed_requests}/{self.total_requests} captured requests "
            f"failed) — measurement suspect"
        )


AGENT_INTEGRATION = "agent_integration"


class AgentModelNotOfferedError(RuntimeError):
    """The agent's session does not offer the requested model.

    codex-acp validates ``session/set_model`` against the models its session
    advertises and answers any other id with an opaque ``-32603``, the same on
    every retry. The trial is an unscored ``agent_model`` integration failure
    that is not retried; the message names the offered models.
    """

    cause = "agent_model"
    #: What says so: the session's own list of the models it offers.
    evidence_source = "session/new availableModels"

    def __init__(self, agent: str, model: str, offered: list[str]) -> None:
        self.agent = agent
        self.model = model
        self.offered = tuple(offered)
        super().__init__(
            f"agent integration failure [agent_model]: {agent} does not offer "
            f"model {model!r} for this login; it offers: {', '.join(offered)}"
        )


class AgentEffortNotOfferedError(AgentModelNotOfferedError):
    """The agent's session offers the model, but not at the requested effort.

    codex-acp lists one ``model[effort]`` id per effort a model takes, and its
    ``session/set_model`` refuses any other effort. BenchFlow used to pick the
    model's ``medium`` variant instead, so a run asked for ``xhigh`` ran at
    ``medium``. Raised before the prompt: an unscored ``agent_effort``
    integration failure, not retried; ``offered`` holds the efforts.
    """

    cause = "agent_effort"

    def __init__(self, agent: str, model: str, effort: str, offered: list[str]) -> None:
        RuntimeError.__init__(
            self,
            f"agent integration failure [agent_effort]: {agent} does not offer "
            f"reasoning effort {effort!r} for model {model!r}; it offers: "
            f"{', '.join(offered) or 'no effort'}",
        )
        self.agent = agent
        self.model = model
        self.effort = effort
        self.offered = tuple(offered)


@dataclass
class IntegrationFailureDiagnostic(Diagnostic):
    """The agent did nothing useful because its integration broke.

    Set by :mod:`benchflow.integration_health`; the reward is withheld
    (``reward_withheld`` keeps what the verifier gave the untouched
    workspace) and the trial is unscored.
    """

    cause: str = "no_activity"
    evidence: str = ""
    evidence_source: str = ""
    tool_calls: int = 0
    agent_messages: int = 0
    agent_thoughts: int = 0
    output_tokens: int | None = None
    agent_seconds: float | None = None
    reward_withheld: dict[str, Any] | None = None

    field: ClassVar[str] = "integration_failure_info"
    category: ClassVar[str | None] = AGENT_INTEGRATION
    summary_description: ClassVar[str] = (
        "did nothing because the agent integration broke (unscored)"
    )
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = (
        ("tool_calls", "nonnegative_integer"),
        ("agent_messages", "nonnegative_integer"),
        ("agent_thoughts", "nonnegative_integer"),
        ("output_tokens", "nonnegative_integer"),
        ("agent_seconds", "nonnegative_number"),
    )

    def format_issue(self, task_name: str) -> str:
        return (
            f"{task_name}: agent integration failure [{self.cause}] — "
            f"{self.evidence[:160]} ({self.evidence_source}) — unscored"
        )


@dataclass
class UsageLimitDiagnostic(Diagnostic):
    """The login ran out of subscription usage (a typed ``UsageLimitError``).

    Set by the rollout when the agent reports that its login's usage limit is
    spent. ``login`` is a label (``CLAUDE_CODE_OAUTH_TOKEN (environment)``),
    never a credential; ``resets_at`` is ISO 8601 UTC or None.
    """

    login: str | None = None
    window: str | None = None
    resets_at: str | None = None
    detail: str = ""

    field: ClassVar[str] = "usage_limit_info"
    category: ClassVar[str | None] = "usage_limit"
    summary_description: ClassVar[str] = (
        "stopped on the login's usage limit (unscored; not retried)"
    )
    # Only the category reaches trainer artifacts; the fields are free text.
    results_jsonl_fields: ClassVar[tuple[tuple[str, ResultsJsonlFieldKind], ...]] = ()

    @classmethod
    def from_error(cls, error: Any) -> UsageLimitDiagnostic:
        """From a :class:`benchflow.agents.errors.UsageLimitError`."""
        return cls(**error.to_dict())

    def format_issue(self, task_name: str) -> str:
        where = f" on login {self.login}" if self.login else ""
        window = f" {self.window} window" if self.window else ""
        resets = f", resets {self.resets_at}" if self.resets_at else ""
        return f"{task_name}: usage limit reached{where}{window}{resets} — unscored"


# Public registry — every diagnostic kind goes here exactly once. The order is
# precedence: a channel's category is the first one set (category_for_channel).
# A usage limit outranks everything; an integration failure replaces the error
# it was judged from, such as a wall-clock timeout the agent did nothing before.
DIAGNOSTIC_REGISTRY: tuple[type[Diagnostic], ...] = (
    UsageLimitDiagnostic,
    IntegrationFailureDiagnostic,
    IdleTimeoutDiagnostic,
    AgentPromptTimeoutDiagnostic,
    PhaseTimeoutDiagnostic,
    SandboxStartupDiagnostic,
    TransportClosedDiagnostic,
    VerifierTimeoutDiagnostic,
    RewardOutOfRangeDiagnostic,
    ProviderApiErrorDiagnostic,
    SuspectedApiErrorDiagnostic,
    PostTurnFailureDiagnostic,
)

# field_name → Diagnostic class, for check_results lookup.
DIAGNOSTIC_BY_FIELD: dict[str, type[Diagnostic]] = {
    d.field: d for d in DIAGNOSTIC_REGISTRY
}


# Diagnostic-carrying exceptions


class IdleTimeoutError(TimeoutError):
    """Raised by the idle watchdog when the agent stops producing activity.

    Carries an :class:`IdleTimeoutDiagnostic` instance via ``.diagnostic`` —
    serialize via ``exc.diagnostic.to_dict()`` to recover the result.json
    payload (issue #503).
    """

    def __init__(self, message: str, diagnostic: IdleTimeoutDiagnostic) -> None:
        super().__init__(message)
        self.diagnostic: IdleTimeoutDiagnostic = diagnostic


class TransportClosedError(ConnectionError):
    """Raised at the source (``sandbox/process.py``) when an ACP transport dies.

    Carries a structured :class:`TransportClosedDiagnostic`, so downstream
    code never has to regex-parse the human-readable error string to
    recover ``rc``, ``pid``, ``diagnosis``, or ``stderr_snippet``
    (issue #504).
    """

    def __init__(self, message: str, diagnostic: TransportClosedDiagnostic) -> None:
        super().__init__(message)
        self.diagnostic: TransportClosedDiagnostic = diagnostic


# SandboxStartupError lives in ``benchflow.sandbox.protocol`` (not here)
# so a base install can import it without pulling Daytona/Modal SDKs —
# see ``tests/test_base_install_imports.py``. It carries a
# :class:`SandboxStartupDiagnostic` via its ``.diagnostic`` attribute.


# Collector — replaces 4 parallel _*_info slots on Rollout


class RolloutDiagnostics:
    """Collects diagnostics observed during one rollout.

    Replaces the ``_idle_timeout_info`` / ``_sandbox_startup_info`` /
    ``_transport_error_info`` / ``_verifier_timeout_info`` quadruple on
    ``Rollout`` with a single keyed bag. Serialization to result.json
    keeps the legacy flat field names so existing tooling does not break
    (issue #503).
    """

    def __init__(self) -> None:
        self._events: dict[str, Diagnostic] = {}
        self._restored_fields: dict[str, set[str]] = {}

    def set(self, diagnostic: Diagnostic) -> None:
        """Record a diagnostic, keyed by its result.json field name."""
        self._events[diagnostic.field] = diagnostic
        self._restored_fields.pop(diagnostic.field, None)

    def get(self, field_name: str) -> Diagnostic | None:
        return self._events.get(field_name)

    def capture_timeout(self, exc: BaseException) -> None:
        """Extract a structured timeout diagnostic from a TimeoutError, if present.

        Idle-watchdog and BenchFlow-owned wall-clock prompt timeouts both carry
        typed diagnostics. Provider/client ``TimeoutError`` exceptions do not.
        """
        diag = getattr(exc, "diagnostic", None)
        if isinstance(diag, (IdleTimeoutDiagnostic, AgentPromptTimeoutDiagnostic)):
            self.set(diag)

    def capture_idle(self, exc: BaseException) -> None:
        """Backward-compatible alias for older call sites."""
        self.capture_timeout(exc)

    def capture_transport(self, exc: ConnectionError) -> None:
        """Record the transport-closed diagnostic.

        Typed :class:`TransportClosedError` raised by
        ``sandbox/process.py`` carries the structured fields directly
        (issue #504). Bare ``ConnectionError`` s (third-party SDK paths)
        fall back to a minimal diagnostic so result.json still has a
        populated ``transport_error_info`` block.
        """
        diag = getattr(exc, "diagnostic", None)
        if isinstance(diag, TransportClosedDiagnostic):
            self.set(diag)
            return
        self.set(
            TransportClosedDiagnostic(
                raw_message=str(exc)[:500], transport_diagnosis="unknown"
            )
        )

    def to_result_fields(self) -> dict[str, dict[str, Any] | None]:
        """Return the flat ``{field_name: dict|None}`` view for result.json.

        Includes every registered diagnostic field — absent ones serialize
        to ``None`` so the result schema stays stable. Free text in them (a
        transport's ``raw_message`` and ``stderr_snippet``, a probe's output
        and traceback, a startup or verifier error, integration evidence, a
        usage limit's detail) can quote a provider's answer or a command
        line: every value is masked as the trajectory is
        (``redact_trajectory_obj``), as result.json's ``error`` is.
        """
        from benchflow.trajectories.types import redact_trajectory_obj

        return {
            d.field: redact_trajectory_obj(self._events[d.field].to_dict())
            if d.field in self._events
            else None
            for d in DIAGNOSTIC_REGISTRY
        }

    def to_results_jsonl_block(
        self,
        *,
        error_category: str | None,
        verifier_error_category: str | None,
    ) -> dict[str, Any] | None:
        """Return a compact, safe diagnostics block for ``results.jsonl``.

        Events are retained observations and may outlive a recovered error.
        Top-level channel categories describe current status; consumers must
        not infer an active failure solely from a historical event category.
        """
        from benchflow._utils.scoring import ERROR_CATEGORIES, VERIFIER_ERROR_CATEGORIES

        error_category = (
            error_category
            if isinstance(error_category, str) and error_category in ERROR_CATEGORIES
            else None
        )
        verifier_error_category = (
            verifier_error_category
            if isinstance(verifier_error_category, str)
            and verifier_error_category in VERIFIER_ERROR_CATEGORIES
            else None
        )
        events: dict[str, dict[str, Any]] = {}
        for diagnostic_cls in DIAGNOSTIC_REGISTRY:
            diagnostic = self._events.get(diagnostic_cls.field)
            if diagnostic is None or type(diagnostic) is not diagnostic_cls:
                continue
            event: dict[str, Any] = {"channel": diagnostic_cls.channel}
            if diagnostic_cls.category is not None:
                event["category"] = diagnostic_cls.category
            details = diagnostic.to_results_jsonl_details()
            present = self._restored_fields.get(diagnostic_cls.field)
            if present is not None:
                # Dataclass defaults must not manufacture measurements absent
                # from an older saved result.
                details = {
                    key: value
                    for key, value in details.items()
                    if key in present
                    or (
                        key == "pending_tool_call_count"
                        and "pending_tool_call_ids" in present
                    )
                }
            if details:
                event["details"] = details
            events[diagnostic_cls.field] = event

        if error_category is None and verifier_error_category is None and not events:
            return None

        block: dict[str, Any] = {"schema_version": 1}
        if error_category is not None:
            block["error_category"] = error_category
        if verifier_error_category is not None:
            block["verifier_error_category"] = verifier_error_category
        if events:
            block["events"] = events
        return block

    @classmethod
    def from_result_fields(cls, source: dict[str, Any]) -> RolloutDiagnostics:
        """Recover registered typed events; unknown fields never become exports."""
        diagnostics = cls()
        for diagnostic_cls in DIAGNOSTIC_REGISTRY:
            value = source.get(diagnostic_cls.field)
            if isinstance(value, dict):
                diagnostics.set(
                    diagnostic_cls(
                        **{
                            k: v
                            for k, v in value.items()
                            if k in diagnostic_cls._init_fields()
                        }
                    )
                )
                diagnostics._restored_fields[diagnostic_cls.field] = {
                    key for key in value if isinstance(key, str)
                }
        return diagnostics

    def category_for_channel(self, channel: str) -> str | None:
        """Return the structured error category for a result channel, if any."""
        for diagnostic_cls in DIAGNOSTIC_REGISTRY:
            diagnostic = self._events.get(diagnostic_cls.field)
            if (
                diagnostic is not None
                and diagnostic_cls.channel == channel
                and diagnostic_cls.category
            ):
                return diagnostic_cls.category
        return None

    # Convenience accessors for callers that need to enrich an in-flight
    # diagnostic (e.g. probe_sandbox_health adds sandbox_reachable to
    # the transport diagnostic after the exception lands).
    @property
    def transport_closed(self) -> TransportClosedDiagnostic | None:
        d = self._events.get(TransportClosedDiagnostic.field)
        return d if isinstance(d, TransportClosedDiagnostic) else None


TRANSIENT_SANDBOX_TRANSPORT_MARKER = "transient sandbox transport failure"


class TransientSandboxTransportError(ConnectionError):
    """A sandbox-provider API call failed at the transport layer.

    Raised at the SDK boundary, where the vendor exception *type* is still
    alive, and carrying one stable marker so downstream classification never
    has to keep a census of vendor message prefixes.

    This exists because the vendor prefix is the wrong thing to match on.
    The Daytona SDK stamps a different prefix per method — "Failed to
    execute session command: ", "Failed to upload files: ", "Failed to get
    file info: " — while the *failure* is identical in every case: an httpx
    timeout or disconnect against the toolbox API, with an empty message.
    Enumerating those prefixes in the classifier means one entry per vendor
    method, silently incomplete the moment the SDK adds or renames one, and
    it also over-matches: a permanent 401/400/409 shares the prefix but is
    not transient. Deciding at the raise site, where
    ``_is_daytona_transient_retry_error`` can inspect the real class, keeps
    both halves honest.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(f"{TRANSIENT_SANDBOX_TRANSPORT_MARKER}: {detail}")


# Summary / check_results helpers driven by the registry


def rewards_outside_range_summary(
    results: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """summary.json's note on the trials whose reward is outside the range,
    recorded as test.sh wrote it (integrity audit or off); {} when none."""
    rows = []
    for name, result in sorted(results.items()):
        info = result.get(RewardOutOfRangeDiagnostic.field)
        if not isinstance(info, Mapping) or info.get("recorded_as_written") is not True:
            continue
        note = RewardOutOfRangeDiagnostic.format_issue_from_dict(str(name), dict(info))
        rows.append({"task": str(name), "reward": info.get("value"), "note": note})
    if not rows:
        return {}
    return {"rewards_outside_range": {"count": len(rows), "trials": rows}}


def summary_warning(diagnostic_cls: type[Diagnostic], count: int, total: int) -> str:
    """Format the one-line warning the job summary emits for a diagnostic."""
    pct = (count / total * 100) if total else 0.0
    return (
        f"{count} tasks ({pct:.0f}%) {diagnostic_cls.summary_description} — "
        f"error in result.json has the cause ({diagnostic_cls.field} has "
        "details when set)"
    )


def format_issue_for_field(
    field_name: str, task_name: str, info: dict[str, Any] | None
) -> str:
    """Render the per-task check_results invalidation line for a diagnostic.

    Falls back to a generic format when the diagnostic dict is absent —
    matches the legacy ``infra_errors.append(f"{task}: {err}")`` branch.
    """
    cls = DIAGNOSTIC_BY_FIELD.get(field_name)
    if cls is None or not info:
        return f"{task_name}: (no {field_name})"
    return cls.format_issue_from_dict(task_name, info)


__all__ = [
    "Diagnostic",
    "IdleTimeoutDiagnostic",
    "PhaseTimeoutDiagnostic",
    "PostTurnFailureDiagnostic",
    "SandboxStartupDiagnostic",
    "TransportClosedDiagnostic",
    "VerifierTimeoutDiagnostic",
    "IntegrationFailureDiagnostic",
    "UsageLimitDiagnostic",
    "DIAGNOSTIC_REGISTRY",
    "DIAGNOSTIC_BY_FIELD",
    "IdleTimeoutError",
    "TransportClosedError",
    "RolloutDiagnostics",
    "TRANSIENT_SANDBOX_TRANSPORT_MARKER",
    "TransientSandboxTransportError",
    "summary_warning",
    "format_issue_for_field",
]
