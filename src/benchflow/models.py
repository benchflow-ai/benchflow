"""Data classes and exceptions for benchflow results.

Related: rollout.py (produces RolloutResult), evaluation.py (aggregates results),
_scoring.py (extracts rewards and classifies errors from results).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from benchflow._utils.aware_time import aware
from benchflow.usage_tracking import (
    UsageSource,
    legacy_usage_source,
    result_usage_source,
)

if TYPE_CHECKING:
    from benchflow._utils.reachable_write import ReachablePath
    from benchflow._utils.scoring import ScoreOutcome, VerifierStatus
    from benchflow.review.outcome import ScoringResult
    from benchflow.rewards.events import RewardEvent

TrajectorySource = Literal["acp", "scraped", "partial_acp", "hosted_env"]
"""Provenance label for a captured trajectory. See RunResult.trajectory_source.

``"hosted_env"`` marks UNTRUSTED imported evidence produced by an external
hub (e.g. PrimeIntellect Verifiers). The events are reconstructed from
``vf-eval`` results, not captured over BenchFlow's ACP transport.
"""


class AgentInstallError(RuntimeError):
    """Agent installation failed in the sandbox.

    Raised by ``agents.install.install_agent()`` when the agent's install
    script exits non-zero. ``diagnostics`` contains the last N lines of
    output for triage; ``log_path`` points to the full log on disk.
    """

    def __init__(
        self,
        agent: str,
        return_code: int,
        stdout: str,
        diagnostics: str,
        log_path: str | ReachablePath = "",
    ):
        self.agent = agent
        self.return_code = return_code
        self.stdout = stdout
        self.diagnostics = diagnostics
        self.log_path = log_path
        super().__init__(f"Agent {agent} install failed (rc={return_code})")


class AgentTimeoutError(RuntimeError):
    """Agent execution exceeded the allowed wall-clock time.

    Raised by ``_acp_run.execute_prompts()`` when the agent does not
    complete within ``timeout_sec`` seconds.
    """

    def __init__(self, agent: str, timeout_sec: float):
        self.agent = agent
        self.timeout_sec = timeout_sec
        super().__init__(f"Agent {agent} timed out after {timeout_sec}s")


def _installed(receipt: dict[str, Any] | None, role: str) -> str | None:
    """One part of a harness receipt as ``package@version``, or None."""
    part = receipt.get(role) if isinstance(receipt, dict) else None
    if not isinstance(part, dict) or part.get("source") != "installed-package":
        return None
    package, version = part.get("package"), part.get("version")
    return f"{package}@{version}" if package and version else None


def rollout_time(value: str) -> datetime:
    """A rollout's ``started_at``/``finished_at`` from result.json, always with
    a time zone. Results written before they carried one hold the writer's
    local time (``datetime.now()``), so a naive value gets this machine's
    offset, as the writer's ``astimezone()`` gives a new one."""
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo is not None else moment.astimezone()


class RolloutResult:
    """Outcome of a single rollout execution.

    Attributes:
        task_name:    Task directory name (e.g. "swe-bench/django__django-11848").
        rollout_name:   Unique trial identifier within a job run.
        rewards:      Verifier-produced reward dict (e.g. {"exact_match": 1.0}).
                      None if verification was skipped or failed.
        scoring:      Explicit gate verdict for automatically reviewed tasks.
                      Its pass flag is independent of the quality reward.
        purpose:      Distinguishes task trials from nested reviewer runs.
        trajectory:   Ordered list of ACP session-update dicts (tool calls,
                      messages, thoughts) captured during execution.
        agent:        Harness name from the registry (e.g. "codex-acp").
        agent_name:   Name reported by the agent via ACP initialize handshake.
        model:        Model ID used (e.g. "google/gemini-3.5-flash-lite").
        n_tool_calls: Total tool calls observed during the session.
        n_skill_invocations: Total skill tool calls observed in structured ACP
                      trajectory events. Counts only ``tool_call`` events whose
                      structured ``kind`` is ``"skill"``.
        n_prompts:    Number of user prompts sent to the agent.
        n_input_tokens: Uncached input tokens (cache reads and writes
                      are their own fields), or None when unknown.
        n_output_tokens: Output tokens, reasoning included, or None when
                      unknown.
        n_cache_read_tokens: Provider prompt-cache read tokens, or None when
                      provider telemetry was unavailable.
        n_cache_creation_tokens: Alias of ``n_cache_write_tokens``, kept for
                      one release.
        n_cache_write_tokens: Prompt-cache write tokens, or None when the
                      source reports none (OpenAI reports no cache writes).
        n_cache_write_5m_tokens: The 5-minute part of the cache writes, where
                      the source splits them (Anthropic), else None.
        n_cache_write_1h_tokens: The 1-hour part, likewise.
        total_tokens: Sum of the known parts (uncached input, output, cache
                      reads and writes), or None when input or output is
                      unknown.
        cost_usd:     Cost in USD, or None when unknown.
        usage_source: Where the tokens came from: "stream_log",
                      "session_log", "end_of_turn", "proxy" or "provider";
                      None when nothing counted them. The constructor also
                      takes the earlier names and maps them.
        usage_source_legacy: The earlier name ("provider_response",
                      "agent_native_acp", "unavailable"; "agent-reported" or
                      "none" for an agent that routes its own model calls,
                      never metered).
        cost_source:  "provider" (the provider's billed figure) or
                      "list_price_estimate" (tokens at list prices), or None
                      when cost_usd is None.
        price_table_date: The date of the price table cost_usd used, when
                      known.
        price_source: Who priced cost_usd ("litellm", "agent_session_log",
                      "list_price", "provider"), or None.
        usage_incomplete: True when the tokens, and the cost priced from them,
                      are those of some of the trial's calls only (a turn cut
                      off before its usage report that no log counted), with
                      ``usage_incomplete_reason``; None otherwise.
        usage_details: Optional source-specific telemetry details.
        judge_usage:  The verifier's LLM judge calls: their tokens and cost in
                      the token and cost fields above, never added to them
                      (``benchflow.rewards.judge_usage``); None when no
                      judge ran.
        error:        Error description string, or None on success.
        error_category: Stable category for ``error``, or None on success.
        verifier_error: Verifier error description, or None if verifier succeeded
                      or was not reached. Separate from ``error`` (agent errors).
        verifier_error_category: Stable category for ``verifier_error``, or None.
        export_error: Skill-export error description, or None if export succeeded
                      or was not configured. Separate from ``error`` (which would
                      mis-classify export-time infra failures as agent failures)
                      and ``verifier_error``. See #389 follow-up.
        partial_trajectory: True when the trajectory was salvaged from a timed-out
                      or crashed session and may be incomplete.
        trajectory_source: Provenance label for ``trajectory`` — one of
                      ``"acp"`` (trusted), ``"scraped"`` (UNTRUSTED, agent-writable,
                      forgeable), ``"partial_acp"`` (partial ACP capture). Verifier
                      and metrics consumers decide trust per source. None if no
                      trajectory was captured.
        reward_events: Dense and terminal reward events from Rubric scoring.
                      None when the new reward pipeline was not used.
        evolved_skills: The skills the rollout's agent generated or evolved,
                      as a ``name -> body`` dict. Populated only by a
                      continual-learning (``sequential-shared``) rollout that
                      captured an exported skill set; None otherwise. This is
                      the data path that feeds the persistent LearnerStore.
        source_provenance: Source repository/ref/file-hash evidence for the task.
        started_at:   Wall-clock start time.
        finished_at:  Wall-clock end time.
        rollout_dir:  Directory holding this rollout's artifacts (result.json,
                      trajectory/, verifier/, ...), or None when the rollout
                      failed before the directory was created.
        retry:        The ``--retry-from-checkpoint`` outcome (status, reason,
                      checkpoint, reward, original_reward), or None. The
                      retry's reward never replaces ``rewards``.
        integrity:    The reward-integrity verdict (``integrity`` audit or
                      strict), as ``IntegrityVerdict.as_dict()``, or None when
                      the run was not audited. It never changes ``rewards``.

    Convenience properties: ``reward`` (the canonical ``rewards["reward"]``),
    ``passed`` (the scoring outcome is a pass), ``success`` (no agent, verifier
    or export error) and ``score_outcome``. ``RolloutResult.load(path)`` reads
    a finished rollout back from its ``result.json``.
    """

    def __init__(
        self,
        task_name: str,
        rollout_name: str = "",
        rewards: dict[str, Any] | None = None,
        trajectory: list[dict[str, Any]] | None = None,
        agent: str = "",
        agent_name: str = "",
        model: str | None = None,
        n_tool_calls: int = 0,
        n_skill_invocations: int = 0,
        n_prompts: int = 0,
        n_input_tokens: int | None = None,
        n_output_tokens: int | None = None,
        n_cache_read_tokens: int | None = None,
        n_cache_creation_tokens: int | None = None,
        total_tokens: int | None = None,
        cost_usd: float | None = None,
        usage_source: UsageSource | None = "unavailable",
        n_cache_write_tokens: int | None = None,
        n_cache_write_5m_tokens: int | None = None,
        n_cache_write_1h_tokens: int | None = None,
        no_usage_reason: str | None = None,
        cost_usd_provider: float | None = None,
        n_calls_cost_estimated: int | None = None,
        usage_incomplete: bool | None = None,
        usage_incomplete_reason: str | None = None,
        price_source: str | None = None,
        usage_source_legacy: str | None = None,
        cost_source: str | None = None,
        price_table_date: str | None = None,
        usage_details: dict[str, Any] | None = None,
        judge_usage: dict[str, Any] | None = None,
        error: str | None = None,
        error_category: str | None = None,
        verifier_error: str | None = None,
        verifier_error_category: str | None = None,
        export_error: str | None = None,
        partial_trajectory: bool = False,
        trajectory_source: TrajectorySource | None = None,
        reward_events: list[RewardEvent] | None = None,
        evolved_skills: dict[str, str] | None = None,
        source_provenance: dict[str, Any] | None = None,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
        scoring: ScoringResult | None = None,
        purpose: Literal["task", "reviewer"] = "task",
        parent_rollout: str | None = None,
        rollout_dir: Path | None = None,
        retry: dict[str, Any] | None = None,
        integrity: dict[str, Any] | None = None,
        harness_versions: dict[str, Any] | None = None,
        model_refusal: dict[str, Any] | None = None,
        trial_budget: dict[str, Any] | None = None,
        integration_failure_info: dict[str, Any] | None = None,
    ):
        self.task_name = task_name
        self.rollout_name = rollout_name
        self.rewards = rewards
        self.trajectory = trajectory or []
        # True when ``trajectory`` was read back from the stored, redacted copy.
        self._trajectory_stored = False
        self.agent = agent
        self.agent_name = agent_name
        self.harness_versions = harness_versions
        self.model = model
        self.n_tool_calls = n_tool_calls
        self.n_skill_invocations = n_skill_invocations
        self.n_prompts = n_prompts
        self.n_input_tokens = n_input_tokens
        self.n_output_tokens = n_output_tokens
        self.n_cache_read_tokens = n_cache_read_tokens
        # One token split: n_cache_creation_tokens is an alias of
        # n_cache_write_tokens for one release.
        write = n_cache_write_tokens
        if write is None:
            write = n_cache_creation_tokens
        self.n_cache_write_tokens = write
        self.n_cache_creation_tokens = write
        self.n_cache_write_5m_tokens = n_cache_write_5m_tokens
        self.n_cache_write_1h_tokens = n_cache_write_1h_tokens
        self.no_usage_reason = no_usage_reason
        # The provider-billed part of cost_usd, and the calls priced at list
        # price for want of a bill.
        self.cost_usd_provider = cost_usd_provider
        self.n_calls_cost_estimated = n_calls_cost_estimated
        # The tokens (and cost) are those of some of the trial's calls only.
        self.usage_incomplete = True if usage_incomplete is True else None
        self.usage_incomplete_reason = (
            usage_incomplete_reason if self.usage_incomplete else None
        )
        self.total_tokens = total_tokens
        self.cost_usd = cost_usd
        self.usage_source = result_usage_source(usage_source)
        self.usage_source_legacy = legacy_usage_source(
            usage_source, usage_source_legacy
        )
        self.cost_source = cost_source if cost_usd is not None else None
        self.price_table_date = price_table_date
        self.price_source = price_source
        self.usage_details = usage_details
        self.judge_usage = judge_usage
        self.error = error
        self.error_category = error_category
        self.verifier_error = verifier_error
        self.verifier_error_category = verifier_error_category
        self.export_error = export_error
        self.partial_trajectory = partial_trajectory
        self.trajectory_source = trajectory_source
        self.reward_events = reward_events
        self.evolved_skills = evolved_skills
        self.source_provenance = source_provenance
        self.started_at = started_at
        self.finished_at = finished_at
        self.scoring = scoring
        self.purpose = purpose
        self.parent_rollout = parent_rollout
        self.rollout_dir = rollout_dir
        # A retry from the trial's last checkpoint (benchflow.checkpoint_retry),
        # reported next to ``rewards``, never merged into them.
        self.retry = retry
        # The integrity verdict (benchflow.integrity), reported next to
        # ``rewards``, never merged into them.
        self.integrity = integrity
        # result.json's ``model_refusal``: the trial ended on a model refusal
        # or a content filter (the call and the reason), else None. Such a
        # trial is final: never retried.
        self.model_refusal = model_refusal
        # result.json's ``trial_budget``: the trial's budget, what it used and
        # what stopped it (benchflow.trial_budget); None without one.
        self.trial_budget = trial_budget
        # result.json's ``integration_failure_info``: why the agent did
        # nothing, when its integration broke and the reward was withheld
        # (benchflow.integration_health), else None.
        self.integration_failure_info = integration_failure_info

    @property
    def verifier_status(self) -> VerifierStatus | None:
        """An ungraded verifier's outcome, or None for other endings."""
        from benchflow._utils.scoring import verifier_status

        return verifier_status(self.rewards, self.verifier_error)

    @property
    def reward(self) -> float | None:
        """The canonical scalar reward; None when scoring has not completed.

        ``rewards`` retains the original verifier evidence when an incomplete
        review withholds its final score.

        >>> RolloutResult("t", rewards={"reward": 0.5, "tests": 1.0}).reward
        0.5
        >>> RolloutResult("t", error="agent crashed").reward is None
        True
        """
        from benchflow._utils.scoring import extract_reward

        value = extract_reward(
            {
                "rewards": self.rewards,
                "scoring": self.scoring.to_dict() if self.scoring is not None else None,
            }
        )
        return None if value is None else float(value)

    @property
    def passed(self) -> bool:
        """True when the rollout was scored and passed (``score_outcome == "passed"``).

        >>> RolloutResult("t", rewards={"reward": 1.0}).passed
        True
        >>> RolloutResult("t", rewards={"reward": 0.0}).score_outcome
        'failed'
        """
        return self.score_outcome == "passed"

    def to_record(self) -> dict[str, Any]:
        """One flat, JSON-safe dict of the headline fields (a CSV/JSONL row).

        >>> RolloutResult("t", rewards={"reward": 1.0}).to_record()["passed"]
        True
        """
        duration = (
            (aware(self.finished_at) - aware(self.started_at)).total_seconds()
            if self.started_at is not None and self.finished_at is not None
            else None
        )
        return {
            "task_name": self.task_name,
            "rollout_name": self.rollout_name,
            "agent": self.agent,
            # The installed harness, one column per part (result.json keeps
            # the whole receipt): "package@version", or None when unknown.
            **{
                f"harness_{role}": _installed(self.harness_versions, role)
                for role in ("adapter", "cli", "engine")
            },
            "model": self.model,
            "reward": self.reward,
            "passed": self.passed,
            "score_outcome": self.score_outcome,
            "error": self.error,
            "error_category": self.error_category,
            "verifier_error": self.verifier_error,
            "verifier_error_category": self.verifier_error_category,
            "verifier_status": self.verifier_status,
            "n_tool_calls": self.n_tool_calls,
            "n_prompts": self.n_prompts,
            "n_input_tokens": self.n_input_tokens,
            "n_output_tokens": self.n_output_tokens,
            "n_cache_read_tokens": self.n_cache_read_tokens,
            "n_cache_creation_tokens": self.n_cache_creation_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "usage_source": self.usage_source,
            "cost_source": self.cost_source,
            "price_table_date": self.price_table_date,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "duration_sec": duration,
            "rollout_dir": str(self.rollout_dir) if self.rollout_dir else None,
        }

    @property
    def verified(self) -> bool:
        """Deprecated: use ``score_outcome in ("passed", "failed")``.

        True when the verifier produced a verdict (pass or fail). Kept from the
        retired ``RuntimeResult``.
        """
        import warnings

        warnings.warn(
            "RolloutResult.verified is deprecated; use "
            'result.score_outcome in ("passed", "failed").',
            DeprecationWarning,
            stacklevel=2,
        )
        return self.score_outcome in ("passed", "failed")

    @property
    def messages(self) -> list[dict[str, Any]]:
        """Deprecated and always empty (``RuntimeResult`` never populated it).

        The agent's messages are the ``agent_message`` events in ``trajectory``.
        """
        import warnings

        warnings.warn(
            "RolloutResult.messages is deprecated and always empty; read the "
            '"agent_message" events in result.trajectory.',
            DeprecationWarning,
            stacklevel=2,
        )
        return []

    @property
    def snapshots(self) -> list[str]:
        """Deprecated and always empty (``RuntimeResult`` never populated it)."""
        import warnings

        warnings.warn(
            "RolloutResult.snapshots is deprecated and always empty; branch "
            "checkpoints are recorded in the rollout's tree.json.",
            DeprecationWarning,
            stacklevel=2,
        )
        return []

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, rollout_dir: Path | None = None
    ) -> RolloutResult:
        """Build a result from a persisted ``result.json`` payload.

        Keys the constructor does not take (``timing``, ``sandbox_id``, ...)
        are ignored; read them from the dict or the file directly. Token and
        cost fields are taken from the ``agent_result`` block when they are not
        at the top level.
        """
        import inspect

        from benchflow.review.outcome import ScoringResult

        accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
        merged = {**(data.get("agent_result") or {}), **data}
        kwargs = {k: v for k, v in merged.items() if k in accepted}
        kwargs.pop("rollout_dir", None)
        for key in ("started_at", "finished_at"):
            value = kwargs.get(key)
            if isinstance(value, str):
                try:
                    kwargs[key] = rollout_time(value)
                except ValueError:
                    kwargs[key] = None
        scoring = kwargs.get("scoring")
        if isinstance(scoring, dict):
            kwargs["scoring"] = ScoringResult.model_validate(scoring, strict=False)
        kwargs.setdefault("task_name", "")
        return cls(**kwargs, rollout_dir=rollout_dir)

    @classmethod
    def load(cls, path: str | Path) -> RolloutResult:
        """Read a finished rollout from its directory (or its ``result.json``).

        The trajectory is read from ``trajectory/acp_trajectory.jsonl`` when
        present. Raises ``FileNotFoundError`` naming the missing file.
        """
        path = Path(path)
        result_file = path if path.name.endswith(".json") else path / "result.json"
        if not result_file.is_file():
            raise FileNotFoundError(
                f"No result.json at {result_file}; pass a rollout directory "
                "(jobs/<job>/<task>__<id>) or its result.json"
            )
        rollout_dir = result_file.parent
        data = json.loads(result_file.read_text())
        result = cls.from_dict(data, rollout_dir=rollout_dir)
        traj_file = rollout_dir / "trajectory" / "acp_trajectory.jsonl"
        if traj_file.is_file():
            result.trajectory = [
                json.loads(line)
                for line in traj_file.read_text().splitlines()
                if line.strip()
            ]
            # The stored copy is redacted: integrity re-audits it.
            result._trajectory_stored = True
        return result

    @property
    def score_outcome(self) -> ScoreOutcome:
        """Canonical scoring classification shared by runtime and saved reports."""
        from benchflow._utils.scoring import counted_score_outcome

        return counted_score_outcome(
            {
                "rewards": self.rewards,
                "scoring": self.scoring.to_dict() if self.scoring else None,
                "error": self.error,
                "verifier_error": self.verifier_error,
            }
        )

    @property
    def success(self) -> bool:
        """True when the trial completed without agent, verifier, or export error.

        Agent errors (error), verifier errors (verifier_error), and skill-export
        errors (export_error) all indicate an incomplete trial. Rewards may
        still be zero on success.
        """
        return (
            self.error is None
            and self.verifier_error is None
            and self.export_error is None
            and (self.scoring is None or self.scoring.status == "complete")
        )

    def __repr__(self) -> str:
        status = (
            "OK"
            if self.success
            else f"ERROR: {self.error or self.verifier_error or self.export_error}"
        )
        return (
            f"RolloutResult(task={self.task_name}, {status}, "
            f"rewards={self.rewards}, "
            f"trajectory={len(self.trajectory)} events)"
        )


# Backward-compat alias
RunResult = RolloutResult
