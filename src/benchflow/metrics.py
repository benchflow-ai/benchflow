"""Metrics collection and aggregation for benchmark runs.

Computes pass rates, tool usage stats, timing, and error breakdowns
from trial results.
"""

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchflow._utils.reward_events import memory_score_from_result
from benchflow._utils.scoring import (
    classify_error,
    classify_score_outcome,
    classify_verifier_error,
    counted_score_outcome,
    extract_reward,
    mean_reward_caveat,
    mean_reward_every_trial,
    mean_scored_reward,
    pass_rate,
    pass_rate_excl_errors,
    reward_less_verdict,
    scored_trial_count,
    task_verifier_failure,
)
from benchflow.models import rollout_time
from benchflow.trajectories.metrics import result_skill_invocations
from benchflow.usage_tracking import UsageSource, is_trusted_usage_source

logger = logging.getLogger(__name__)


@dataclass
class TaskMetrics:
    """Metrics for a single task."""

    task_name: str
    reward: float | None = None
    n_tool_calls: int = 0
    n_skill_invocations: int = 0
    n_prompts: int = 0
    error: str | None = None
    # The category result.json records for ``error``, as the writer chose it.
    error_category: str | None = None
    verifier_error: str | None = None
    duration_sec: float = 0.0
    agent_name: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    usage_source: UsageSource | None = "unavailable"
    usage_source_legacy: str | None = None
    memory_score: float | None = None
    scoring: dict[str, Any] | None = None
    # Why the agent did nothing, when its integration broke (unscored).
    integration_cause: str | None = None

    @property
    def outcome(self) -> str:
        return self.score_outcome

    @property
    def score_outcome(self) -> str:
        """Terminal score bucket via the shared classifier (see _utils.scoring).

        Guarantees passed/failed/errored/verifier_errored are disjoint and
        exhaustive — the same classification used by ``EvaluationResult``.
        """
        return counted_score_outcome(self._result_shape)

    @property
    def _result_shape(self) -> dict[str, Any]:
        return {
            "rewards": {"reward": self.reward} if self.reward is not None else None,
            "error": self.error,
            "verifier_error": self.verifier_error,
            "scoring": self.scoring,
        }

    @property
    def passed(self) -> bool:
        return self.score_outcome == "passed"

    @property
    def failed(self) -> bool:
        return self.score_outcome == "failed"

    @property
    def errored(self) -> bool:
        return self.score_outcome == "errored"

    @property
    def verifier_errored(self) -> bool:
        """Backward-compatible alias for verifier-error evidence."""
        return self.has_verifier_error_evidence

    @property
    def has_verifier_error_evidence(self) -> bool:
        """True when the task carries verifier-error evidence."""
        return self.verifier_error is not None

    @property
    def score_verifier_errored(self) -> bool:
        """True when the disjoint score bucket is verifier_errored."""
        return self.score_outcome == "verifier_errored"

    @property
    def ungraded_verifier_error(self) -> bool:
        """The verifier diagnostic count includes a task-side missing grade."""
        return self.score_verifier_errored or task_verifier_failure(self._result_shape)

    @property
    def completed(self) -> bool:
        """True when task reached a terminal non-error reward state."""
        return classify_score_outcome(self._result_shape) in ("passed", "failed")


@dataclass
class BenchmarkMetrics:
    """Aggregated metrics for a benchmark run."""

    benchmark: str
    agent: str
    model: str
    tasks: list[TaskMetrics] = field(default_factory=list)

    @property
    def total(self) -> int:
        """Trials counted (one per trial; see collect_metrics)."""
        return len(self.tasks)

    @property
    def passed(self) -> int:
        """Trials whose score outcome is a pass."""
        return sum(1 for t in self.tasks if t.passed)

    @property
    def failed(self) -> int:
        """Trials scored below a pass."""
        return sum(1 for t in self.tasks if t.failed)

    @property
    def errored(self) -> int:
        """Trials that ended with an agent error and no score."""
        return sum(1 for t in self.tasks if t.errored)

    @property
    def verifier_errored(self) -> int:
        """Ungraded verifier errors, including task-attributed unusable grades."""
        return sum(t.ungraded_verifier_error for t in self.tasks)

    @property
    def score_verifier_errored(self) -> int:
        """Count of tasks whose disjoint score bucket is verifier_errored."""
        return sum(1 for t in self.tasks if t.score_verifier_errored)

    @property
    def score(self) -> float:
        """Pass rate over all tasks."""
        return pass_rate(passed=self.passed, total=self.total)

    @property
    def score_excl_errors(self) -> float:
        """Pass rate excluding errored tasks."""
        return pass_rate_excl_errors(
            passed=self.passed,
            failed=self.failed,
            # Guard refusals and unusable reward files stay failures here
            # (scoring.reward_less_verdict).
            refused=sum(
                1
                for t in self.tasks
                if t.score_verifier_errored
                and reward_less_verdict(t.verifier_error) == "refused"
            ),
        )

    @property
    def mean_reward(self) -> float | None:
        """Mean reward over every trial, an unscored one counting as 0."""
        return mean_reward_every_trial(t._result_shape for t in self.tasks)

    @property
    def mean_reward_scored_only(self) -> float | None:
        """Mean reward over scored trials only (BenchFlow 0.7's mean_reward); None when none."""
        return mean_scored_reward(t._result_shape for t in self.tasks)

    @property
    def mean_reward_scored_only_n(self) -> int:
        """Trials in the scored-only mean, including counted refusals."""
        return scored_trial_count(t._result_shape for t in self.tasks)

    @property
    def avg_tool_calls(self) -> float:
        """Average tool calls per completed task."""
        completed = [t for t in self.tasks if t.completed]
        return (
            sum(t.n_tool_calls for t in completed) / len(completed)
            if completed
            else 0.0
        )

    @property
    def avg_skill_invocations(self) -> float:
        """Average structured skill invocations per completed task."""
        completed = [t for t in self.tasks if t.completed]
        return (
            sum(t.n_skill_invocations for t in completed) / len(completed)
            if completed
            else 0.0
        )

    @property
    def avg_duration(self) -> float:
        """Average duration per completed task (seconds)."""
        completed = [t for t in self.tasks if t.completed and t.duration_sec > 0]
        return (
            sum(t.duration_sec for t in completed) / len(completed)
            if completed
            else 0.0
        )

    @property
    def error_breakdown(self) -> dict[str, int]:
        """Count errors by category: the one result.json records, else the
        one the error's text gets (a result from before categories)."""
        breakdown: dict[str, int] = {}
        for t in self.tasks:
            if not t.errored:
                continue
            category = t.error_category or classify_error(t.error)
            if category:
                breakdown[category] = breakdown.get(category, 0) + 1
        return breakdown

    @property
    def telemetry_tasks(self) -> list[TaskMetrics]:
        """Trials with trusted token usage, errored ones included."""
        return [
            t
            for t in self.tasks
            if is_trusted_usage_source(t.usage_source, t.usage_source_legacy)
        ]

    @property
    def telemetry_completed_tasks(self) -> list[TaskMetrics]:
        """Trials in the telemetry coverage denominator: every trial."""
        return list(self.tasks)

    def _token_total(self, field: str) -> int | None:
        values = [
            value
            for t in self.telemetry_tasks
            if (value := getattr(t, field)) is not None
        ]
        return sum(values) if values else None

    @property
    def total_input_tokens(self) -> int | None:
        """Input tokens over trials with trusted usage; None when none had any."""
        return self._token_total("input_tokens")

    @property
    def total_output_tokens(self) -> int | None:
        """Output tokens over trials with trusted usage; None when none had any."""
        return self._token_total("output_tokens")

    @property
    def total_cache_read_tokens(self) -> int | None:
        """Prompt-cache read tokens over trials with trusted usage, or None."""
        return self._token_total("cache_read_tokens")

    @property
    def total_cache_creation_tokens(self) -> int | None:
        """Prompt-cache write tokens over trials with trusted usage, or None."""
        return self._token_total("cache_creation_tokens")

    @property
    def total_tokens(self) -> int | None:
        """All tokens over trials with trusted usage; None when none had any."""
        return self._token_total("total_tokens")

    @property
    def total_cost_usd(self) -> float | None:
        """USD over trials that reported a cost; None when none did (unknown
        is not $0)."""
        costs = [t.cost_usd for t in self.telemetry_tasks if t.cost_usd is not None]
        return round(sum(costs), 10) if costs else None

    @property
    def avg_cost_per_trial_usd(self) -> float | None:
        """Mean USD over the trials that reported a cost; None when none did."""
        priced = [t for t in self.telemetry_tasks if t.cost_usd is not None]
        total = self.total_cost_usd
        if total is None or not priced:
            return None
        return round(total / len(priced), 10)

    @property
    def telemetry_coverage(self) -> float:
        """Fraction of trials with trusted token usage."""
        trials = self.telemetry_completed_tasks
        if not trials:
            return 0.0
        return len(self.telemetry_tasks) / len(trials)

    @property
    def memory_scores(self) -> dict[str, float]:
        """Memory score per task, for trials that have one."""
        return {
            t.task_name: t.memory_score
            for t in self.tasks
            if t.memory_score is not None
        }

    @property
    def memory_score(self) -> float | None:
        """Mean memory score over the tasks that have one; None when none do."""
        scores = list(self.memory_scores.values())
        if not scores:
            return None
        return sum(scores) / len(scores)

    @property
    def memory_summary(self) -> dict[str, Any]:
        """Memory scores in summary form: count, mean and formatted mean."""
        avg = self.memory_score
        return {
            "scored": len(self.memory_scores),
            "avg_score": avg,
            "score": f"{avg:.1%}" if avg is not None else None,
        }

    @property
    def verifier_error_breakdown(self) -> dict[str, int]:
        """Categorize verifier errors."""
        breakdown: dict[str, int] = {}
        for t in self.tasks:
            if not t.has_verifier_error_evidence:
                continue
            category = classify_verifier_error(t.verifier_error)
            if category:
                breakdown[category] = breakdown.get(category, 0) + 1
        return breakdown

    @property
    def integration_failures(self) -> dict[str, Any]:
        """Count the unscored trials whose agent integration broke, by cause."""
        causes = Counter(
            t.integration_cause for t in self.tasks if t.integration_cause is not None
        )
        return {"total": sum(causes.values()), "by_cause": dict(sorted(causes.items()))}

    def summary(self) -> dict[str, Any]:
        """Export as summary dict."""
        return {
            "benchmark": self.benchmark,
            "agent": self.agent,
            "model": self.model,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "errored": self.errored,
            "verifier_errored": self.verifier_errored,
            "score": f"{self.score:.1%}",
            "score_ratio": self.score,
            "score_excl_errors": f"{self.score_excl_errors:.1%}",
            "score_excl_errors_ratio": self.score_excl_errors,
            # Every trial counted (n = total, an unscored trial as 0) and
            # BenchFlow 0.7's mean over scored trials only, with its n.
            "mean_reward": self.mean_reward,
            "mean_reward_n": self.total,
            "mean_reward_scored_only": self.mean_reward_scored_only,
            "mean_reward_scored_only_n": self.mean_reward_scored_only_n,
            "mean_reward_caveat": mean_reward_caveat(
                t._result_shape for t in self.tasks
            ),
            "avg_tool_calls": round(self.avg_tool_calls, 1),
            "avg_skill_invocations": round(self.avg_skill_invocations, 1),
            "avg_duration_sec": round(self.avg_duration, 1),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cache_read_tokens": self.total_cache_read_tokens,
            "total_cache_creation_tokens": self.total_cache_creation_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "avg_cost_per_trial_usd": self.avg_cost_per_trial_usd,
            "telemetry_coverage": self.telemetry_coverage,
            "memory_score": self.memory_score,
            "memory_score_coverage": (
                len(self.memory_scores) / self.total if self.total else 0.0
            ),
            "memory": self.memory_summary,
            "memory_scores": self.memory_scores,
            "error_breakdown": self.error_breakdown,
            "verifier_error_breakdown": self.verifier_error_breakdown,
            "integration_failures": self.integration_failures,
            # Task names, once each: a task with several trials (a batch, or
            # --matrix --trials) is listed under every outcome it had.
            "passed_tasks": sorted({t.task_name for t in self.tasks if t.passed}),
            "failed_tasks": sorted({t.task_name for t in self.tasks if t.failed}),
            "errored_tasks": sorted({t.task_name for t in self.tasks if t.errored}),
            "verifier_errored_tasks": sorted(
                {t.task_name for t in self.tasks if t.ungraded_verifier_error}
            ),
        }


def _integration_cause(result: dict[str, Any]) -> str | None:
    info = result.get("integration_failure_info")
    if isinstance(info, dict):
        cause = info.get("cause")
        return cause if isinstance(cause, str) else "unknown"
    return None


def _with_integration_failure(
    result: dict[str, Any], trial_dir: Path
) -> dict[str, Any]:
    """Apply read-time integration-failure detection to a result that
    records no ending.

    A result written before ``integration_failure_info`` existed (no
    ``error_category``), whose agent did nothing because its integration
    broke, is read as the run would record it today: reward withheld, error
    ``agent integration failure``. A result with a category is read as
    written (:func:`benchflow.integration_health.diagnose_trial_dir`).
    """
    from benchflow.integration_health import diagnose_trial_dir

    if (
        "integration_failure_info" in result
        or result.get("n_tool_calls")
        or extract_reward(result) is None
        or str(result.get("agent") or "").lower() in ("oracle", "nop", "")
    ):
        return result
    finding = diagnose_trial_dir(trial_dir, result)
    if finding is None:
        return result
    return {
        **result,
        "rewards": None,
        "error": finding.error_text(),
        "error_category": "agent_integration",
        "integration_failure_info": {
            **finding.to_dict(),
            "reward_withheld": result.get("rewards"),
            "detected": "on read",
        },
    }


def collect_metrics(
    results_dir: str | Path,
    benchmark: str = "",
    agent: str = "",
    model: str = "",
) -> BenchmarkMetrics:
    """Collect metrics from a results directory.

    Reads every result.json under it, one row per trial, selected the way
    ``bf.load_job`` selects them: the attempts of one task, agent and model
    in an Evaluation job folder (retries, and re-runs on resume) are one
    trial, the attempt the run kept; rollouts in any other
    folder (``bf.run_batch``) and in separate job folders (``--matrix
    --trials``) are separate trials. ``total``, ``passed`` and ``score``
    therefore agree with ``bf.load_job(results_dir).solve_rates()``.
    """
    from benchflow.jobs import load_job

    # Retry identity and admission belong to the job reader. In particular,
    # ACP's display name can change after a failed setup; it is not the
    # configured agent that identifies an attempt chain.
    try:
        trials = load_job(results_dir).trials
    except FileNotFoundError:
        trials = []

    tasks = []
    for trial in trials:
        r = _with_integration_failure(trial.raw, trial.path)
        task_name = trial.task_name
        reward = extract_reward(r)
        # Calculate duration
        duration = 0.0
        try:
            started, finished = (
                rollout_time(r[key]) for key in ("started_at", "finished_at")
            )
            duration = (finished - started).total_seconds()
        except (KeyError, TypeError, ValueError):
            logger.debug("Could not compute duration for task %s", task_name)

        tasks.append(
            TaskMetrics(
                task_name=task_name,
                reward=reward,
                scoring=r.get("scoring"),
                n_tool_calls=r.get("n_tool_calls", 0),
                n_skill_invocations=result_skill_invocations(r),
                n_prompts=r.get("n_prompts", 0),
                error=r.get("error"),
                error_category=r.get("error_category"),
                verifier_error=r.get("verifier_error"),
                duration_sec=duration,
                agent_name=r.get("agent_name", ""),
                input_tokens=(r.get("agent_result") or {}).get(
                    "n_input_tokens", r.get("n_input_tokens")
                ),
                output_tokens=(r.get("agent_result") or {}).get(
                    "n_output_tokens", r.get("n_output_tokens")
                ),
                cache_read_tokens=(r.get("agent_result") or {}).get(
                    "n_cache_read_tokens", r.get("n_cache_read_tokens")
                ),
                cache_creation_tokens=(r.get("agent_result") or {}).get(
                    "n_cache_creation_tokens", r.get("n_cache_creation_tokens")
                ),
                total_tokens=(r.get("agent_result") or {}).get(
                    "total_tokens", r.get("total_tokens")
                ),
                cost_usd=(r.get("agent_result") or {}).get(
                    "cost_usd", r.get("cost_usd")
                ),
                usage_source=(r.get("agent_result") or {}).get(
                    "usage_source", r.get("usage_source", "unavailable")
                ),
                usage_source_legacy=(r.get("agent_result") or {}).get(
                    "usage_source_legacy"
                ),
                memory_score=memory_score_from_result(r),
                integration_cause=_integration_cause(r),
            )
        )

    return BenchmarkMetrics(
        benchmark=benchmark,
        agent=agent,
        model=model,
        tasks=tasks,
    )
