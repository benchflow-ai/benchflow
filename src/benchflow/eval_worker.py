"""Subprocess worker for sharded evaluation runs.

The public ``bench eval run`` command uses this module when the operator asks
for worker-level isolation. A worker runs one normal :class:`Evaluation` over a
small include set and exits zero when BenchFlow completed the shard, even if the
benchmark tasks themselves failed. Non-zero exits are reserved for control-plane
failures so the parent can retry or report the shard cleanly.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import sys
from pathlib import Path
from typing import Any

from benchflow.agents.errors import UsageLimitError
from benchflow.agents.operator_credentials import (
    CLOUD_FILE_SETTING,
    TASK_PROCESSES_SETTING,
    literal_grant,
    scoped_names,
)
from benchflow.evaluation import Evaluation, EvaluationConfig, RetryConfig
from benchflow.integrity.constants import normalize_integrity_mode
from benchflow.loop_strategies import LoopStrategySpec
from benchflow.review.options import ReviewerConfig
from benchflow.sandbox.cloud_metadata import strict_grant
from benchflow.skill_policy import SKILL_MODE_NO_SKILL
from benchflow.trial_budget import TrialBudget
from benchflow.usage_tracking import UsageTrackingConfig

logging.basicConfig(level=logging.INFO, format="%(message)s")


def _retry_config(raw: dict[str, Any]) -> RetryConfig:
    # Centralized parsing: omitted fields fall back to RetryConfig's own
    # defaults (which exclude provider_auth), not hard-coded literals, so a
    # partial worker payload can't silently revert to retrying auth failures
    # (#564 finding 2).
    return RetryConfig.from_mapping(raw.get("retry"))


def _environment_manifest(raw: dict[str, Any]):
    from benchflow.environment.manifest import EnvironmentManifest, load_manifest

    manifest = raw.get("environment_manifest")
    if manifest is not None:
        # The parent serialized the already-resolved manifest object (S axis),
        # so rebuild it directly. This preserves an inline --state tool subset
        # and needs no $BENCHFLOW_ENV_REGISTRY (or registry re-resolution) in
        # the worker subprocess.
        return EnvironmentManifest.model_validate(manifest)
    # Back-compat: a pre-fix shard payload (e.g. one mid-flight across an
    # upgrade, retried) carried only a path.
    manifest_path = raw.get("environment_manifest_path")
    if manifest_path:
        return load_manifest(Path(manifest_path))
    return None


def _evaluation_config(raw: dict[str, Any]) -> EvaluationConfig:
    return EvaluationConfig(
        agent=raw.get("agent") or "claude-agent-acp",
        model=raw.get("model"),
        reviewer=ReviewerConfig.coerce(raw.get("reviewer")),
        reasoning_effort=raw.get("reasoning_effort"),
        reasoning_effort_source=raw.get("reasoning_effort_source"),
        harness=raw.get("harness") or "acp",
        environment=raw.get("environment") or "docker",
        concurrency=int(raw.get("concurrency") or 1),
        # The shard's share of the job's pool; none when the parent sent none.
        warm_pool=int(raw.get("warm_pool") or 0),
        prompts=raw.get("prompts"),
        agent_env=dict(raw.get("agent_env") or {}),
        retry=_retry_config(raw),
        skills_dir=raw.get("skills_dir"),
        codex_apps_policy=raw.get("codex_apps_policy"),
        sandbox_user=raw.get("sandbox_user", "agent"),
        sandbox_locked_paths=raw.get("sandbox_locked_paths"),
        sandbox_setup_timeout=int(raw.get("sandbox_setup_timeout") or 120),
        sandbox_setup_timeout_given=raw.get("sandbox_setup_timeout_given"),
        verifier_setup_timeout=raw.get("verifier_setup_timeout"),
        skip_agent_install=bool(raw.get("skip_agent_install", False)),
        agent_idle_timeout=raw.get("agent_idle_timeout"),
        agent_idle_timeout_given=raw.get("agent_idle_timeout_given"),
        timeout_multiplier=raw.get("timeout_multiplier"),
        trial_budget=TrialBudget.coerce(raw.get("trial_budget")),
        extra_instruction=raw.get("extra_instruction"),
        checkpoints=raw.get("checkpoints"),
        checkpoint_keep=int(raw.get("checkpoint_keep") or 3),
        freeze_workspace=bool(raw.get("freeze_workspace", False)),
        keep_sandbox=str(raw.get("keep_sandbox") or "never"),
        fresh_install=bool(raw.get("fresh_install", False)),
        allow_cloud_metadata=strict_grant(raw.get("allow_cloud_metadata")),
        allow_cloud_credential_file=literal_grant(
            raw.get(CLOUD_FILE_SETTING), where=CLOUD_FILE_SETTING
        ),
        allow_task_processes_with_credentials=literal_grant(
            raw.get(TASK_PROCESSES_SETTING), where=TASK_PROCESSES_SETTING
        ),
        scoped_credentials=scoped_names(raw.get("scoped_credentials")),
        integrity=normalize_integrity_mode(raw.get("integrity")),
        accept_deviations=raw.get("accept_deviations"),
        planned_trials=int(raw.get("planned_trials") or 1),
        trial_number=raw.get("trial_number"),
        model_given=raw.get("model_given"),
        verifier_sandbox=raw.get("verifier_sandbox", "task"),
        retry_from_checkpoint=raw.get("retry_from_checkpoint"),
        retry_prompt=raw.get("retry_prompt"),
        retry_resume_session=bool(raw.get("retry_resume_session", False)),
        context_root=raw.get("context_root"),
        base_image_override=raw.get("base_image_override"),
        separate_verifier=bool(raw.get("separate_verifier", False)),
        separate_verifier_include=tuple(raw.get("separate_verifier_include") or ()),
        exclude_tasks=set(raw.get("exclude_tasks") or []),
        include_tasks=set(raw.get("include_tasks") or []),
        skill_mode=raw.get("skill_mode") or SKILL_MODE_NO_SKILL,
        skill_creator_dir=raw.get("skill_creator_dir"),
        self_gen_no_internet=bool(raw.get("self_gen_no_internet", False)),
        job_mode=raw.get("job_mode") or "parallel-independent",
        source_provenance=raw.get("source_provenance"),
        dataset_name=raw.get("dataset_name"),
        dataset_version=raw.get("dataset_version"),
        dataset_task_digests=dict(raw.get("dataset_task_digests") or {}),
        usage_tracking=UsageTrackingConfig.from_mapping(raw),
        environment_manifest=_environment_manifest(raw),
        config_override=raw.get("config_override"),
        loop_strategy=(
            LoopStrategySpec.from_mapping(raw["loop_strategy"])
            if raw.get("loop_strategy")
            else None
        ),
    )


def _worker_summary(result) -> dict[str, Any]:
    """Read the worker's recorded usage and verifier refusal evidence."""
    job_dir = getattr(result, "job_dir", None)
    if job_dir is None:
        return {}
    try:
        summary = json.loads((Path(job_dir) / "summary.json").read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(summary, dict):
        return {}
    return summary


def _result_payload(result) -> dict[str, Any]:
    from benchflow._utils.evaluation_results import USAGE_SUMMARY_KEYS

    summary = _worker_summary(result)
    return {
        "job_name": result.job_name,
        "total": result.total,
        "passed": result.passed,
        "failed": result.failed,
        "errored": result.errored,
        "verifier_errored": result.verifier_errored,
        "task_unusable_rewards": getattr(result, "task_unusable_rewards", 0),
        "guard_refused": getattr(result, "guard_refused", 0),
        "unusable_rewards": getattr(result, "unusable_rewards", 0),
        # Planned trials the worker never finished (a run check, a budget or
        # a usage limit kept them from running): the parent counts them.
        "not_run": getattr(result, "not_run", 0),
        "elapsed_sec": result.elapsed_sec,
        "score": result.score,
        "score_excl_errors": result.score_excl_errors,
        # The worker's run checks (benchflow.run_checks): the parent fails
        # the run when one failed.
        "run_checks": getattr(result, "run_checks", None),
        "usage": {key: summary[key] for key in USAGE_SUMMARY_KEYS if key in summary},
        "verifier_refusals": summary.get("verifier_refusals", []),
        "mean_reward": getattr(result, "mean_reward", None),
        "mean_reward_n": getattr(result, "mean_reward_n", 0),
        "mean_reward_scored_only": getattr(result, "mean_reward_scored_only", None),
        "mean_reward_scored_only_n": getattr(result, "mean_reward_scored_only_n", 0),
    }


async def run_worker(payload_path: Path) -> dict[str, Any]:
    payload = json.loads(payload_path.read_text())
    config = _evaluation_config(payload["config"])
    if config.environment in ("docker", "remote-docker"):
        from benchflow.sandbox._docker_subnets import (
            backend_daemon_key,
            daemon_identity,
            pin_subnets,
        )

        key = backend_daemon_key(config.environment)
        expected = payload.get("docker_subnet_daemon")
        if expected is not None and expected != daemon_identity(key):
            raise ValueError("Docker daemon changed since shard subnet admission")
        pin_subnets(
            (
                ipaddress.IPv4Network(net)
                for net in payload.get("docker_pinned_subnets", [])
            ),
            key=key,
        )
    evaluation = Evaluation(
        tasks_dir=payload["tasks_dir"],
        jobs_dir=payload["jobs_dir"],
        config=config,
        # The parent `bench eval run` already made the pre-run checks.
        preflight=False,
    )
    # What the tasks-root rule skipped of the job's listing, which this
    # shard's own listing cannot see: its card and summary.json record it.
    evaluation._job_tasks_root_skips = payload.get("tasks_root_skips")
    try:
        result = await evaluation.run()
        usage_limit = None
    except UsageLimitError as exc:
        # The shard stopped on its login's usage limit: BenchFlow finished it
        # as far as it can, so this is a result, not a worker failure the
        # parent would retry (every retry would hit the same limit).
        if exc.result is None:
            raise
        result, usage_limit = exc.result, exc.to_dict()
    result_payload = _result_payload(result)
    if usage_limit is not None:
        result_payload["usage_limit"] = usage_limit
    output_path = Path(payload["result_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result_payload, indent=2))
    return result_payload


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("Usage: python -m benchflow.eval_worker <payload.json>", file=sys.stderr)
        return 2
    import os
    from contextlib import nullcontext

    from benchflow._secrets_file import SECRETS_FILE_ENV, secrets_file
    from benchflow._utils.staged_secrets import mask_run
    from benchflow.cli._termination import run_until_terminated

    try:
        # SIGTERM (the parent stopping) and SIGHUP (the terminal closed, which
        # signals the workers too) remove the worker's sandboxes before it
        # exits 143 or 129; Ctrl-C does through asyncio.
        private = os.environ.get(SECRETS_FILE_ENV)
        with secrets_file(Path(private)) if private else nullcontext():
            result = run_until_terminated(run_worker(Path(args[0])), announce=False)
    except Exception as exc:
        print(mask_run(f"Worker failed: {exc}"), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by subprocess runs
    raise SystemExit(main())
