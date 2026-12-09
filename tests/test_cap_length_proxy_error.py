"""Regression tests for issue #1258: prior output-cap calls followed by proxy 500."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from benchflow._utils.result_paths import load_task_results
from benchflow._utils.scoring import (
    API_ERROR,
    INFRA_ERROR,
    classify_error,
    classify_score_outcome,
)
from benchflow.agents.errors import AgentProtocolError
from benchflow.diagnostics import RolloutDiagnostics
from benchflow.evaluation import Evaluation, EvaluationConfig, RetryConfig
from benchflow.models import RolloutResult
from benchflow.rollout import Rollout, RolloutConfig
from benchflow.rollout._results import _build_rollout_result
from benchflow.rollout._usage import _provider_failure_from_status
from benchflow.trajectories.model_calls import write_model_calls


class _LiveProxy:
    """Proxy double whose live capture log is already flushed on disk."""

    async def settle_live_capture(self, timeout: float = 5.0) -> None:
        return None

    def trial_budget_refusal(self):
        return None


def _proxy_call(status: int, finish: str | None = None) -> dict:
    """Build one proxy log entry for trajectory/llm_trajectory.jsonl."""
    if status == 200:
        answer = {
            "model": "m",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "x"},
                    "finish_reason": finish,
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }
    else:
        answer = {"error": {"message": "upstream"}}
    return {
        "request": {
            "body": {
                "model": "m",
                "messages": [{"role": "user", "content": "task"}],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
            },
            "timestamp": "2026-12-07T10:00:00+00:00",
        },
        "response": {"status_code": status, "body": answer},
        "metadata": {"call_purpose": "agent", "request_model": "m"},
        "duration_ms": 100,
    }


def _write_proxy_log(trial: Path, calls: list[dict]) -> None:
    (trial / "trajectory").mkdir(parents=True, exist_ok=True)
    (trial / "trajectory" / "llm_trajectory.jsonl").write_text(
        "".join(json.dumps(call) + "\n" for call in calls)
    )


def _setup_rollout(
    tmp_path: Path,
    *,
    calls: list[dict],
    raise_acp: bool,
    reward_value: float = 1.0,
    provider_500_on_cleanup: bool = False,
) -> tuple[Rollout, Path]:
    task = tmp_path / "task"
    task.mkdir(parents=True, exist_ok=True)
    (task / "task.toml").write_text(
        'version = "1.0"\n[verifier]\ntimeout_sec = 60\n[agent]\ntimeout_sec = 600\n'
    )
    (task / "instruction.md").write_text("Do it.\n")
    rollout = Rollout(
        RolloutConfig(task_path=task, agent="claude-agent-acp", model="m")
    )
    trial = tmp_path / "trial"
    (trial / "trajectory").mkdir(parents=True)
    rollout._rollout_dir = trial
    rollout._rollout_name = "task__1"
    rollout._started_at = datetime.now()
    rollout.setup = AsyncMock()
    rollout.start = AsyncMock()
    rollout.install_agent = AsyncMock()

    async def agent(_steps):
        _write_proxy_log(trial, calls)
        rollout._usage_runtime = SimpleNamespace(kind="litellm", server=_LiveProxy())
        rollout._executed_prompts = ["Do it."]
        rollout._n_tool_calls = 1
        rollout._usage_metrics = {"total_tokens": 300, "n_output_tokens": 100}
        if raise_acp:
            raise AgentProtocolError("ACP error -32603: Internal error")

    async def verify():
        rollout._rewards = {"reward": reward_value}
        rollout._phase = "verified"
        return rollout._rewards

    async def cleanup():
        write_model_calls(trial)
        if provider_500_on_cleanup:
            rollout._provider_failure_cached = _provider_failure_from_status(500)
        rollout._phase = "cleaned"

    rollout._run_steps = agent
    rollout.verify = AsyncMock(side_effect=verify)
    rollout.cleanup = AsyncMock(side_effect=cleanup)
    return rollout, trial


async def test_prior_cap_length_calls_then_proxy_500_is_graded_and_final(tmp_path):
    """Guards issue #1258: prior cap-length calls (finish_reason == 'length')
    followed by a proxy 500 must grade the workspace, keep the reward, report
    truncation without terminal_provider_error, and stay final (not retried)."""
    calls = [
        _proxy_call(200, "tool_calls"),
        _proxy_call(200, "length"),
        _proxy_call(500),
    ]
    rollout, trial = _setup_rollout(
        tmp_path, calls=calls, raise_acp=True, reward_value=1.0
    )

    result = await asyncio.wait_for(rollout.run(), timeout=30)

    rollout.verify.assert_awaited_once()
    assert result.rewards == {"reward": 1.0}
    saved = json.loads((trial / "result.json").read_text())
    assert classify_score_outcome(saved) == "passed"
    outcome = saved["agent_outcome"]
    assert outcome["truncated"] is True
    assert outcome["truncated_by"] == "last_call"
    assert outcome["terminal_provider_error"] is False
    assert outcome["status"] != "provider_error"
    retry = RetryConfig()
    assert retry.should_retry(result.error, category=result.error_category) is False
    assert retry.reruns_on_resume(result.error, category=result.error_category) is False

    # Even if a cap-length + proxy-500 trial ended unscored, resume must keep it.
    unscored_dir = tmp_path / "resume-job" / "t__0001"
    unscored_dir.mkdir(parents=True)
    (unscored_dir / "result.json").write_text(
        json.dumps(
            {
                "task_name": "t",
                "rewards": None,
                "error": result.error,
                "error_category": result.error_category,
            }
        )
    )
    assert set(load_task_results(tmp_path / "resume-job")) == {"t"}


def test_post_rollout_api_error_keeps_reward_after_cap_length_and_proxy_500(tmp_path):
    """Guards issue #1258: when an agent ends without raising AgentProtocolError
    after prior cap-length calls and a trailing proxy 500, post-rollout API-error
    classification must not withhold the reward."""
    trial = tmp_path / "task__1"
    _write_proxy_log(
        trial,
        [_proxy_call(200, "tool_calls"), _proxy_call(200, "length"), _proxy_call(500)],
    )
    write_model_calls(trial)

    rollout = Rollout(
        RolloutConfig(task_path=Path("task"), agent="claude-agent-acp", model="m")
    )
    rollout._rollout_dir = trial
    rollout._executed_prompts = ["task"]
    rollout._agent_env = {"BENCHFLOW_PROVIDER_NAME": "litellm"}
    rollout._usage_metrics = {"total_tokens": 4000, "n_output_tokens": 200}
    rollout._n_tool_calls = 4
    rollout._rewards = {"reward": 1.0}
    rollout._diagnostics = RolloutDiagnostics()

    rollout._maybe_classify_api_error()

    assert rollout._error is None
    assert rollout._rewards == {"reward": 1.0}

    _build_rollout_result(
        trial,
        task_name="task",
        rollout_name=trial.name,
        agent="claude-agent-acp",
        agent_name="claude-agent-acp",
        model="m",
        n_tool_calls=4,
        prompts=["task"],
        error=rollout._error,
        verifier_error=None,
        trajectory=[],
        partial_trajectory=False,
        rewards=rollout._rewards,
        started_at=datetime.now(),
        timing={},
    )
    saved = json.loads((trial / "result.json").read_text())
    assert saved["rewards"] == {"reward": 1.0}
    outcome = saved["agent_outcome"]
    assert outcome["truncated"] is True
    assert outcome["truncated_by"] == "last_call"
    assert outcome["terminal_provider_error"] is False
    assert outcome["status"] != "provider_error"


async def test_genuine_proxy_500_without_cap_length_still_raises_and_retries(tmp_path):
    """Guards issue #1258: a genuine proxy 500 with NO prior cap-length calls
    must remain ungraded, report terminal_provider_error, and stay retryable."""
    rollout, trial = _setup_rollout(
        tmp_path,
        calls=[_proxy_call(500)],
        raise_acp=True,
        provider_500_on_cleanup=True,
    )

    result = await asyncio.wait_for(rollout.run(), timeout=30)

    rollout.verify.assert_not_awaited()
    assert result.rewards is None
    assert classify_error(result.error) == INFRA_ERROR
    assert (
        RetryConfig().should_retry(result.error, category=result.error_category) is True
    )
    saved = json.loads((trial / "result.json").read_text())
    outcome = saved["agent_outcome"]
    assert outcome["terminal_provider_error"] is True
    assert outcome["status"] == "provider_error"
    assert outcome["truncated"] is None

    resume_job = tmp_path / "resume-job"
    attempt_dir = resume_job / "t__0001"
    attempt_dir.mkdir(parents=True)
    (attempt_dir / "result.json").write_text(
        json.dumps(
            {
                "task_name": "t",
                "rewards": None,
                "error": result.error,
                "error_category": result.error_category,
            }
        )
    )
    assert load_task_results(resume_job) == {}


async def test_normal_calls_then_transient_500_remains_ungraded_and_retryable(tmp_path):
    """Guards issue #1258: normal non-length calls followed by a transient 500
    must stay ungraded and retryable in both ACP-raise and post-rollout paths."""
    calls = [_proxy_call(200, "tool_calls"), _proxy_call(200, "stop"), _proxy_call(500)]

    # Path A: agent raises AgentProtocolError after transient 500.
    rollout_acp, trial_acp = _setup_rollout(
        tmp_path / "acp",
        calls=calls,
        raise_acp=True,
        provider_500_on_cleanup=True,
    )
    result_acp = await asyncio.wait_for(rollout_acp.run(), timeout=30)
    rollout_acp.verify.assert_not_awaited()
    assert result_acp.rewards is None
    assert (
        RetryConfig().should_retry(result_acp.error, category=result_acp.error_category)
        is True
    )
    saved_acp = json.loads((trial_acp / "result.json").read_text())
    assert saved_acp["agent_outcome"]["terminal_provider_error"] is True
    assert saved_acp["agent_outcome"]["truncated"] is None

    # Path B: agent returns without raising; post-rollout classification runs.
    trial_post = tmp_path / "post" / "task__1"
    _write_proxy_log(trial_post, calls)
    write_model_calls(trial_post)

    rollout_post = Rollout(
        RolloutConfig(task_path=Path("task"), agent="claude-agent-acp", model="m")
    )
    rollout_post._rollout_dir = trial_post
    rollout_post._executed_prompts = ["task"]
    rollout_post._agent_env = {"BENCHFLOW_PROVIDER_NAME": "litellm"}
    rollout_post._usage_metrics = {"total_tokens": 4000, "n_output_tokens": 200}
    rollout_post._n_tool_calls = 4
    rollout_post._rewards = {"reward": 0.0}
    rollout_post._diagnostics = RolloutDiagnostics()

    rollout_post._maybe_classify_api_error()

    assert rollout_post._rewards is None
    assert classify_error(rollout_post._error) == API_ERROR
    assert RetryConfig().should_retry(rollout_post._error) is True
    _build_rollout_result(
        trial_post,
        task_name="task",
        rollout_name=trial_post.name,
        agent="claude-agent-acp",
        agent_name="claude-agent-acp",
        model="m",
        n_tool_calls=4,
        prompts=["task"],
        error=rollout_post._error,
        verifier_error=None,
        trajectory=[],
        partial_trajectory=False,
        rewards=rollout_post._rewards,
        started_at=datetime.now(),
        timing={},
    )
    saved_post = json.loads((trial_post / "result.json").read_text())
    assert saved_post["agent_outcome"]["terminal_provider_error"] is True
    assert saved_post["agent_outcome"]["truncated"] is None


def test_evaluation_does_not_retry_cap_length_proxy_500_but_retries_genuine_500(
    tmp_path,
):
    """Guards issue #1258: Evaluation._run_task runs a cap-length + proxy-500
    outcome once, whereas a genuine proxy-500 error is retried."""
    tasks = tmp_path / "tasks"
    task = tasks / "t"
    (task / "tests").mkdir(parents=True)
    (task / "environment").mkdir()
    (task / "task.toml").write_text('version = "1.0"\n[agent]\ntimeout_sec = 60\n')
    (task / "instruction.md").write_text("Do it.\n")
    (task / "tests" / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n"
    )
    (task / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n")

    cap_result = RolloutResult(
        "t",
        rollout_name="t__cap",
        rewards={"reward": 0.0},
        error="ACP error -32603: Internal error | response exceeded the output token limit",
        error_category="acp_error",
    )
    job_cap = Evaluation(
        tasks_dir=tasks,
        jobs_dir=tmp_path / "jobs_cap",
        config=EvaluationConfig(
            agent="claude-agent-acp",
            model="m",
            retry=RetryConfig(max_wait_sec=0, min_wait_sec=0),
        ),
    )
    runner_cap = AsyncMock(
        side_effect=[cap_result, RolloutResult("t", rewards={"reward": 1.0})]
    )
    job_cap._run_single_task = runner_cap
    assert asyncio.run(job_cap._run_task(task)) is cap_result
    assert runner_cap.await_count == 1

    genuine_500 = RolloutResult(
        "t",
        rollout_name="t__500",
        error="ACP error -32603: Internal error | provider unavailable (HTTP 500)",
        error_category=INFRA_ERROR,
    )
    recovered = RolloutResult("t", rollout_name="t__ok", rewards={"reward": 1.0})
    job_500 = Evaluation(
        tasks_dir=tasks,
        jobs_dir=tmp_path / "jobs_500",
        config=EvaluationConfig(
            agent="claude-agent-acp",
            model="m",
            retry=RetryConfig(max_wait_sec=0, min_wait_sec=0),
        ),
    )
    runner_500 = AsyncMock(side_effect=[genuine_500, recovered])
    job_500._run_single_task = runner_500
    assert asyncio.run(job_500._run_task(task)) is recovered
    assert runner_500.await_count == 2
