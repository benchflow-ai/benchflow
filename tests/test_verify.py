"""Tests for verifier failure isolation — verifier_error field, retry, resume, metrics."""

import asyncio
import contextlib
import json
import logging
import os
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from benchflow._utils.scoring import (
    NO_USABLE_REWARD,
    VERIFIER_FAILED,
    VERIFIER_INFRA,
    VERIFIER_TIMEOUT,
    classify_verifier_error,
)
from benchflow.metrics import BenchmarkMetrics, TaskMetrics
from benchflow.models import RunResult
from benchflow.trajectories.types import (
    LLMExchange,
    LLMRequest,
    LLMResponse,
    Trajectory,
)

# classify_verifier_error


@pytest.mark.parametrize(
    "input_str,expected",
    [
        (None, None),
        ("", None),
        ("verifier crashed: ImportError", VERIFIER_FAILED),
        (
            "verifier crashed: Failed to download verifier directory from sandbox",
            VERIFIER_INFRA,
        ),
        (
            "verifier crashed: Failed to get session command: ",
            VERIFIER_INFRA,
        ),
        ("verifier timed out after 900s", VERIFIER_TIMEOUT),
        ("verifier did something weird", "verifier_other"),
        # dep_install classification + stdout surfacing live in
        # tests/test_verifier_output.py (PR #540 / #572).
    ],
)
def test_classify_verifier_error(input_str, expected):
    assert classify_verifier_error(input_str) == expected


def test_classify_verifier_error_substring_order():
    """Precedence contract: 'verifier crashed' wins over 'verifier timed out'
    when both substrings appear. Pins the order of the if-branches so a future
    reorder that checks 'timed out' first surfaces as a regression.
    """
    msg = "verifier crashed: verifier timed out inside"
    assert classify_verifier_error(msg) == VERIFIER_FAILED


def test_pr_1063_daytona_verifier_exec_errors_are_infra():
    """Guards PR #1063: historical Daytona exec failures must be retryable."""
    assert (
        classify_verifier_error(
            "verifier crashed: Failed to execute session command: (no detail)"
        )
        == VERIFIER_INFRA
    )
    assert (
        classify_verifier_error("verifier crashed: Command timed out after 180 seconds")
        == VERIFIER_INFRA
    )


# RunResult with verifier_error


class TestRunResultVerifierError:
    def test_success_requires_no_errors(self):
        assert RunResult(task_name="t", rewards={"reward": 1.0}).success is True
        assert RunResult(task_name="t", error="x").success is False
        assert RunResult(task_name="t", verifier_error="x").success is False

    def test_repr_shows_verifier_error(self):
        r = RunResult(task_name="t", verifier_error="verifier timed out after 900s")
        assert "ERROR: verifier timed out after 900s" in repr(r)


# Result JSON round-trip via _build_result


class TestResultJson:
    def test_verifier_error_in_json(self, build_result_json):
        data = build_result_json(
            verifier_error="verifier crashed: KeyError", rewards=None
        )
        assert data["verifier_error"] == "verifier crashed: KeyError"
        assert data["error"] is None
        assert data["rewards"] is None

    def test_clean_run_json(self, build_result_json):
        data = build_result_json()
        assert data["verifier_error"] is None
        assert data["rewards"] == {"reward": 1.0}

    def test_no_invented_top_level_scalar_keys(self, build_result_json):
        """Contract: reward/total_tokens/status are nested, never top-level.

        The canonical surface is ``rewards.reward`` and
        ``agent_result.total_tokens``; outcome is derived, not stored. A naive
        consumer doing ``result["reward"]`` must hit a *missing* key (KeyError),
        not a silent ``None`` from a vestigial top-level field. This pins the
        absence so a future writer that bolts on a top-level ``reward=None``
        (which would read as ``null`` to trainers/leaderboards) regresses here.
        """
        data = build_result_json(rewards={"reward": 0.05})
        for absent in ("reward", "total_tokens", "status"):
            assert absent not in data, f"top-level {absent!r} must not exist"
        assert data["rewards"]["reward"] == 0.05
        assert "total_tokens" in data["agent_result"]

    def test_token_total_round_trips_into_agent_result(self, tmp_path):
        """A captured in-process token total must serialize, not drop to None.

        The proof wave saw a run whose in-process result held 23993 tokens but
        whose result.json wrote ``total_tokens: null``. This pins the canonical
        nested location so the captured value survives serialization with the
        exact integer (not a truthy placeholder).
        """
        from benchflow.rollout import _build_rollout_result

        rollout_dir = tmp_path / "trial"
        rollout_dir.mkdir()
        _build_rollout_result(
            rollout_dir,
            task_name="t1",
            rollout_name="trial-1",
            agent="test",
            agent_name="openhands",
            model="m",
            n_tool_calls=12,
            prompts=["x"],
            error=None,
            verifier_error=None,
            trajectory=[],
            partial_trajectory=False,
            rewards={"reward": 0.05},
            started_at=datetime.now(),
            timing={},
            n_input_tokens=18000,
            n_output_tokens=5993,
            total_tokens=23993,
            usage_source="provider_response",
        )
        data = json.loads((rollout_dir / "result.json").read_text())
        assert data["agent_result"]["total_tokens"] == 23993
        assert data["final_metrics"]["total_prompt_tokens"] == 18000
        assert data["final_metrics"]["total_completion_tokens"] == 5993
        assert "total_tokens" not in data


class TestSdkVerify:
    @pytest.fixture
    def verify_harness(self, tmp_path):
        from benchflow.sdk import SDK

        sdk = SDK()
        task = MagicMock()
        task.config.verifier.timeout_sec = 5
        task.config.verifier.env = None
        tp = MagicMock()
        tp.verifier_dir = tmp_path / "verifier"
        env = MagicMock()
        env.exec = AsyncMock(return_value=MagicMock(stdout="", stderr="", exit_code=0))
        return sdk, env, task, tp

    @pytest.mark.asyncio
    async def test_verifier_timeout(self, verify_harness, caplog):
        sdk, env, task, tp = verify_harness
        task.config.verifier.timeout_sec = 0.1
        mock_v = MagicMock()
        mock_v.verify = lambda: asyncio.sleep(10)
        timing = {}
        with (
            patch("benchflow.task.Verifier", return_value=mock_v),
            patch(
                "benchflow.sandbox.lockdown.harden_before_verify",
                new_callable=AsyncMock,
            ),
        ):
            rewards, verifier_error, vti = await sdk._verify(env, task, tp, timing)
        assert rewards == {"reward": 0.0}
        assert verifier_error is None
        assert "timed out" in caplog.text
        assert "Verifier scored 0" in caplog.text
        assert "verifier" in timing
        assert vti is not None
        # ``vti`` is now a typed :class:`VerifierTimeoutDiagnostic` (issue
        # #503); attribute access replaces the legacy dict indexing.
        assert vti.timeout_budget_sec == 0.1

    @pytest.mark.asyncio
    async def test_verifier_timeout_reads_task_name_not_config_name(
        self, tmp_path, caplog
    ):
        """Guards #495: timeout handler must read task.name, not task.config.name.

        ``TaskConfig`` has no ``name`` field — the task name lives on ``Task``.
        A real verifier timeout would otherwise crash with AttributeError
        inside the ``except TimeoutError`` handler.
        """
        from benchflow.contracts import default_rollout_planes
        from benchflow.rollout import _verify_rollout
        from benchflow.task.config import TaskConfig

        # Build a real-shaped task: name lives on Task; TaskConfig has no name.
        config = TaskConfig.model_validate(
            {
                "version": "1.0",
                "metadata": {"author_name": "benchflow"},
                "agent": {"timeout_sec": 30},
                "verifier": {"timeout_sec": 0.1},
                "sandbox": {"cpus": 1, "memory_mb": 1024},
            }
        )
        assert not hasattr(config, "name")  # the bug condition

        task = MagicMock()
        task.name = "real-task-name"
        task.config = config

        env = MagicMock()
        rollout_paths = MagicMock()
        rollout_paths.verifier_dir = tmp_path / "verifier"

        mock_v = MagicMock()
        mock_v.verify = lambda: asyncio.sleep(10)

        timing: dict = {}
        with (
            patch("benchflow.task.Verifier", return_value=mock_v),
            patch(
                "benchflow.sandbox.lockdown.harden_before_verify",
                new_callable=AsyncMock,
            ),
        ):
            rewards, verifier_error, vti = await _verify_rollout(
                env, task, rollout_paths, timing, default_rollout_planes()
            )

        assert rewards == {"reward": 0.0}
        assert verifier_error is None
        assert "Verifier scored 0" in caplog.text
        assert "timed out" in caplog.text
        assert vti is not None
        # ``vti`` is now a typed :class:`VerifierTimeoutDiagnostic` (issue
        # #503); attribute access replaces the legacy dict indexing.
        assert vti.task_name == "real-task-name"
        assert vti.timeout_budget_sec == 0.1

    @pytest.mark.asyncio
    async def test_verifier_crash(self, verify_harness):
        sdk, env, task, tp = verify_harness
        mock_v = MagicMock()
        mock_v.verify = AsyncMock(side_effect=RuntimeError("kaboom"))
        timing = {}
        with (
            patch("benchflow.task.Verifier", return_value=mock_v),
            patch(
                "benchflow.sandbox.lockdown.harden_before_verify",
                new_callable=AsyncMock,
            ),
        ):
            rewards, verifier_error, vti = await sdk._verify(env, task, tp, timing)
        assert rewards is None
        assert "crashed" in verifier_error and "kaboom" in verifier_error
        assert vti is None

    @pytest.mark.asyncio
    async def test_verifier_returning_no_rewards_is_verifier_error(
        self, verify_harness, caplog
    ):
        from benchflow.task.verifier import VerifierResult

        sdk, env, task, tp = verify_harness
        mock_v = MagicMock()
        mock_v.verify = AsyncMock(return_value=VerifierResult(rewards=None))
        timing = {}
        with (
            patch("benchflow.task.Verifier", return_value=mock_v),
            patch(
                "benchflow.sandbox.lockdown.harden_before_verify",
                new_callable=AsyncMock,
            ),
        ):
            rewards, verifier_error, vti = await sdk._verify(env, task, tp, timing)
        assert rewards is None
        assert verifier_error is not None
        assert verifier_error.startswith(NO_USABLE_REWARD)
        assert "verifier returned no rewards" in verifier_error
        assert "verifier" in timing
        assert vti is None

    @pytest.mark.parametrize(
        "rewards",
        [
            {},
            {"score": 1.0},
            {"reward": float("nan")},
            {"reward": float("inf")},
            {"reward": True},
            {"reward": 1.2},
        ],
    )
    @pytest.mark.asyncio
    @pytest.mark.usefixtures("strict_reward_rule")
    async def test_verifier_returning_noncanonical_rewards_is_verifier_error(
        self, verify_harness, rewards, caplog
    ):
        sdk, env, task, tp = verify_harness
        mock_result = MagicMock()
        mock_result.rewards = rewards
        mock_v = MagicMock()
        mock_v.verify = AsyncMock(return_value=mock_result)
        timing = {}
        with (
            patch("benchflow.task.Verifier", return_value=mock_v),
            patch(
                "benchflow.sandbox.lockdown.harden_before_verify",
                new_callable=AsyncMock,
            ),
        ):
            parsed_rewards, verifier_error, vti = await sdk._verify(
                env, task, tp, timing
            )
        if rewards == {"reward": 1.2}:
            # A finite reward outside [0, 1] is named as such, raw value
            # kept, never clamped (#1178).
            assert parsed_rewards == {"reward": 0.0}
            assert verifier_error is None
            assert "Verifier scored 0" in caplog.text
            assert (vti.key, vti.value) == ("reward", 1.2)
        else:
            # No numeric reward: the verifier's error, never a silent 0.
            assert parsed_rewards is None
            assert verifier_error is not None
            assert verifier_error.startswith(NO_USABLE_REWARD)
            assert "without numeric 'reward'" in verifier_error
            assert vti is None
        assert "verifier" in timing

    @patch("benchflow.rewards.llm.call_judge", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_llm_judge_download_failure_is_verifier_error(
        self, mock_judge, tmp_path, caplog
    ):
        """Guards the reward-output regression on v0.5-integration@ffef85d."""
        from benchflow.sdk import SDK
        from benchflow.task import RolloutPaths
        from benchflow.task.config import TaskConfig

        task_dir = tmp_path / "task"
        (task_dir / "tests").mkdir(parents=True)
        (task_dir / "tests" / "rubric.json").write_text(
            json.dumps({"criteria": [{"id": "c1", "match_criteria": "ok"}]})
        )
        task = MagicMock()
        task.paths.task_dir = task_dir
        task.instruction = "Grade the deliverables."
        task.config = TaskConfig.model_validate_toml(
            """\
version = "1.0"

[verifier]
type = "llm-judge"
timeout_sec = 5

[verifier.judge]
rubric_path = "tests/rubric.json"
input_dir = "/app/output"
"""
        )
        rollout_paths = RolloutPaths(tmp_path / "rollout")
        rollout_paths.mkdir()
        env = MagicMock()
        env.supports_system_shell = True
        env.exec = AsyncMock(
            return_value=MagicMock(return_code=0, stdout="BF copy 10240 0\n")
        )
        env.download_file = AsyncMock(side_effect=RuntimeError("network down"))
        timing = {}

        with patch(
            "benchflow.sandbox.lockdown.harden_before_verify",
            new_callable=AsyncMock,
        ):
            rewards, verifier_error, vti = await SDK()._verify(
                env, task, rollout_paths, timing
            )

        assert rewards is None
        assert verifier_error is not None
        assert "network down" in verifier_error
        assert "Verifier scored 0" not in caplog.text
        assert "llm-judge input" in caplog.text
        assert "/app/output" in caplog.text
        assert "verifier" in timing
        assert vti is None
        from benchflow.taskmd.verify import COPY_TAR

        env.download_file.assert_awaited_once()
        assert env.download_file.await_args.args[0] == COPY_TAR
        mock_judge.assert_not_awaited()

    @patch("benchflow.rewards.llm.call_judge", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_llm_judge_provider_failure_is_verifier_error(
        self, mock_judge, tmp_path
    ):
        """Guards the reward-output regression on v0.5-integration@ffef85d."""
        from benchflow.sdk import SDK
        from benchflow.task import RolloutPaths
        from benchflow.task.config import TaskConfig

        mock_judge.side_effect = RuntimeError("provider down")
        task_dir = tmp_path / "task"
        (task_dir / "tests").mkdir(parents=True)
        (task_dir / "tests" / "rubric.json").write_text(
            json.dumps({"criteria": [{"id": "c1", "match_criteria": "ok"}]})
        )
        task = MagicMock()
        task.paths.task_dir = task_dir
        task.instruction = "Grade the deliverables."
        task.config = TaskConfig.model_validate_toml(
            """\
version = "1.0"

[verifier]
type = "llm-judge"
timeout_sec = 5

[verifier.judge]
rubric_path = "tests/rubric.json"
input_dir = "/app/output"
"""
        )
        rollout_paths = RolloutPaths(tmp_path / "rollout")
        rollout_paths.mkdir()
        env = MagicMock()

        # Native judges fetch only a bounded staging archive. Model that
        # transport so this regression still reaches the failing provider.
        env.supports_system_shell = True
        import io
        import tarfile

        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as tar:
            member = tarfile.TarInfo("app/output/answer.txt")
            content = b"candidate answer"
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))

        async def bounded_exec(command, **kwargs):
            stdout = (
                f"BF copy {len(archive.getvalue())} 0"
                if "BF copy" in command
                else "dir"
            )
            return MagicMock(return_code=0, stdout=stdout)

        async def download_archive(source, target):
            from benchflow.taskmd.verify import COPY_TAR

            assert source == COPY_TAR
            target.write_bytes(archive.getvalue())

        env.exec = AsyncMock(side_effect=bounded_exec)
        env.download_file = AsyncMock(side_effect=download_archive)
        timing = {}

        with patch(
            "benchflow.sandbox.lockdown.harden_before_verify",
            new_callable=AsyncMock,
        ):
            rewards, verifier_error, vti = await SDK()._verify(
                env, task, rollout_paths, timing
            )

        assert rewards is None
        assert verifier_error is not None
        assert "verifier crashed" in verifier_error
        assert "Judge error on criterion c1" in verifier_error
        mock_judge.assert_awaited_once()
        assert "provider down" not in verifier_error
        assert not rollout_paths.reward_json_path.exists()
        assert "verifier" in timing
        assert vti is None

    @pytest.mark.asyncio
    async def test_verifier_success(self, verify_harness):
        sdk, env, task, tp = verify_harness
        mock_result = MagicMock()
        mock_result.rewards = {"reward": 1.0}
        mock_v = MagicMock()
        mock_v.verify = AsyncMock(return_value=mock_result)
        timing = {}
        with (
            patch("benchflow.task.Verifier", return_value=mock_v),
            patch(
                "benchflow.sandbox.lockdown.harden_before_verify",
                new_callable=AsyncMock,
            ),
        ):
            rewards, verifier_error, vti = await sdk._verify(env, task, tp, timing)
        assert rewards == {"reward": 1.0}
        assert verifier_error is None
        assert vti is None


# Evaluation: retry, resume, bounded log, threshold warning


class TestRetry:
    @pytest.mark.asyncio
    async def test_verifier_error_is_terminal(self, job_factory):
        """Verifier errors exit after 1 attempt — no retry."""
        job, tasks_dir = job_factory(n_tasks=1, max_retries=2)
        job._run_single_task = AsyncMock(
            return_value=RunResult(
                task_name="task-0",
                verifier_error="verifier crashed: x",
            )
        )
        result = await job._run_task(tasks_dir / "task-0")
        assert job._run_single_task.call_count == 1
        assert result.verifier_error == "verifier crashed: x"

    @pytest.mark.asyncio
    async def test_agent_error_still_retries(self, job_factory):
        """Agent install errors are retried."""
        job, tasks_dir = job_factory(n_tasks=1, max_retries=2)
        job._run_single_task = AsyncMock(
            return_value=RunResult(
                task_name="task-0",
                error="Agent claude-agent-acp install failed (rc=1)",
            )
        )
        await job._run_task(tasks_dir / "task-0")
        assert job._run_single_task.call_count == 3  # 1 + 2 retries


class TestResume:
    def test_infra_verifier_errored_reruns(self, tmp_path, caplog):
        """Guards PR #1063: retryable verifier infra must not pin a lost score."""
        task_dir = tmp_path / "task1" / "trial-1"
        task_dir.mkdir(parents=True)
        (task_dir / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "task1",
                    "rollout_name": "task1__trial",
                    "rewards": None,
                    "error": None,
                    "verifier_error": (
                        "verifier crashed: Failed to execute session command: "
                        "(no detail)"
                    ),
                }
            )
        )
        from benchflow.evaluation import Evaluation, EvaluationConfig

        job = Evaluation(
            tasks_dir=tmp_path, jobs_dir=tmp_path, config=EvaluationConfig()
        )
        with caplog.at_level(logging.INFO):
            completed = job._get_completed_tasks()
        assert "task1" not in completed
        assert any("Re-running verifier-errored task" in m for m in caplog.messages)

    def test_sequential_shared_reuses_infra_verifier_error(self, tmp_path):
        """Guards PR #1063: sequential resume must preserve its learning curve."""
        task_dir = tmp_path / "task1" / "trial-1"
        task_dir.mkdir(parents=True)
        (task_dir / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "task1",
                    "rollout_name": "task1__trial",
                    "rewards": None,
                    "error": None,
                    "verifier_error": "verifier timed out after 900s",
                }
            )
        )
        from benchflow.evaluation import Evaluation, EvaluationConfig

        job = Evaluation(
            tasks_dir=tmp_path,
            jobs_dir=tmp_path,
            config=EvaluationConfig(job_mode="sequential-shared"),
        )
        assert "task1" in job._get_completed_tasks()

    def test_pr_1063_older_scored_result_beats_newer_infra_error(self, tmp_path):
        """Guards PR #1063: a later failed retry cannot erase a valid score."""
        scored_dir = tmp_path / "task1" / "trial-1"
        retry_dir = tmp_path / "task1" / "trial-1-retry-1"
        scored_dir.mkdir(parents=True)
        retry_dir.mkdir(parents=True)
        scored_path = scored_dir / "result.json"
        retry_path = retry_dir / "result.json"
        scored_path.write_text(
            json.dumps(
                {
                    "task_name": "task1",
                    "rollout_name": "task1__trial",
                    "rewards": {"reward": 1.0},
                    "error": None,
                    "verifier_error": None,
                }
            )
        )
        retry_path.write_text(
            json.dumps(
                {
                    "task_name": "task1",
                    "rollout_name": "task1__trial",
                    "rewards": None,
                    "error": None,
                    "verifier_error": "verifier timed out after 900s",
                }
            )
        )
        os.utime(scored_path, (1, 1))
        os.utime(retry_path, (2, 2))

        from benchflow.evaluation import Evaluation, EvaluationConfig

        job = Evaluation(
            tasks_dir=tmp_path, jobs_dir=tmp_path, config=EvaluationConfig()
        )
        completed = job._get_completed_tasks()
        assert completed["task1"]["rewards"] == {"reward": 1.0}

    def test_contract_verifier_errored_is_complete(self, tmp_path, caplog):
        """Guards the PR #819 fix for issue #542's misleading resume log."""
        task_dir = tmp_path / "task1" / "trial-1"
        task_dir.mkdir(parents=True)
        (task_dir / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "task1",
                    "rollout_name": "task1__trial",
                    "rewards": None,
                    "error": None,
                    "verifier_error": "verifier crashed: No reward file found",
                }
            )
        )
        from benchflow.evaluation import Evaluation, EvaluationConfig

        job = Evaluation(
            tasks_dir=tmp_path, jobs_dir=tmp_path, config=EvaluationConfig()
        )
        with caplog.at_level(logging.INFO):
            completed = job._get_completed_tasks()
        assert "task1" in completed
        assert any(
            "Reusing completed verifier-errored task" in m for m in caplog.messages
        )
        assert not any("Skipping verifier-errored task" in m for m in caplog.messages)

    def test_agent_errored_not_complete(self, tmp_path):
        task_dir = tmp_path / "task2" / "trial-1"
        task_dir.mkdir(parents=True)
        (task_dir / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "task2",
                    "rollout_name": "task2__trial",
                    "rewards": None,
                    "error": "install failed",
                    "verifier_error": None,
                }
            )
        )
        from benchflow.evaluation import Evaluation, EvaluationConfig

        job = Evaluation(
            tasks_dir=tmp_path, jobs_dir=tmp_path, config=EvaluationConfig()
        )
        assert "task2" not in job._get_completed_tasks()


class TestJobRunLogs:
    """Tests that exercise actual Evaluation.run() and check log output."""

    @pytest.mark.asyncio
    async def test_bounded_log_shows_verifier_error(self, job_factory, caplog):
        job, _ = job_factory(n_tasks=1)
        job._run_single_task = AsyncMock(
            return_value=RunResult(
                task_name="task-0",
                verifier_error="verifier crashed: KeyError",
            )
        )
        with caplog.at_level(logging.INFO):
            await job.run()
        assert any("verifier crashed" in m for m in caplog.messages)

    @pytest.mark.asyncio
    async def test_over_20_pct_threshold_error(self, job_factory, caplog):
        job, _ = job_factory(n_tasks=3)
        call_count = 0

        async def make_result(*_args):
            nonlocal call_count
            r = RunResult(
                task_name=f"task-{call_count}", verifier_error="verifier crashed: x"
            )
            call_count += 1
            return r

        job._run_single_task = make_result
        with caplog.at_level(logging.WARNING):
            await job.run()
        warning_records = [
            r for r in caplog.records if "had verifier errors" in r.message
        ]
        assert warning_records and warning_records[0].levelno == logging.WARNING
        error_records = [r for r in caplog.records if "Over 20%" in r.message]
        assert error_records and error_records[0].levelno == logging.ERROR

    @pytest.mark.asyncio
    async def test_under_20_pct_no_error(self, job_factory, caplog):
        job, _ = job_factory(n_tasks=5)
        results = [
            RunResult(task_name=f"task-{i}", rewards={"reward": 1.0}) for i in range(4)
        ] + [RunResult(task_name="task-4", verifier_error="verifier crashed: x")]
        idx = 0

        async def make_result(*_args):
            nonlocal idx
            r = results[idx]
            idx += 1
            return r

        job._run_single_task = make_result
        with caplog.at_level(logging.WARNING):
            await job.run()
        assert any("had verifier errors" in r.message for r in caplog.records)
        assert not any("Over 20%" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_summary_json_includes_verifier_errored(self, job_factory):
        job, _ = job_factory(n_tasks=1)
        job._run_single_task = AsyncMock(
            return_value=RunResult(
                task_name="task-0",
                verifier_error="verifier crashed: x",
            )
        )
        await job.run()
        summary = json.loads((job._jobs_dir / "summary.json").read_text())
        assert summary["verifier_errored"] == 1

    @pytest.mark.asyncio
    async def test_summary_json_includes_legacy_count_aliases(self, job_factory):
        """Guards the fix from PR #775 for issue #543 against alias regressions."""
        job, _ = job_factory(n_tasks=3)
        results = [
            RunResult(task_name="task-0", rewards={"reward": 1.0}),
            RunResult(task_name="task-1", rewards={"reward": 0.0}),
            RunResult(task_name="task-2", error="agent failed"),
        ]
        idx = 0

        async def make_result(*_args):
            nonlocal idx
            result = results[idx]
            idx += 1
            return result

        job._run_single_task = make_result

        await job.run()

        summary = json.loads((job._jobs_dir / "summary.json").read_text())
        assert summary["passed"] == summary["pass"] == 1
        assert summary["failed"] == summary["fail"] == 1
        assert summary["errored"] == summary["error"] == 1

    @pytest.mark.asyncio
    async def test_agent_error_takes_precedence_in_summary_score_counts(
        self, job_factory
    ):
        job, _ = job_factory(n_tasks=1)
        job._run_single_task = AsyncMock(
            return_value=RunResult(
                task_name="task-0",
                error="Agent prompt exceeded wall-clock budget 5s",
                verifier_error="verifier crashed: No reward file found",
            )
        )
        await job.run()
        summary = json.loads((job._jobs_dir / "summary.json").read_text())
        assert summary["errored"] == 1
        assert summary["verifier_errored"] == 0
        assert summary["verifier_error_categories"]


# EvaluationResult invariant


def test_total_invariant():
    from benchflow.evaluation import EvaluationConfig, EvaluationResult

    jr = EvaluationResult(
        job_name="t",
        config=EvaluationConfig(),
        total=4,
        passed=1,
        failed=1,
        errored=1,
        verifier_errored=1,
    )
    assert jr.passed + jr.failed + jr.errored + jr.verifier_errored == jr.total


@pytest.fixture
def sample_metrics():
    return BenchmarkMetrics(
        benchmark="test",
        agent="test",
        model="test",
        tasks=[
            TaskMetrics(task_name="pass1", reward=1.0, n_tool_calls=3, duration_sec=10),
            TaskMetrics(task_name="fail1", reward=0.0, n_tool_calls=5, duration_sec=20),
            TaskMetrics(
                task_name="err1",
                reward=None,
                error="timed out",
                n_tool_calls=1,
                duration_sec=5,
            ),
            TaskMetrics(
                task_name="verr1",
                reward=None,
                verifier_error="verifier crashed: x",
                n_tool_calls=100,
                duration_sec=999,
            ),
            TaskMetrics(
                task_name="verr2",
                reward=None,
                verifier_error="verifier timed out after 900s",
                n_tool_calls=50,
                duration_sec=500,
            ),
        ],
    )


class TestMetricsVerifierError:
    def test_counts(self, sample_metrics):
        assert sample_metrics.verifier_errored == 2
        assert sample_metrics.errored == 1

    def test_error_breakdowns_are_separate(self, sample_metrics):
        assert VERIFIER_FAILED not in sample_metrics.error_breakdown
        bd = sample_metrics.verifier_error_breakdown
        assert bd[VERIFIER_FAILED] == 1
        assert bd[VERIFIER_TIMEOUT] == 1

    def test_averages_exclude_verifier_errored(self, sample_metrics):
        # Only pass1 (3/10) and fail1 (5/20)
        assert sample_metrics.avg_tool_calls == 4.0
        assert sample_metrics.avg_duration == 15.0

    def test_score_excl_errors(self, sample_metrics):
        assert sample_metrics.score_excl_errors == 0.5  # 1 passed / (1+1)

    def test_summary_includes_verifier_fields(self, sample_metrics):
        s = sample_metrics.summary()
        assert s["verifier_errored"] == 2
        assert sorted(s["verifier_errored_tasks"]) == ["verr1", "verr2"]
        assert "verifier_error_breakdown" in s

    def test_collect_metrics_reads_verifier_error(self, tmp_path):
        from benchflow.metrics import collect_metrics

        task_dir = tmp_path / "task1" / "trial-1"
        task_dir.mkdir(parents=True)
        now = datetime.now().isoformat()
        (task_dir / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "task1",
                    "rewards": None,
                    "error": None,
                    "verifier_error": "verifier crashed: KeyError",
                    "n_tool_calls": 5,
                    "n_prompts": 1,
                    "started_at": now,
                    "finished_at": now,
                }
            )
        )
        m = collect_metrics(tmp_path)
        assert m.tasks[0].verifier_error == "verifier crashed: KeyError"
        assert m.tasks[0].verifier_errored is True


@pytest.mark.parametrize(
    "reward,error,verifier_error,expected",
    [
        (None, None, "verifier crashed: x", True),
        (1.0, None, None, False),
        (None, "timed out", None, False),
        (None, "timed out", "verifier crashed: x", True),
        (0.0, None, "verifier crashed: x", True),
    ],
)
def test_task_metrics_verifier_errored(reward, error, verifier_error, expected):
    t = TaskMetrics(
        task_name="t", reward=reward, error=error, verifier_error=verifier_error
    )
    assert t.has_verifier_error_evidence is expected
    assert t.verifier_errored is expected


def test_reward_bearing_verifier_evidence_counts_as_completed_for_averages():
    m = BenchmarkMetrics(
        benchmark="test",
        agent="test",
        model="test",
        tasks=[
            TaskMetrics(
                task_name="reward-with-verifier-evidence",
                reward=0.0,
                verifier_error="verifier crashed: stale reward rejected",
                n_tool_calls=10,
                duration_sec=20,
            )
        ],
    )

    assert m.failed == 1
    assert m.score_verifier_errored == 0
    assert m.tasks[0].has_verifier_error_evidence is True
    assert m.avg_tool_calls == 10
    assert m.avg_duration == 20


class TestTrajectorySource:
    """trajectory_source and partial_trajectory fields in RunResult and result.json."""

    @pytest.mark.parametrize(
        "source,partial,expected_source,expected_partial",
        [
            ("acp", False, "acp", False),
            ("scraped", False, "scraped", False),
            ("partial_acp", True, "partial_acp", True),
            (None, False, None, False),
        ],
    )
    def test_trajectory_source_in_result_json(
        self, build_result_json, source, partial, expected_source, expected_partial
    ):
        data = build_result_json(trajectory_source=source, partial_trajectory=partial)
        assert data["trajectory_source"] == expected_source
        assert data["partial_trajectory"] == expected_partial


class TestScrapedTrajectoryTrust:
    """Scraped trajectory must NOT overwrite ACP-sourced n_tool_calls.

    These tests exercise the actual SDK.run() codepath by mocking all
    external dependencies and verifying n_tool_calls is never derived
    from agent-writable data.
    """

    @pytest.fixture
    def sdk_run_mocks(self, tmp_path):
        """Mocks for SDK.run() that reach scraping/finally without real containers."""
        from benchflow.sdk import SDK

        sdk = SDK()

        mock_env = AsyncMock()
        mock_env.exec = AsyncMock(
            # Required publication checks the sandbox protocol's
            # return_code, not an unrelated mock exit_code attribute.
            return_value=MagicMock(stdout="", stderr="", return_code=0)
        )
        mock_env.stop = AsyncMock()

        task_dir = tmp_path / "task"
        task_dir.mkdir()
        (task_dir / "task.toml").write_text(
            'version = "1.0"\n[verifier]\ntimeout_sec = 5\n'
            "[agent]\ntimeout_sec = 5\n[environment]\n"
        )
        (task_dir / "environment").mkdir()
        (task_dir / "environment" / "Dockerfile").write_text("FROM ubuntu:22.04\n")
        (task_dir / "instruction.md").write_text("do the thing")

        return sdk, mock_env, task_dir

    @contextlib.contextmanager
    def _patch_sdk_run(self, sdk, mock_env, extra_patches):
        """Apply shared + extra patches for SDK.run() internals."""
        planes = MagicMock()
        planes.install_docker_compat.return_value = None
        planes.extract_usage.return_value = {
            "n_input_tokens": None,
            "n_output_tokens": None,
            "n_cache_read_tokens": None,
            "n_cache_creation_tokens": None,
            "total_tokens": None,
            "cost_usd": None,
            "usage_source": "unavailable",
            "price_source": None,
        }
        planes.resolve_locked_paths.return_value = []
        planes.resolve_agent_env.side_effect = lambda _agent, _model, env: env or {}
        planes.agent_launch.side_effect = (
            lambda agent, *, disallow_web_tools, disallow_hosted_search=False: agent
        )
        planes.create_environment.return_value = mock_env
        planes.stage_dockerfile_deps.return_value = None
        planes.inject_skills_into_dockerfile.return_value = None
        planes.setup_sandbox_user = AsyncMock(return_value="/app")
        planes.snapshot_build_config = AsyncMock()
        planes.seed_verifier_workspace = AsyncMock()
        planes.prepare_verifier_runtime = AsyncMock()
        planes.install_agent = AsyncMock(
            return_value=MagicMock(
                credential_files={},
                home_dirs=[],
                skill_paths=[],
                env_mapping={},
            )
        )
        planes.write_credential_files = AsyncMock()
        planes.upload_subscription_auth = AsyncMock()
        planes.apply_web_tool_policy = AsyncMock()
        planes.deploy_skills = AsyncMock()
        planes.lockdown_paths = AsyncMock()
        planes.ensure_litellm_runtime = AsyncMock(
            side_effect=lambda **kwargs: (kwargs["agent_env"], None)
        )
        planes.connect_acp = AsyncMock()
        planes.execute_prompts = AsyncMock()
        planes.stop_provider_runtime = AsyncMock()
        # The root agent under the open network is now held by the metadata
        # block; the agent starts once it is on.
        from benchflow.sandbox.cloud_metadata import cloud_metadata_record

        planes.block_cloud_metadata = AsyncMock(
            return_value=cloud_metadata_record("on", "the test's block")
        )
        patches = [
            patch("benchflow.rollout.default_rollout_planes", return_value=planes),
            *extra_patches,
        ]
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            yield planes

    @pytest.mark.asyncio
    async def test_pr_942_provider_capture_repairs_nonempty_acp(self, sdk_run_mocks):
        """Guards PR #942: cleanup reconciles trusted evidence into ACP."""

        sdk, mock_env, task_dir = sdk_run_mocks
        acp = [
            {
                "type": "tool_call",
                "tool_call_id": "call-1",
                "kind": "execute",
                "title": "bash",
                "status": "completed",
                "content": [],
            }
        ]
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps(
                                {"command": "cat /root/input/settings.yaml"}
                            ),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "content": "returned input",
            },
        ]
        provider_trajectory = Trajectory(
            session_id="provider-capture",
            exchanges=[
                LLMExchange(
                    request=LLMRequest(body={"messages": messages}),
                    response=LLMResponse(body={}),
                )
            ],
        )
        usage_runtime = MagicMock()
        usage_runtime.server.trajectory = provider_trajectory
        mock_session = MagicMock()
        mock_session.tool_calls = [MagicMock()]
        mock_acp = AsyncMock()
        mock_acp.session = mock_session
        mock_acp.close = AsyncMock()

        with self._patch_sdk_run(
            sdk,
            mock_env,
            [
                patch(
                    "benchflow.rollout._verify_rollout",
                    new_callable=AsyncMock,
                    return_value=({"reward": 0.0}, None, None),
                ),
            ],
        ) as planes:
            planes.ensure_litellm_runtime.side_effect = None
            planes.ensure_litellm_runtime.return_value = (
                {"TEST": "1"},
                usage_runtime,
            )
            planes.connect_acp.return_value = (
                mock_acp,
                mock_session,
                MagicMock(),
                "opencode",
            )
            planes.execute_prompts.return_value = (acp, 1)
            result = await sdk.run(
                task_dir,
                agent="opencode",
                agent_env={"TEST": "1"},
                sandbox_user=None,
                jobs_dir=task_dir.parent / "jobs",
            )

        assert result.trajectory_source == "acp"
        assert result.trajectory[0]["title"] == "cat /root/input/settings.yaml"
        assert result.trajectory[0]["content"] == [
            {
                "type": "content",
                "content": {"type": "text", "text": "returned input"},
            }
        ]

    @pytest.mark.asyncio
    async def test_scraped_trajectory_preserves_n_tool_calls(
        self, sdk_run_mocks, caplog
    ):
        """Guards the reward-output regression on v0.5-integration@ffef85d.

        SDK.run delegates to Rollout, so this test must mock the Rollout
        verifier seam; otherwise the mock sandbox runs a real verifier and
        produces result.json with a missing-reward verifier_error.
        """
        sdk, mock_env, task_dir = sdk_run_mocks

        forged = [{"type": "tool_call", "name": f"fake_{i}"} for i in range(100)]
        mock_session = MagicMock()
        mock_session.tool_calls = [MagicMock() for _ in range(5)]
        mock_acp = AsyncMock()
        mock_acp.session = mock_session
        mock_acp.close = AsyncMock()

        with (
            self._patch_sdk_run(
                sdk,
                mock_env,
                [
                    patch(
                        "benchflow.rollout._scrape_agent_trajectory",
                        new_callable=AsyncMock,
                        return_value=forged,
                    ),
                    patch(
                        "benchflow.rollout._verify_rollout",
                        new_callable=AsyncMock,
                        return_value=({"reward": 1.0}, None, None),
                    ),
                ],
            ) as planes,
            caplog.at_level(logging.WARNING),
        ):
            planes.connect_acp.return_value = (
                mock_acp,
                mock_session,
                MagicMock(),
                "test-agent --run",
            )
            planes.execute_prompts.return_value = ([], 5)
            result = await sdk.run(
                task_dir,
                agent="test-agent --run",
                agent_env={"TEST": "1"},
                sandbox_user=None,
                jobs_dir=task_dir.parent / "jobs",
            )

        assert result.n_tool_calls == 5, (
            "ACP n_tool_calls must survive scraping fallback"
        )
        assert result.rewards == {"reward": 1.0}
        assert result.verifier_error is None
        assert result.trajectory_source == "scraped"
        assert len(result.trajectory) == 100
        assert any("UNTRUSTED" in m for m in caplog.messages)

        matches = list(
            (task_dir.parent / "jobs").glob(f"*/{result.rollout_name}/result.json")
        )
        assert len(matches) == 1
        result_json = json.loads(matches[0].read_text())
        assert result_json["rewards"] == {"reward": 1.0}
        assert result_json["verifier_error"] is None

    @pytest.mark.asyncio
    async def test_partial_acp_uses_session_tool_calls(self, sdk_run_mocks):
        """Finally block: partial_acp path gets n_tool_calls from session, not trajectory."""
        sdk, mock_env, task_dir = sdk_run_mocks

        mock_session = MagicMock()
        mock_session.tool_calls = [MagicMock() for _ in range(3)]
        partial_events = [{"type": "tool_call"}] * 7 + [{"type": "message"}] * 3
        mock_acp = AsyncMock()
        mock_acp.session = mock_session
        mock_acp.close = AsyncMock()

        with self._patch_sdk_run(
            sdk,
            mock_env,
            [
                patch(
                    "benchflow.rollout._capture_session_trajectory",
                    return_value=partial_events,
                ),
                patch(
                    "benchflow.rollout._scrape_agent_trajectory",
                    new_callable=AsyncMock,
                    return_value=[],
                ),
            ],
        ) as planes:
            planes.connect_acp.return_value = (
                mock_acp,
                mock_session,
                MagicMock(),
                "test-agent --run",
            )
            planes.execute_prompts.side_effect = ConnectionError("lost")
            result = await sdk.run(
                task_dir,
                agent="test-agent --run",
                agent_env={"TEST": "1"},
                sandbox_user=None,
                jobs_dir=task_dir.parent / "jobs",
            )

        assert result.n_tool_calls == 3, (
            "Must use session.tool_calls, not trajectory count"
        )
        assert result.trajectory_source == "partial_acp"
        assert result.partial_trajectory is True
