"""Guard against losing current JSONL error categories on commit 18cc7e808."""

import json
from pathlib import Path

from benchflow.jobs import load_results_jsonl
from benchflow.trajectories.results import write_rollout_results_jsonl


def _read_back(folder: Path, **changes):
    fields = {"error": None, "verifier_error": None, "rewards": None, **changes}
    write_rollout_results_jsonl(
        folder,
        task_name="demo",
        rollout_name="demo__1",
        agent="team-agent",
        agent_name="team-agent",
        model="demo",
        n_tool_calls=1,
        prompts=["test"],
        trajectory=[],
        partial_trajectory=False,
        **fields,
    )
    return load_results_jsonl(folder / "results.jsonl")[0]


def test_usage_limit_category_survives_export(tmp_path: Path) -> None:
    trial = _read_back(
        tmp_path,
        error="usage limit reached (plan exhausted)",
        error_category="usage_limit",
    )
    assert trial.result.error_category == "usage_limit"
    assert trial.reward is None
    assert trial.assessment == "unscored"


def test_verifier_error_category_survives_export(tmp_path: Path) -> None:
    trial = _read_back(
        tmp_path,
        verifier_error="Verifier could not start",
        verifier_error_category="verifier_infra",
    )
    assert trial.result.verifier_error_category == "verifier_infra"
    assert trial.reward is None


def test_graded_timeout_keeps_execution_and_partial_reward(tmp_path: Path) -> None:
    trial = _read_back(
        tmp_path,
        error="Agent exceeded its time limit",
        error_category="timeout",
        rewards={"reward": 0.6},
    )
    assert trial.execution == "timed_out"
    assert trial.assessment == "scored"
    assert trial.reward == 0.6


def test_only_current_known_channel_categories_count(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    blocks = [
        None,
        [],
        {"schema_version": 2, "error_category": "timeout"},
        {"schema_version": True, "error_category": "timeout"},
        {"schema_version": "1", "error_category": "timeout"},
        {"schema_version": 1, "error_category": ["timeout"]},
        {"schema_version": 1, "verifier_error_category": "usage_limit"},
        {"schema_version": 1, "error_category": "unrecognized"},
        {
            "schema_version": 1,
            "events": {"usage_limit_info": {"category": "usage_limit"}},
        },
    ]
    records = [
        {"info": {"task_id": "demo", "diagnostics": block}, "reward": 1.0}
        for block in blocks
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    trials = load_results_jsonl(path)
    assert len(trials) == len(records)
    for trial in trials:
        assert trial.result.error_category is None
        assert trial.result.verifier_error_category is None
        assert trial.passed


def test_agent_and_verifier_channels_are_independent(tmp_path: Path) -> None:
    trial = _read_back(
        tmp_path,
        error="Agent exceeded its time limit",
        error_category="timeout",
        verifier_error="Verifier could not start",
        verifier_error_category="verifier_infra",
    )
    assert trial.result.error_category == "timeout"
    assert trial.result.verifier_error_category == "verifier_infra"
    assert trial.reward is None
