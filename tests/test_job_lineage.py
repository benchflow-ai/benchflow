"""Validate SDK archives against benchhub LineageArchive at merge ac6b649b6fadf85c3abcfa20e80451ef3b052a48.

From that benchhub checkout, regenerate the SDK fixture with:

    uv run python -c 'import json; from benchhub.lineage import Ledger; print(json.dumps(Ledger.model_json_schema(), indent=2))' > "$SDK/tests/fixtures/lineage-archive.schema.json"

Set SDK to the SDK checkout. LineageArchive in contract/openapi/lineage.yaml
is the same schema, including the cross-upload parent coordinates.
"""

import asyncio
import json
import tarfile
from pathlib import Path

import jsonschema
import pytest

from benchflow._utils.job_lineage import write_lineage
from benchflow.cli._hub_client import _pack_job
from benchflow.evaluation import _set_aside
from tests.test_attempt_decision_recorded import IDLE, _attempt, _evaluation


def packed(job, slot_map=None):
    archive = job.parent / "export.tar.gz"
    if slot_map is None:
        _pack_job(job, archive)
    else:
        _pack_job(job, archive, slot_map=slot_map)
    with tarfile.open(archive) as tar:
        doc = json.load(tar.extractfile(f"{job.name}/lineage.json"))
    schema = Path(__file__).parent / "fixtures" / "lineage-archive.schema.json"
    jsonschema.validate(
        doc,
        json.loads(schema.read_bytes()),
        format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
    )
    return doc


def trial(job, folder, **payload):
    dest = job / folder
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "result.json").write_text(
        json.dumps(dict(task_name="task", model="m", agent="a") | payload)
    )
    return dest


def test_legacy_only_reports_recorded_facts(tmp_path):
    job = tmp_path / "job"
    trial(job, "task__a", score_outcome="failed")
    doc = packed(job)
    assert doc["submission_id"] is None
    assert doc["rules"] == [] and doc["scored_at"] is None
    assert doc["rows"] == [
        dict(
            id="task__a",
            attempt=None,
            parent=None,
            start_reason=None,
            valid=None,
            void_reason=None,
            started_at=None,
            outcome="failed",
        )
    ]


def test_set_aside_uses_move_receipt(tmp_path):
    job = tmp_path / "job"
    dest = _set_aside(job, [trial(job, "task__a")], "model changed", whole_job=False)
    (row,) = packed(job)["rows"]
    assert row["id"] == (dest / "task__a").relative_to(job).as_posix()
    assert (row["valid"], row["void_reason"]) == (False, "model changed")


def test_campaign_across_two_uploads(tmp_path):
    mapping = tmp_path / "campaign.json"
    mapping.write_text(
        json.dumps(
            {
                "submission_id": "example-campaign",
                "rules": [{"id": "rerun", "text": "Repeat once", "scope": "all"}],
                "slots": {
                    "task-m-a": [
                        {"job": "wave1", "folder": "task__a"},
                        {"job": "wave2", "folder": "task__b", "start_reason": "rerun"},
                        {"job": "wave2", "folder": "task__c", "start_reason": "rerun"},
                    ]
                },
            }
        )
    )
    for job, folders in [("wave1", ["task__a"]), ("wave2", ["task__b", "task__c"])]:
        for folder in folders:
            trial(tmp_path / job, folder)
    # Wave 2 can reach the hub before its predecessor.
    second_wave = packed(tmp_path / "wave2", mapping)
    first_wave = packed(tmp_path / "wave1", mapping)
    assert (
        second_wave["submission_id"]
        == first_wave["submission_id"]
        == "example-campaign"
    )
    two, three = second_wave["rows"]
    (one,) = first_wave["rows"]
    assert {row["campaign_slot"] for row in (one, two, three)} == {"task-m-a"}
    assert [
        (r["attempt"], r["parent"], r["start_reason"]) for r in (one, two, three)
    ] == [
        (1, None, "first"),
        (2, {"campaign_slot": "task-m-a", "attempt": 1}, "rerun"),
        (3, "task__b", "rerun"),
    ]


@pytest.mark.parametrize(
    ("error", "verifier", "rule"),
    [
        (IDLE, None, "idle_timeout"),
        ("sandbox startup failed: docker compose up exited 1", None, "sandbox_setup"),
        ("install failed", None, "install_failure"),
        ("broken pipe", None, "pipe_closed"),
        ("ACP error", None, "acp_error"),
        ("connection lost", None, "infra_failure"),
        ("phase timed out", None, "phase_timeout"),
        ("provider api error [server/transient]", None, "api_error"),
        (None, "verifier_wedge: command never started", "verifier_infra"),
    ],
)
def test_retry_decision_creates_edge_and_void(tmp_path, error, verifier, rule):
    evaluation = _evaluation(tmp_path, [])
    evaluation._write_evaluation_record()
    first = _attempt(tmp_path, "t1__a", error=error, rewards=None)
    first.error_category = rule if error else None
    first.verifier_error = verifier
    second = _attempt(tmp_path, "t1__b", error=None, rewards={"reward": 0})
    queue = iter([first, second])

    async def run_single(*args):
        result = next(queue)
        trial(
            evaluation.job_dir,
            result.rollout_name,
            rewards=result.rewards,
            error=result.error,
        )
        return result

    evaluation._run_single_task = run_single
    asyncio.run(evaluation._run_task(tmp_path / "tasks" / "t1"))
    doc = packed(evaluation.job_dir)
    a, b = doc["rows"]
    assert (a["attempt"], a["start_reason"], a["valid"], a["void_reason"]) == (
        1,
        "first",
        False,
        rule,
    )
    assert (b["attempt"], b["parent"], b["start_reason"], b["valid"]) == (
        2,
        a["id"],
        rule,
        True,
    )
    registration = next(r for r in doc["rules"] if r["id"] == rule)
    assert (
        registration["registered_at"] and registration["registered_by"] == "benchflow"
    )
    evaluation._write_evaluation_record()
    record = json.loads((evaluation.job_dir / "evaluation.json").read_bytes())
    assert record["lineage_rules"] == doc["rules"]
    assert {r["registered_at"] for r in doc["rules"]} == {record["created_at"]}


def test_superseded_final_after_resume(tmp_path):
    evaluation = _evaluation(tmp_path, [])
    evaluation._write_evaluation_record()
    for name in ("t1__z", "t1__a"):
        result = _attempt(tmp_path, name, error=None, rewards={"reward": 1.0})

        async def run_single(*args, result=result):
            trial(evaluation.job_dir, result.rollout_name, rewards=result.rewards)
            return result

        evaluation._run_single_task = run_single
        asyncio.run(evaluation._run_task(tmp_path / "tasks" / "t1"))
    rows = sorted(packed(evaluation.job_dir)["rows"], key=lambda row: row["attempt"])
    assert [(r["id"], r["attempt"], r["valid"], r["void_reason"]) for r in rows] == [
        ("t1__z", 1, False, "superseded"),
        ("t1__a", 2, True, None),
    ]
    assert rows[1]["start_reason"] is None


def test_legacy_resume_does_not_backdate_rules(tmp_path):
    evaluation = _evaluation(tmp_path, [])
    trial(evaluation.job_dir, "t1__old")
    evaluation._write_evaluation_record()
    assert packed(evaluation.job_dir)["rules"] == []


def test_retry_registration_respects_exclusions(tmp_path):
    evaluation = _evaluation(tmp_path, [])
    evaluation._config.retry.retry_on_pipe = False
    evaluation._config.retry.exclude_categories.add("acp_error")
    evaluation._write_evaluation_record()
    registered = {rule["id"] for rule in packed(evaluation.job_dir)["rules"]}
    assert {"pipe_closed", "acp_error"}.isdisjoint(registered)
    assert "idle_timeout" in registered


def test_linked_result_cannot_supply_lineage(tmp_path):
    job = tmp_path / "job"
    outside = trial(tmp_path / "other", "task__one")
    trial(job, "real")
    (job / "linked-trial").symlink_to(outside)
    (job / "linked-result").mkdir()
    (job / "linked-result" / "result.json").symlink_to(outside / "result.json")
    assert [r["id"] for r in packed(job)["rows"]] == ["real"]


def test_campaign_cannot_link_different_local_slots(tmp_path):
    job = tmp_path / "job"
    trial(job, "a")
    trial(job, "b", model="different")
    mapping = tmp_path / "map.json"
    mapping.write_text(
        json.dumps(
            {
                "submission_id": "example",
                "slots": {
                    "s": [{"job": "job", "folder": "a"}, {"job": "job", "folder": "b"}]
                },
            }
        )
    )
    with pytest.raises(ValueError, match="mixes tasks"):
        packed(job, mapping)
    assert not (job / "lineage.json").exists()


def test_restart_changed_links_moved_parent_and_keeps_original_registration(tmp_path):
    evaluation = _evaluation(tmp_path, [])
    evaluation._restart_changed = True
    evaluation._write_evaluation_record()
    names = iter(["t1__old", "t1__new"])

    async def run_single(*args):
        name = next(names)
        result = _attempt(tmp_path, name, error=None, rewards={"reward": 1})
        trial(evaluation.job_dir, name, rewards=result.rewards)
        return result

    evaluation._run_single_task = run_single
    asyncio.run(evaluation._run_task(tmp_path / "tasks/t1"))
    archive = _set_aside(
        evaluation.job_dir,
        [evaluation.job_dir / "t1__old"],
        "time cap changed",
        whole_job=False,
    )
    evaluation._restart_batch = archive.name
    asyncio.run(evaluation._run_task(tmp_path / "tasks/t1"))
    before, after = sorted(
        packed(evaluation.job_dir)["rows"], key=lambda r: r["attempt"]
    )
    assert before["void_reason"] == "time cap changed"
    assert (after["attempt"], after["parent"], after["start_reason"]) == (
        2,
        before["id"],
        "restart_changed",
    )


def test_slot_map_preserves_publisher_evidence_for_jobs_with_same_name(tmp_path):
    job = tmp_path / "wave2/spec"
    trial(job, "task__b")
    doc = {
        "rules": [{"id": "repeat", "text": "Repeat once"}],
        "scored_at": "2026-01-01T01:00:00Z",
        "runner": {"package_version": "0.10.4"},
        "rows": [{"id": "task__b", "valid": False, "void_reason": "grading policy"}],
    }
    (job / "lineage.json").write_text(json.dumps(doc))
    write_lineage(job)
    assert json.loads((job / "lineage.json").read_bytes()) == doc
    mapping = tmp_path / "map.json"
    mapping.write_text(
        json.dumps(
            {
                "submission_id": "example",
                "slots": {
                    "same-slot": [
                        {"job": "wave1/spec", "folder": "task__a"},
                        {
                            "job": "wave2/spec",
                            "folder": "task__b",
                            "start_reason": "repeat",
                        },
                    ]
                },
            }
        )
    )
    exported = packed(job, mapping)
    assert exported["scored_at"] == doc["scored_at"]
    assert exported["rules"] == doc["rules"]
    assert exported["runner"] == doc["runner"]
    (b,) = exported["rows"]
    assert (b["attempt"], b["valid"], b["void_reason"]) == (2, False, "grading policy")


def test_enabling_retries_on_resume_never_backdates_the_rule(tmp_path):
    evaluation = _evaluation(tmp_path, [])
    evaluation._config.retry.max_retries = 0
    evaluation._write_evaluation_record()
    evaluation._config.retry.max_retries = 1
    evaluation._write_evaluation_record()
    endings = iter([("t1__a", IDLE, None), ("t1__b", None, {"reward": 1})])

    async def run_single(*args):
        name, error, rewards = next(endings)
        result = _attempt(tmp_path, name, error=error, rewards=rewards)
        trial(evaluation.job_dir, name, rewards=rewards, error=error)
        return result

    evaluation._run_single_task = run_single
    asyncio.run(evaluation._run_task(tmp_path / "tasks/t1"))
    doc = packed(evaluation.job_dir)
    a, b = doc["rows"]
    assert doc["rules"] == []
    assert (b["attempt"], b["parent"], b["start_reason"]) == (2, a["id"], None)


def test_missing_retry_predecessor_preserves_only_known_fields(tmp_path):
    job = tmp_path / "job"
    folder = trial(job, "t1__b")
    (job / "evaluation.json").write_text(
        json.dumps({"lineage_rules": [{"id": "pipe_closed"}]})
    )
    (folder / "attempt-decision.json").write_text(
        json.dumps(
            {
                "decision": "final",
                "task": "task",
                "attempt": 2,
                "sequence": 1,
                "lineage": {
                    "loop": "loop-one",
                    "loop_started_at": "2026-01-01T01:00:00Z",
                    "start_rule": "pipe_closed",
                    "outcome": "passed",
                },
            }
        )
    )
    (row,) = packed(job)["rows"]
    assert (row["parent"], row["attempt"], row["start_reason"], row["valid"]) == (
        None,
        None,
        "pipe_closed",
        True,
    )


@pytest.mark.parametrize("change", ["reverse", "split", "wrong reason"])
def test_slot_map_cannot_replace_recorded_retry(tmp_path, change):
    evaluation = _evaluation(tmp_path, [])
    evaluation._write_evaluation_record()
    job = evaluation.job_dir
    queue = iter([("t1__a", IDLE, None), ("t1__b", None, {"reward": 1})])

    async def run_single(*args):
        name, error, rewards = next(queue)
        result = _attempt(tmp_path, name, error=error, rewards=rewards)
        trial(job, name, rewards=rewards, error=error)
        return result

    evaluation._run_single_task = run_single
    asyncio.run(evaluation._run_task(tmp_path / "tasks/t1"))
    a, b = ({"job": job.name, "folder": f"t1__{letter}"} for letter in "ab")
    slots = {"s": [a, b]}
    if change == "reverse":
        slots["s"].reverse()
    elif change == "split":
        slots = {"s": [a], "other": [b]}
    else:
        b["start_reason"] = "acp_error"
    m = tmp_path / "map.json"
    m.write_text(json.dumps({"submission_id": "campaign", "slots": slots}))
    with pytest.raises(ValueError) as exc:
        packed(job, m)
    for fact in (
        "t1__b",
        "t1__a",
        "idle_timeout",
        "acp_error" if change == "wrong reason" else "first",
    ):
        assert fact in str(exc.value)


def test_packing_read_only_job_refreshes_snapshot(tmp_path):
    job = tmp_path / "job"
    original = trial(job, "task__a", score_outcome="failed")
    write_lineage(job)
    snapshot = (job / "lineage.json").read_bytes()
    moved = _set_aside(job, [original], "model changed", whole_job=False)
    trial(job, "task__b", score_outcome="passed")
    job.chmod(0o555)
    try:
        rows = packed(job)["rows"]
        assert {r["id"] for r in rows} == {
            "task__b",
            (moved / original.name).relative_to(job).as_posix(),
        }
        assert (job / "lineage.json").read_bytes() == snapshot
    finally:
        job.chmod(0o755)


def test_push_never_writes_into_a_legacy_job(tmp_path):
    job = tmp_path / "job"
    trial(job, "task__a")
    job.chmod(0o555)
    try:
        assert packed(job)["rows"][0]["id"] == "task__a"
        assert not (job / "lineage.json").exists()
    finally:
        job.chmod(0o755)


def test_campaign_rules_belong_to_one_push(tmp_path):
    job = tmp_path / "job"
    trial(job, "task__a")
    mapping = tmp_path / "map.json"
    campaign = {
        "submission_id": "campaign",
        "rules": [{"id": "r", "text": "first wording"}],
        "slots": {"s": [{"job": "job", "folder": "task__a"}]},
    }
    mapping.write_text(json.dumps(campaign))
    first = packed(job, mapping)
    assert first["rules"][0]["text"] == "first wording"
    assert not (job / "lineage.json").exists()
    # An older packer may already have left its projection in the job.
    (job / "lineage.json").write_text(json.dumps(first))
    assert packed(job)["submission_id"] is None
    campaign["rules"][0]["text"] = "revised wording"
    mapping.write_text(json.dumps(campaign))
    assert packed(job, mapping)["rules"][0]["text"] == "revised wording"
    del campaign["rules"]
    mapping.write_text(json.dumps(campaign))
    assert packed(job, mapping)["rules"] == []


def test_unavailable_lineage_leaves_trials_in_upload(tmp_path, capsys):
    job = tmp_path / "job"
    trial(job, "task__a")
    (job / "evaluation.json").write_text(
        json.dumps({"lineage_rules": [{"text": "no id"}]})
    )
    archive = tmp_path / "job.tar.gz"
    _pack_job(job, archive)
    with tarfile.open(archive) as tar:
        assert f"{job.name}/task__a/result.json" in tar.getnames()
        assert f"{job.name}/lineage.json" not in tar.getnames()
    assert "lineage" in capsys.readouterr().out.lower()


def test_map_can_offset_job_local_attempts_without_losing_retry_reason(tmp_path):
    job = tmp_path / "wave"
    (trial(job, "t1__a") / "attempt-decision.json").write_text(
        json.dumps(
            {
                "decision": "retried",
                "attempt": 1,
                "lineage": {
                    "loop": "local",
                    "loop_started_at": "2026-01-01T01:00:00Z",
                    "retry_rule": "r",
                },
            }
        )
    )
    (trial(job, "t1__b") / "attempt-decision.json").write_text(
        json.dumps(
            {
                "decision": "final",
                "attempt": 2,
                "lineage": {
                    "loop": "local",
                    "loop_started_at": "2026-01-01T01:00:00Z",
                    "start_rule": "r",
                },
            }
        )
    )
    (job / "evaluation.json").write_text(json.dumps({"lineage_rules": [{"id": "r"}]}))
    m = tmp_path / "map.json"
    m.write_text(
        json.dumps(
            {
                "submission_id": "campaign",
                "slots": {
                    "s": [
                        {"job": "previous", "folder": "other"},
                        {"job": "wave", "folder": "t1__a"},
                        {"job": "wave", "folder": "t1__b"},
                    ]
                },
            }
        )
    )
    a, b = packed(job, m)["rows"]
    assert (a["attempt"], a["parent"], a["start_reason"]) == (
        2,
        {"campaign_slot": "s", "attempt": 1},
        None,
    )
    assert (b["attempt"], b["parent"], b["start_reason"]) == (3, a["id"], "r")


def test_large_ledger_omits_only_unknown_fields():
    from benchflow._utils.job_lineage import MAX_ARCHIVE_BYTES, encode_lineage

    rows = [
        dict(
            id=f"trial-{i:05d}",
            attempt=None,
            parent=None,
            start_reason=None,
            valid=None,
            void_reason=None,
            started_at=None,
            outcome="failed",
        )
        for i in range(10000)
    ]
    data = encode_lineage(dict(rows=rows))
    assert len(data) <= MAX_ARCHIVE_BYTES < len(json.dumps(rows))
    assert json.loads(data)["rows"] == [
        {"id": r["id"], "outcome": "failed"} for r in rows
    ]


def test_unrepresentable_lineage_keeps_all_trial_files(tmp_path, monkeypatch, capsys):
    from benchflow._utils import job_lineage

    job = tmp_path / "job"
    trial(job, "t1__a", score_outcome="passed")
    monkeypatch.setattr(job_lineage, "MAX_ARCHIVE_BYTES", 15)
    _pack_job(job, tmp_path / "out.tar.gz")
    with tarfile.open(tmp_path / "out.tar.gz") as tar:
        assert "job/t1__a/result.json" in tar.getnames()
        assert "job/lineage.json" not in tar.getnames()
    assert "Pushing without lineage.json" in capsys.readouterr().out
