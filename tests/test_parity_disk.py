"""Disk exhaustion in the oracle-parity run of PR #446."""

import json
import subprocess

import pytest

from tools.parity import run, tally


@pytest.mark.parametrize("source", ["error", "traceback", "bench.log"])
def test_read_disk_error_before_abbreviation(tmp_path, source):
    message = (
        "Docker compose build failed: "
        + "x" * 700
        + "\n[Errno 28] No space left on device"
    )
    trial = tmp_path / "job" / "trial"
    trial.mkdir(parents=True)
    if source == "bench.log":
        (tmp_path / source).write_text(message + "\nERROR: bench failed")
    else:
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "error": message
                    if source == "error"
                    else "Docker compose build failed"
                }
            )
        )
        if source == "traceback":
            (trial / "error-traceback.txt").write_text(message)
    row = run.read_trial("task", tmp_path, tmp_path, 1, 2)
    assert row.disk_full
    assert "No space left on device" in row.why


@pytest.mark.parametrize(
    ("again", "expected"),
    [
        (tally.Row("task", reward="1"), "FLAKE"),
        (tally.Row("task", end="UNSCORED", why="invalid Dockerfile"), "REGRESSION"),
        (tally.Row("task", end="UNSCORED", why="ENOSPC"), "INFRA_NO_DISK"),
        (tally.Row("task", reward="0"), "REGRESSION"),
        (tally.Row("task", reward="1", reward_changed="True"), "COUNT"),
    ],
)
def test_classify_isolated_result(again, expected):
    row = tally.Row("task", end="NO-RESULT", why="No space left on device")
    verdict = tally.classify(row, {"task": 1}, tally.load_ledger(), [again])
    assert verdict.cls == expected
    if expected == "INFRA_NO_DISK":
        assert "ENOSPC" in verdict.note


def test_only_multiple_disk_failures_block():
    rows = [tally.Row(k, end="UNSCORED", why="ENOSPC") for k in ("a", "b")]
    for count in (1, 2):
        verdicts = tally.tally(rows[:count], rows[:count], {}, tally.load_ledger())
        assert tally.exit_code(verdicts) == int(count > 1)
        assert f"{count} INFRA_NO_DISK" in tally.render(verdicts)
        assert all(v.blocking == (count > 1) for v in verdicts)


@pytest.mark.parametrize("runner", ["github-hosted", "self-hosted"])
def test_disk_retry_is_independent_of_flaky_ledger(
    tmp_path, monkeypatch, capsys, runner
):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_ENVIRONMENT", runner)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    sample = tmp_path / "sample.tsv"
    sample.write_text("key\ndisk\nother\nscored\n")
    rows = {
        "disk": tally.Row("disk", end="UNSCORED", why="ENOSPC"),
        "other": tally.Row("other", end="UNSCORED", why="invalid Dockerfile"),
        "scored": tally.Row("scored", reward="1", why="ENOSPC"),
    }
    calls = []

    def one(bench, key, task, jobs):
        calls.append(jobs.name)
        return rows[key]

    monkeypatch.setattr(run, "run_one", one)
    monkeypatch.setattr(run.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(tally, "reruns_allowed", lambda *_: 0)
    monkeypatch.setattr(tally, "load_reference", lambda: dict.fromkeys(rows, 1))
    reruns = tmp_path / "reruns"
    run.main(
        [
            "--sample",
            str(sample),
            "--jobs",
            str(tmp_path),
            "--tasks",
            str(tmp_path),
            "--out",
            str(tmp_path / "rows"),
            "--reruns",
            str(reruns),
            "-P",
            "1",
        ]
    )
    expected: list[str | list[str]] = ["disk", "other", "scored"]
    if runner == "github-hosted":
        expected.append(
            [
                "docker",
                "--host",
                "unix:///var/run/docker.sock",
                "system",
                "prune",
                "-af",
            ]
        )
    else:
        assert "retrying alone without Docker cleanup" in capsys.readouterr().err
    assert calls == [*expected, "disk.alone1"]
    assert [r.key for r in tally.load_rows(reruns)] == ["disk"]


@pytest.mark.parametrize(
    ("actions", "runner", "host", "prune"),
    [
        ("true", "github-hosted", "", True),
        ("true", "self-hosted", "", False),
        ("", "github-hosted", "", False),
        ("true", "", "", False),
        ("true", "github-hosted", "ssh://shared", False),
    ],
)
def test_prune_only_on_hosted_local_daemon(monkeypatch, actions, runner, host, prune):
    monkeypatch.setenv("GITHUB_ACTIONS", actions)
    monkeypatch.setenv("RUNNER_ENVIRONMENT", runner)
    monkeypatch.setenv("DOCKER_HOST", host)
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    calls = []

    def docker(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(run.subprocess, "run", docker)
    run._reclaim_disk()
    assert any("prune" in argv for argv in calls) == prune
