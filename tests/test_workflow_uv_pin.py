"""CI installs the same uv BenchFlow pins for sandboxes, on every Python it lists.

``astral-sh/setup-uv`` with no ``version`` installs the newest uv on the day
(run 2406 floated to 0.13.1, whose default Python changed under the proxy
install), so every workflow names the action by commit and uv by version and
sha256, and those must be ``benchflow._uv_pin``'s. The unit job's Python matrix
must be the package's classifiers (3.13 was listed but never tested), and it
runs pytest under xdist. A matrix job reports no check under its own name,
so a separate job keeps reporting the `test` check main requires.
"""

from __future__ import annotations

import os
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchflow._uv_pin import UV_SHA256, UV_VERSION

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
ADMIN_SETUP = ROOT / ".github" / "integration" / "ADMIN_SETUP.md"

# setup-uv v10.3.0 (2026-10-09). A tag can move; a commit cannot.
SETUP_UV = "astral-sh/setup-uv"
SETUP_UV_COMMIT = "1c37ad07a6a961277cf70c0d37d6f313000f5884"

# Every CI job runs on GitHub's x86_64 Linux runners, the platform whose sum
# the workflows carry.
RUNNER_TARGET = "x86_64-unknown-linux-gnu"

# A shell word `uv` or `uvx` (not `uv.lock`, `--extra uv-x`, `setup-uv`).
_UV_COMMAND = re.compile(r"(?<![\w./-])uvx?(?![\w./-])")


def _workflows() -> dict[str, dict[str, Any]]:
    found = sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml"))
    assert found, f"no workflows under {WORKFLOWS}"
    return {path.name: yaml.safe_load(path.read_text()) for path in found}


def _jobs() -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (name, job_id, job)
        for name, workflow in _workflows().items()
        for job_id, job in (workflow.get("jobs") or {}).items()
    ]


def _is_setup_uv(step: dict[str, Any]) -> bool:
    return str(step.get("uses", "")).split("@", 1)[0] == SETUP_UV


def _setup_uv_steps() -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    return [
        (name, job_id, job, step)
        for name, job_id, job in _jobs()
        for step in job.get("steps") or []
        if _is_setup_uv(step)
    ]


def _classifier_pythons() -> list[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    prefix = "Programming Language :: Python :: "
    return [
        c.removeprefix(prefix)
        for c in project["classifiers"]
        if c.startswith(prefix) and re.fullmatch(r"3\.\d+", c.removeprefix(prefix))
    ]


def test_every_workflow_installs_the_uv_benchflow_pins() -> None:
    steps = _setup_uv_steps()
    # test.yml alone has four jobs that install uv; an empty list would mean
    # the parsing broke, not that the pins hold.
    assert len(steps) >= 4, steps
    for name, job_id, job, step in steps:
        where = f"{name} job {job_id}"
        ref = str(step["uses"]).split("@", 1)[1]
        assert ref == SETUP_UV_COMMIT, f"{where}: {SETUP_UV}@{ref}"
        with_ = step.get("with") or {}
        assert str(with_.get("version")) == UV_VERSION, (
            f"{where}: setup-uv version {with_.get('version')!r}, "
            f"benchflow._uv_pin.UV_VERSION is {UV_VERSION!r}"
        )
        assert with_.get("checksum") == UV_SHA256[RUNNER_TARGET], (
            f"{where}: setup-uv checksum is not the {RUNNER_TARGET} sum "
            "in benchflow._uv_pin.UV_SHA256"
        )
        runner = str(job.get("runs-on"))
        # Both variable-selected pools must be Linux x86_64. Check the
        # hosted fallback, which can be a label or a JSON list of labels.
        if runner.startswith("${{"):
            chosen = re.search(r"""\|\| '(?:\[")?(ubuntu-[\w.-]+)(?:"\])?'""", runner)
            assert chosen, f"{where}: missing hosted Ubuntu fallback in {runner!r}"
            runner = chosen.group(1)
        assert runner.startswith("ubuntu-") and "arm" not in runner, (
            f"{where}: runs on {runner!r}; the checksum is the {RUNNER_TARGET} one"
        )
        assert "version-file" not in with_, where


def test_no_job_runs_uv_before_installing_the_pinned_one() -> None:
    """A runner image's own uv, or one a step fetched, would float again."""
    checked = 0
    for name, job_id, job in _jobs():
        pinned = False
        for step in job.get("steps") or []:
            if _is_setup_uv(step):
                pinned = True
                continue
            script = str(step.get("run", ""))
            if not script:
                continue
            assert not re.search(r"pip3? install[^\n]*\buv\b", script), (
                f"{name} job {job_id} installs uv with pip"
            )
            assert "uv self update" not in script, f"{name} job {job_id}"
            if _UV_COMMAND.search(script):
                checked += 1
                assert pinned, (
                    f"{name} job {job_id} runs uv before {SETUP_UV}: {script[:80]!r}"
                )
    assert checked >= 10, checked


@pytest.mark.parametrize(
    ("workflow", "job_id"),
    [("test.yml", "unit"), ("fresh-resolve.yml", "fresh-resolve")],
)
def test_python_matrix_is_the_package_classifiers(workflow: str, job_id: str) -> None:
    job = _workflows()[workflow]["jobs"][job_id]
    pythons = [str(v) for v in job["strategy"]["matrix"]["python-version"]]
    assert pythons == _classifier_pythons() == ["3.12", "3.13"]
    assert job["strategy"].get("fail-fast") is False


def test_unit_job_runs_pytest_under_xdist() -> None:
    steps = _workflows()["test.yml"]["jobs"]["unit"]["steps"]
    pytest_steps = [s for s in steps if "pytest" in str(s.get("run", ""))]
    # The shard's run under xdist, then only the ceiling checks, alone (-n 0).
    (pytest_step,) = [s for s in pytest_steps if "--splits" in s["run"]]
    plan, workers = pytest_step["run"].split('--write-shard-args "$plan"')
    assert "pytest tests/ --collect-only" in plan and "--splits 4" in plan
    assert workers.strip() == 'uv run python -m pytest -n auto "@$plan"'
    others = [s["run"] for s in pytest_steps if s is not pytest_step]
    assert all("-m ceiling" in run and "-n 0" in run for run in others), others
    setup = next(s for s in steps if _is_setup_uv(s))
    assert setup["with"]["python-version"] == "${{ matrix.python-version }}"


def test_fresh_resolve_job_runs_the_script() -> None:
    job = _workflows()["fresh-resolve.yml"]["jobs"]["fresh-resolve"]
    runs = [s for s in job["steps"] if "fresh_resolve.sh" in str(s.get("run", ""))]
    assert len(runs) == 1
    assert runs[0]["env"]["FRESH_RESOLVE_PYTHON"] == "${{ matrix.python-version }}"
    assert (ROOT / "tools" / "ci" / "fresh_resolve.sh").is_file()


def test_fresh_resolve_spreads_the_suite_across_hosted_runners() -> None:
    """Guard against the hosted runner disk exhaustion seen in PR #446."""
    job = _workflows()["fresh-resolve.yml"]["jobs"]["fresh-resolve"]
    shards = job["strategy"]["matrix"]["shard"]
    assert shards == [1, 2, 3, 4]
    steps = job["steps"]
    cleanup = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Free the runner's disk"
    )
    install = next(i for i, step in enumerate(steps) if _is_setup_uv(step))
    assert cleanup < install

    (suite,) = [step for step in steps if "fresh_resolve.sh" in step.get("run", "")]
    assert f"--splits {len(shards)}" in suite["run"]
    assert suite["env"]["FRESH_RESOLVE_SHARD"] == "${{ matrix.shard }}"
    assert '--group "$FRESH_RESOLVE_SHARD"' in suite["run"]
    assert (
        suite["env"]["BENCHFLOW_TEST_RELEASE_SCRATCH"]
        == "${{ matrix.shard == 4 && '1' || '0' }}"
    )
    assert "tmp_path_retention_policy" not in suite["run"]

    (artifact,) = [
        step for step in steps if step.get("name") == "Upload the resolved versions"
    ]
    assert "${{ matrix.python-version }}" in artifact["with"]["name"]
    assert "${{ matrix.shard }}" in artifact["with"]["name"]


def _check_name(job_id: str, job: dict[str, Any]) -> str:
    """The check-run name GitHub reports for a job (one leg's, for a matrix)."""
    name = str(job.get("name", job_id))
    matrix = (job.get("strategy") or {}).get("matrix")
    if matrix and "${{" not in name:
        # GitHub appends the leg's values when the name does not use them.
        name += " (" + ", ".join(str(v[0]) for v in matrix.values()) + ")"
    return name


def test_the_required_test_check_is_still_reported() -> None:
    """ADMIN_SETUP.md makes `test` a required check on main.

    If no job reports a check named `test` (a matrix job reports
    `test (3.12)` and `test (3.13)` instead), every PR and merge-queue
    entry waits on it forever.
    """
    assert re.search(r"^- `test` \(L0", ADMIN_SETUP.read_text(), re.M)
    jobs = _workflows()["test.yml"]["jobs"]
    gates = [j for j, job in jobs.items() if _check_name(j, job) == "test"]
    assert len(gates) == 1, [_check_name(j, job) for j, job in jobs.items()]
    gate = jobs[gates[0]]
    assert "strategy" not in gate
    matrix_jobs = [j for j, job in jobs.items() if "strategy" in job]
    assert "unit" in matrix_jobs
    needs = gate["needs"]
    needs = [needs] if isinstance(needs, str) else list(needs)
    # Without always() a failed leg skips the gate, and a skipped required
    # check counts as passed.
    assert gate["if"] == "always()"
    assert set(matrix_jobs) - set(needs) == {"unit-latest-os"}, (matrix_jobs, needs)


@pytest.mark.parametrize(
    ("result", "passes"),
    [("success", True), ("failure", False), ("cancelled", False), ("skipped", False)],
)
def test_the_test_check_passes_only_when_every_unit_leg_passed(
    result: str, passes: bool
) -> None:
    (step,) = _workflows()["test.yml"]["jobs"]["test"]["steps"]
    env = [
        key
        for key, value in (step.get("env") or {}).items()
        if value == "${{ needs.unit.result }}"
    ]
    assert env, step
    assert "${{" not in step["run"], step["run"]
    done = subprocess.run(
        ["bash", "-eu", "-c", step["run"]],
        env={
            "PATH": os.environ["PATH"],
            **dict.fromkeys(env, result),
            **{
                key: "success"
                for key, value in step["env"].items()
                if value
                in (
                    "${{ needs.unit-complete.result }}",
                    "${{ needs.grading-matrix.result }}",
                    "${{ needs.grading-matrix-run-defaults.result }}",
                    "${{ needs.deterministic-integration.result }}",
                )
            },
        },
        check=False,
    )
    assert (done.returncode == 0) is passes, (result, done.returncode)


@pytest.mark.parametrize("completion", ["failure", "cancelled", "skipped", ""])
def test_required_check_rejects_partial_matrix_rerun(completion: str) -> None:
    """Guards fix 298d4b44: matrix success alone is insufficient.

    This injects the reported GitHub partial-rerun state, not a live service
    reproduction: unit says success while the success-only barrier did not.
    """
    (step,) = _workflows()["test.yml"]["jobs"]["test"]["steps"]
    context = {
        "${{ needs.unit.result }}": "success",
        "${{ needs.unit-complete.result }}": completion,
        "${{ needs.grading-matrix.result }}": "success",
        "${{ needs.grading-matrix-run-defaults.result }}": "success",
        "${{ needs.deterministic-integration.result }}": "success",
    }
    env = {key: context[value] for key, value in step["env"].items()}
    done = subprocess.run(
        ["bash", "-eu", "-c", step["run"]],
        env={"PATH": os.environ["PATH"], **env},
        check=False,
    )
    assert done.returncode != 0, (completion, done.returncode)


def test_matrix_completion_barrier_requires_all_legs_and_is_not_the_required_check() -> (
    None
):
    """Guards fix 298d4b44 without passing a skipped required check."""
    jobs = _workflows()["test.yml"]["jobs"]
    assert "unit-complete" in jobs
    barrier = jobs["unit-complete"]
    assert barrier["needs"] == ["unit"]
    assert barrier.get("if", "success()") == "success()"
    assert "strategy" not in barrier
    assert not barrier.get("continue-on-error", False)
    assert "unit-complete" in jobs["test"]["needs"]
    assert jobs["test"]["if"] == "always()"


def test_the_newest_os_leg_stays_out_of_the_release_call() -> None:
    """Guards PR #190 (review M2): public-release.yml calls test.yml, and its
    publish needs every job of the call, so the non-required ubuntu-latest
    leg would hold each release up to its time limit. A called workflow has
    the caller's name, so the leg runs only under test.yml's own."""
    workflows = _workflows()
    test_yml, release = workflows["test.yml"], workflows["public-release.yml"]
    callers = [
        job
        for job in release["jobs"].values()
        if str(job.get("uses", "")).endswith("/test.yml")
    ]
    assert callers, "public-release.yml no longer calls test.yml"
    assert test_yml["name"] == "test"
    assert release["name"] != "test"
    leg = test_yml["jobs"]["unit-latest-os"]
    assert leg["runs-on"] == "ubuntu-latest"
    assert leg["continue-on-error"] is True
    assert leg.get("if") == "github.workflow == 'test'", leg.get("if")
    # Every other job of test.yml still runs inside the release.
    others = {
        job_id: job.get("if")
        for job_id, job in test_yml["jobs"].items()
        if job_id != "unit-latest-os"
    }
    assert set(others.values()) <= {None, "always()"}, others


def test_the_newest_os_runs_each_quarter_in_its_own_job() -> None:
    """PR #446 timed out while running all four quarters on one runner."""
    job = _workflows()["test.yml"]["jobs"]["unit-latest-os"]
    assert job["strategy"]["matrix"] == {"shard": [1, 2, 3, 4]}
    assert job["strategy"]["fail-fast"] is False
    assert job["name"] == "unit (3.13, ubuntu-latest, ${{ matrix.shard }}/4)"
    steps = {step.get("name"): step for step in job["steps"]}
    assert steps["Test"]["env"]["BENCHFLOW_TEST_RELEASE_SCRATCH"] == (
        "${{ matrix.shard == 4 && '1' || '0' }}"
    )
    assert steps["Test"]["run"] == (
        "uv run python -m pytest tests/ -n auto --splits 4 --group ${{ matrix.shard }}"
    )
    assert steps["Ceiling checks, alone"]["if"] == "matrix.shard == 1"
