"""Regression coverage for private task checkouts on the verifier handoff from #475."""

import os
import stat
import subprocess

import pytest

from benchflow._utils.task_authoring import task_digest
from benchflow.rollout._separate_verifier import _stage_context
from benchflow.task.config import TaskConfig
from benchflow.task.staging import stage_environment
from benchflow.task.verifier_sandbox import plan_verifier_image
from tests.exec_diet_fakes import docker_available
from tests.test_acc_run2_docker import BASE, _run, _scored, _task

pytestmark = [pytest.mark.deterministic, pytest.mark.verifier_runtime]


@pytest.mark.parametrize("tracked", [False, True])
def test_same_digest_has_same_build_contexts(tmp_path, tracked):
    """Compare the complete staged context under two checkout and build masks."""
    repo = tmp_path / "repo"
    task = repo / "tasks" / "nested"
    modes = []
    digests = []
    for mask in (0o022, 0o077):
        old = os.umask(mask)
        try:
            for name in ("environment", "tests"):
                context = task / name
                (context / "src").mkdir(exist_ok=True, parents=True)
                (context / "Dockerfile").write_text("FROM scratch\n")
                script = context / "src" / "run"
                script.write_text("#!/bin/sh\n")
                script.chmod(0o777 & ~mask)
                data = context / "src" / "message"
                data.write_text("42\n")
                for path in (context, context / "src", context / "Dockerfile", data):
                    path.chmod((0o777 if path.is_dir() else 0o666) & ~mask)
            if tracked and mask == 0o022:
                subprocess.run(["git", "init", "-q", str(repo)], check=True)
                subprocess.run(["git", "-C", str(repo), "add", "tasks"], check=True)
            if tracked and mask == 0o077:
                for name in ("environment", "tests"):
                    (task / name / "src" / "run").chmod(0o600)
                    (task / name / "src" / "message").chmod(0o700)
            digests.append(task_digest(task))
            verifier = _stage_context(
                tmp_path / "trial", task.name, plan_verifier_image(TaskConfig(), task)
            )
            for source in (task, verifier):
                staged = stage_environment(source / "environment")
                try:
                    root = staged.environment_dir
                    modes.append(
                        {
                            path.relative_to(root).as_posix(): stat.S_IMODE(
                                path.stat().st_mode
                            )
                            for path in (root, *root.rglob("*"))
                        }
                    )
                finally:
                    staged.remove()
        finally:
            os.umask(old)
    assert digests[0] == digests[1]
    expected = {
        ".": 0o755,
        "Dockerfile": 0o644,
        "src": 0o755,
        "src/message": 0o644,
        "src/run": 0o755,
    }
    assert modes == [expected] * 4


@pytest.mark.parametrize("separate", [False, True], ids=["shared", "separate"])
@pytest.mark.parametrize("mask", [0o022, 0o077], ids=["022", "077"])
async def test_nonroot_build_inputs_and_artifact(tmp_path, separate, mask):
    """Both image users read checked-in inputs; the verifier reads a nested answer."""
    if not docker_available():
        pytest.skip("needs Docker")
    build = (
        BASE
        + """
RUN useradd -m grader
COPY input /opt/input
USER grader
RUN test "$(stat -c %a /opt/input)" = 755 && test "$(stat -c %a /opt/input/value)" = 644 && grep -qx 42 /opt/input/value
USER root
"""
    )
    solve = """
test "$(id -u)" != 0
umask 077
mkdir -p /app/generated/src
cat /opt/input/value > /app/generated/src/answer
test "$(stat -c %a /app/generated)" = 700
test "$(stat -c %a /app/generated/src/answer)" = 600
"""
    user = "grader" if separate else "agent"
    test = f"""#!/bin/sh
set -eu
runuser -u {user} -- sh -ec '
test "$(id -u)" != 0
grep -qx 42 /opt/input/value
grep -qx 42 /tests/input/value
grep -qx 42 /app/generated/src/answer
test "$(stat -c %a /app/generated/src/answer)" = {644 if separate else 600}
test "$(stat -c %a /app/generated/src)" = {755 if separate else 700}
'
echo 1 > /logs/verifier/reward.txt
"""
    task = _task(tmp_path, "build-modes", dockerfile=build, solve=solve, test=test)
    (task / "tests" / "Dockerfile").write_text(build + "COPY . /tests/\n")
    cfg = task / "task.toml"
    mode = "separate" if separate else "shared"
    cfg.write_text(
        'artifacts = ["/app/generated"]\n'
        + cfg.read_text()
        .replace("[agent]", '[agent]\nuser = "agent"')
        .replace("[verifier]", f'[verifier]\nuser = "root"\nsandbox_mode = "{mode}"')
        .replace("[environment]", '[environment]\nnetwork_mode = "no-network"')
    )
    old = os.umask(mask)
    try:
        for name in ("environment", "tests"):
            folder = task / name / "input"
            folder.mkdir()
            (folder / "value").write_text("42\n")
        result = await _run(task, "oracle")
    finally:
        os.umask(old)
    _scored(result, 1.0)
    assert stat.S_IMODE((task / "tests/input/value").stat().st_mode) == (0o666 & ~mask)


@pytest.mark.parametrize("failure", ["refused", "missing", "timeout"])
def test_git_failure_uses_local_modes(tmp_path, monkeypatch, caplog, failure):
    """Guard #479 when the controller cannot read the task's Git index."""
    from benchflow.task import build_modes

    monkeypatch.setattr(build_modes, "_warned_git_failures", set(), raising=False)
    task = tmp_path / "task"
    (tmp_path / ".git").mkdir()
    env = task / "environment"
    env.mkdir(parents=True)
    for name, mode in (("data", 0o600), ("script", 0o700)):
        (env / name).write_text(name)
        (env / name).chmod(mode)

    def fail(command, **kwargs):
        if failure == "refused":
            raise subprocess.CalledProcessError(
                128, command, stderr=b"fatal: dubious ownership"
            )
        if failure == "missing":
            raise FileNotFoundError("git")
        assert 0 < kwargs["timeout"] <= 10
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fail)
    for _ in range(2):
        stage = stage_environment(env)
        try:
            assert (
                stat.S_IMODE((stage.environment_dir / "data").stat().st_mode) == 0o644
            )
            assert (
                stat.S_IMODE((stage.environment_dir / "script").stat().st_mode) == 0o755
            )
        finally:
            stage.remove()
    messages = [
        r.getMessage() for r in caplog.records if "executable bits" in r.getMessage()
    ]
    assert len(messages) == 1
    reason = {"refused": "128", "missing": "FileNotFoundError", "timeout": "timed out"}[
        failure
    ]
    assert reason in messages[0]
