"""Shared and separate verifiers when the task user keeps its outputs private.

Guards the rootless handoff added in #460. The task user writes its declared
answer and a note under /logs/artifacts with
umask 077. On rootless Docker those files belong to a subordinate uid on the
host. A good answer scores 1 and a bad one 0 in both verifier modes; a
collection the host cannot finish leaves the trial unscored, never 0.
"""

import json
import os

import pytest

from benchflow._utils.scoring import VERIFIER_INFRA, classify_verifier_error
from benchflow.evaluation import RetryConfig
from benchflow.sandbox.docker import DockerSandbox
from tests.exec_diet_fakes import docker_available
from tests.test_acc_run2_docker import BASE, _run, _scored, _task

pytestmark = [pytest.mark.deterministic, pytest.mark.verifier_runtime]


@pytest.mark.parametrize(
    ("mode", "answer"),
    [
        (mode, answer)
        for mode in ("shared", "separate")
        for answer in ("good", "bad", "refused")
    ]
    + [("separate", "clash")],
)
async def test_private_outputs(tmp_path, monkeypatch, mode, answer):
    if not docker_available():
        pytest.skip("needs a Docker daemon")
    task = _task(
        tmp_path,
        f"private-{mode}",
        dockerfile=BASE,
        solve=(
            'test "$(id -u)" -ne 0\numask 077\n'
            "chmod 700 /logs/artifacts\n"
            "mkdir /logs/artifacts/notes\n"
            "echo kept > /logs/artifacts/notes/run.txt\n"
            f"echo {answer} > /app/answer.json\n"
            + (
                "echo duplicate > /logs/artifacts/answer.json\n"
                if answer == "clash"
                else ""
            )
        ),
        test=(
            "#!/bin/sh\numask 077\n"
            "if grep -qx good /app/answer.json; then echo 1; else echo 0; fi"
            " > /logs/verifier/reward.txt\n"
        ),
    )
    declaration = '"/app/answer.json"'
    if answer == "refused" and mode == "separate":
        # A destination past the host filesystem's name limit: the host
        # cannot store the collected answer, whatever the solution wrote.
        long_name = "x" * (os.pathconf(tmp_path, "PC_NAME_MAX") + 1)
        declaration = f'{{source = "/app/answer.json", destination = "{long_name}"}}'
    verifier = (
        '[verifier]\nsandbox_mode = "separate"' if mode == "separate" else "[verifier]"
    )
    cfg = task / "task.toml"
    cfg.write_text(
        f"artifacts = [{declaration}]\n"
        + cfg.read_text()
        .replace("[verifier]", verifier)
        .replace("[agent]", '[agent]\nuser = "agent"')
        .replace("[environment]", '[environment]\nnetwork_mode = "no-network"')
    )
    if answer == "refused" and mode == "shared":
        # Shared mode reads the answer in place. Fail its controller-side
        # test staging to exercise a trial whose verifier never graded.
        upload = DockerSandbox.upload_dir

        async def upload_dir(sandbox, source_dir, target_dir, **kwargs):
            if source_dir == task / "tests":
                raise PermissionError("controller could not stage verifier tests")
            return await upload(sandbox, source_dir, target_dir, **kwargs)

        monkeypatch.setattr(DockerSandbox, "upload_dir", upload_dir)
    result = await _run(task, "oracle")
    record_path = result.rollout_dir / "verifier-sandbox" / "verifier-sandbox.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else None
    saved = json.loads((result.rollout_dir / "result.json").read_text())
    provenance = json.loads(
        (result.rollout_dir / "integrity" / "reward_provenance.json").read_text()
    )
    if answer in {"clash", "refused"}:
        assert provenance["reward_file"] is None
        assert provenance["reward_source"] == "None"
    if answer == "clash":
        assert saved["rewards"] is result.rewards is None
        assert saved["verifier_status"] == "no_usable_reward"
        assert record["status"] == "refused"
        assert not RetryConfig().should_retry_verifier_error(result.verifier_error)
        assert "already exists" in result.verifier_error
        assert not (result.rollout_dir / "verifier" / "reward.txt").exists()
        return
    if answer == "refused":
        assert saved["rewards"] is result.rewards is None
        assert saved["verifier_status"] == "infra_refused"
        assert classify_verifier_error(result.verifier_error) == VERIFIER_INFRA
        if mode == "separate":
            assert "verifier-sandbox/verifier-sandbox.json" in result.verifier_error
            assert "File name too long" in result.verifier_error
            assert record["status"] == "transfer_failed"
            assert RetryConfig().should_retry_verifier_error(result.verifier_error)
        else:
            assert "controller could not stage verifier tests" in result.verifier_error
        return
    assert saved["verifier_status"] is None
    assert (result.rollout_dir / "verifier" / "reward.txt").read_text().strip() == str(
        int(answer == "good")
    )
    _scored(result, float(answer == "good"))
    if mode == "separate":
        assert record["status"] == "complete"
    notes = result.rollout_dir / "artifacts" / "notes" / "run.txt"
    assert notes.read_text() == "kept\n"


SOLVES = {
    # The declared artifact left as a symlink: the clean control had no link.
    "symlink": "echo good > /tmp/real\nln -s /tmp/real /app/answer.json\n",
    # A good answer plus a note the agent made unreadable to everyone.
    "unreadable": "echo good > /app/answer.json\necho x > /logs/artifacts/locked\nchmod 000 /logs/artifacts/locked\n",
    "root_locked": "echo good > /app/answer.json\necho x > /logs/artifacts/n\nchmod 000 /logs/artifacts\n",
    "subdir_locked": "echo good > /app/answer.json\nmkdir /logs/artifacts/d\necho x > /logs/artifacts/d/f\nchmod 000 /logs/artifacts/d\n",
    "foreign_private": "echo good > /app/answer.json\necho note > /logs/artifacts/note\n",
    "foreign_readable": "echo good > /app/answer.json\necho note > /logs/artifacts/note\nchmod 644 /logs/artifacts/note\n",
    "rootful_private": "echo good > /app/answer.json\necho note > /logs/artifacts/note\n",
    # A good answer; the task verifier keeps a private folder (see TESTS).
    "verifier_private_dir": "echo good > /app/answer.json\n",
    # Plain good answer, as a control.
    "good": "echo good > /app/answer.json\n",
}
GRADE = "if grep -qx good /app/answer.json; then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n"
TESTS = {
    "verifier_private_dir": GRADE
    + "mkdir -m 700 /logs/verifier/priv\necho x > /logs/verifier/priv/f\nchown -R 65534:65534 /logs/verifier/priv\n",
}


@pytest.mark.parametrize("case", sorted(SOLVES))
async def test_output_custody(tmp_path, case, monkeypatch):
    """Guard #475: distinguish an unreadable agent file from private verifier output on rootless Docker."""
    if not docker_available():
        pytest.skip("needs a Docker daemon")
    import subprocess

    rootless = "rootless" in subprocess.check_output(
        ["docker", "info", "--format", "{{json .SecurityOptions}}"], text=True
    )
    if case == "rootful_private":
        if os.geteuid() == 0:
            pytest.skip("needs a controller subject to file permissions")
        if rootless:
            # Exercise Docker's unremapped collection branch on the lane daemon.
            monkeypatch.setattr(
                DockerSandbox, "private_artifact_copies", property(lambda self: False)
            )
    elif not rootless and case not in {
        "unreadable",
        "root_locked",
        "subdir_locked",
        "symlink",
    }:
        pytest.skip("requires a rootless Docker daemon")
    if case in {"foreign_private", "foreign_readable"}:
        # Model the two ownership states from the audit re-check deterministically.
        # Only the mount root is handed back. The leaf retains the writer's UID.
        chown = DockerSandbox._chown_to_host_user

        async def hand_back_root(sandbox, path, recursive=False, service="main"):
            await chown(
                sandbox,
                path,
                recursive=recursive and path != "/logs/artifacts",
                service=service,
            )

        monkeypatch.setattr(DockerSandbox, "_chown_to_host_user", hand_back_root)
    task = _task(
        tmp_path,
        f"probe-{case}".replace("_", "-"),
        dockerfile=BASE,
        solve='test "$(id -u)" -ne 0\numask 077\n' + SOLVES[case],
        test="#!/bin/sh\n" + TESTS.get(case, GRADE),
    )
    cfg = task / "task.toml"
    cfg.write_text(
        'artifacts = ["/app/answer.json"]\n'
        + cfg.read_text()
        .replace("[verifier]", '[verifier]\nsandbox_mode = "separate"')
        .replace("[agent]", '[agent]\nuser = "agent"')
        .replace("[environment]", '[environment]\nnetwork_mode = "no-network"')
    )
    result = await _run(task, "oracle")
    expected = {
        "good": None,
        "foreign_private": "no_usable_reward",
        "foreign_readable": None,
        "root_locked": "no_usable_reward",
        "subdir_locked": "no_usable_reward",
        "rootful_private": None,
        "symlink": "no_usable_reward",
        "unreadable": "no_usable_reward",
        "verifier_private_dir": "infra_refused",
    }[case]
    saved = json.loads((result.rollout_dir / "result.json").read_text())
    assert saved["verifier_status"] == expected, result.verifier_error
    assert result.rewards == ({"reward": 1.0} if expected is None else None)
    if expected == "no_usable_reward":
        from benchflow._utils.scoring import verifier_ending_is_final

        assert verifier_ending_is_final(
            result.verifier_error, saved["verifier_error_category"]
        )

    assert RetryConfig().should_retry_verifier_error(result.verifier_error) == (
        expected == "infra_refused"
    )
