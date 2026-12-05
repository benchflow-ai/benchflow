"""Strict oracle trials with private declared output (regression at e5d6aa3f1)."""

import json
import os
import stat
import subprocess

import pytest

from benchflow._utils.scoring import VERIFIER_INFRA, classify_verifier_error
from benchflow.sandbox.docker import DockerSandbox
from tests.exec_diet_fakes import docker_available
from tests.test_acc_run2_docker import BASE, _run, _scored, _task

pytestmark = [pytest.mark.deterministic, pytest.mark.verifier_runtime]


@pytest.mark.parametrize("answer", ["good", "bad", "refused"])
async def test_private_declared_answer(tmp_path, monkeypatch, answer):
    if not docker_available():
        pytest.skip("needs a Docker daemon")
    # An explicit Docker endpoint needs the daemon architecture for bfx.
    # Remote Docker normally learns it during its capacity check.
    architecture, security = subprocess.check_output(
        ["docker", "info", "--format", "{{.Architecture}} {{json .SecurityOptions}}"],
        text=True,
    ).split(maxsplit=1)
    monkeypatch.setattr(
        DockerSandbox, "_daemon_architecture", architecture, raising=False
    )
    task = _task(
        tmp_path,
        "private-artifact",
        dockerfile=BASE,
        solve=(
            'test "$(id -u)" -ne 0\numask 077\n'
            "chmod 700 /logs/artifacts\n"
            f"echo {answer} > /app/answer.json\n"
        ),
        test=(
            "#!/bin/sh\n"
            "if grep -qx good /app/answer.json; then echo 1; else echo 0; fi"
            " > /logs/verifier/reward.txt\n"
        ),
    )
    # A valid declaration whose destination exceeds the host filesystem's
    # component limit exercises an actual refused lookup in the collector.
    declaration = '"/app/answer.json"'
    if answer == "refused":
        long_name = "x" * (os.pathconf(tmp_path, "PC_NAME_MAX") + 1)
        declaration = f'{{source = "/app/answer.json", destination = "{long_name}"}}'
    cfg = task / "task.toml"
    cfg.write_text(
        f"artifacts = [{declaration}]\n"
        + cfg.read_text()
        .replace("[agent]", '[agent]\nuser = "agent"')
        .replace("[environment]", '[environment]\nnetwork_mode = "no-network"')
    )
    result = await _run(task, "oracle", integrity="strict")
    if answer == "refused":
        assert classify_verifier_error(result.verifier_error) == VERIFIER_INFRA
        assert result.rewards is None
        assert "artifact collection of /app/answer.json" in result.verifier_error
        assert "File name too long" in result.verifier_error
        return
    _scored(result, float(answer == "good"))
    folder = result.rollout_dir / "artifacts"
    payload = folder / "answer.json"
    assert payload.read_text().strip() == answer
    if "name=rootless" in json.loads(security):
        assert stat.S_IMODE(payload.stat().st_mode) == 0o600
    assert folder.stat().st_uid == os.getuid()
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    manifest = json.loads((result.rollout_dir / "artifacts-manifest.json").read_text())
    assert manifest["collections"][1]["status"] == "collected"
