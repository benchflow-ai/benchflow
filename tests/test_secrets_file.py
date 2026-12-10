"""File-only credential regressions against base e5d6aa3f1."""

import os
from functools import partial
from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchflow.cli.main import app


@pytest.fixture
def private_file(tmp_path, monkeypatch):
    from benchflow._utils import staged_secrets

    monkeypatch.setattr(staged_secrets, "_RUN", staged_secrets.StagedSecrets())
    tmp_path.chmod(0o700)
    path = tmp_path / "secrets"
    path.write_text("DEEPSEEK_API_KEY=synthetic-credential-value\n")
    path.chmod(0o600)
    return path


@pytest.mark.parametrize("command", [("run",), ("eval", "run"), ("branch",)])
@pytest.mark.parametrize("bad", ["file", "directory", "symlink", "fifo"])
def test_cli_refuses_unsafe_file(private_file, command, bad):
    path = private_file
    if bad == "file":
        path.chmod(0o640)
    elif bad == "directory":
        path.parent.chmod(0o750)
    elif bad == "symlink":
        path = path.with_name("link")
        path.symlink_to(private_file)
    else:
        path = path.with_name("fifo")
        os.mkfifo(path, 0o600)
    args = [*command, "--secrets-file", str(path)]
    if command == ("run",):
        args.append(str(path.parent))
    result = CliRunner().invoke(app, args, env={"COLUMNS": "150"})
    assert result.exit_code != 0
    assert "needs a regular file" in result.output


def test_daemon_refused(private_file, monkeypatch):
    monkeypatch.setenv("BENCHFLOW_DAEMON", "auto")
    monkeypatch.setenv("BENCHFLOW_SECRETS_FILE", str(private_file))
    result = CliRunner().invoke(app, ["eval", "run"], env={"COLUMNS": "150"})
    assert result.exit_code != 0
    assert "cannot be used with" in result.output
    assert "BENCHFLOW_DAEMON" in result.output


def test_source_resolves_and_masks_without_environment(private_file, monkeypatch):
    from benchflow._secrets_file import secrets_file
    from benchflow._utils import staged_secrets
    from benchflow.agents.env import inherit_agent_auth_env

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("BENCHFLOW_DOTENV_PATH", str(Path("/nonexistent/.env")))
    with private_file.open("a") as file:
        file.write("ORDINARY_NAME=another-synthetic-value\n")
    with secrets_file(private_file), staged_secrets.trial_registry():
        env = inherit_agent_auth_env("openhands", "deepseek/deepseek-chat")
        assert env["DEEPSEEK_API_KEY"] == "synthetic-credential-value"
        assert "DEEPSEEK_API_KEY" not in os.environ
        assert (
            staged_secrets.mask("another-synthetic-value") == "[masked:ORDINARY_NAME]"
        )
    assert "DEEPSEEK_API_KEY" not in inherit_agent_auth_env(
        "openhands", "deepseek/deepseek-chat"
    )


@pytest.mark.parametrize("route", ["direct", "sandbox-proxy"])
def test_staging_requires_opt_in(private_file, route):
    from benchflow._secrets_file import secrets_file
    from benchflow.agents import operator_credentials as oc
    from benchflow.task.plan_validation import validate_task_plan

    task = private_file.parent / "task"
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text(
        'version = "1.0"\n[environment]\ndocker_image = "python:3.12-slim"\n'
    )
    (task / "instruction.md").write_text("Say hello.\n")
    (task / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    target = partial(
        validate_task_plan,
        task,
        agent="openhands" if route == "sandbox-proxy" else "claude-agent-acp",
        model="deepseek/deepseek-chat",
        sandbox="daytona" if route == "sandbox-proxy" else "docker",
        agent_env={
            "ANTHROPIC_BASE_URL": "http://localhost:8",
            "ANTHROPIC_AUTH_TOKEN": "synthetic-credential-value",
        }
        if route == "direct"
        else None,
    )
    with secrets_file(private_file):
        with pytest.raises(oc.SecretsFileStagingRefused, match=oc.TASK_PROCESSES_FLAG):
            target()
        target(allow_task_processes_with_credentials=True)


def test_file_cannot_be_reexported_through_dotenv(private_file, monkeypatch):
    from benchflow._dotenv import load_dotenv_env
    from benchflow._secrets_file import secrets_file
    from benchflow.cli._shared import _apply_dotenv_to_process_env

    monkeypatch.setenv("BENCHFLOW_DOTENV_PATH", str(private_file))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with secrets_file(private_file):
        _apply_dotenv_to_process_env()
        assert "DEEPSEEK_API_KEY" not in os.environ
        assert "DEEPSEEK_API_KEY" not in load_dotenv_env()


@pytest.mark.asyncio
async def test_cancelled_host_proxy_start_removes_private_config(
    private_file, monkeypatch
):
    import asyncio
    import subprocess
    import sys

    from benchflow._secrets_file import secrets_file
    from benchflow.providers import litellm_runtime as runtime
    from benchflow.providers.litellm_config import resolve_litellm_route

    polling = asyncio.Event()
    children = []

    async def executable(*_args, **_kwargs):
        return sys.executable

    def launch(**kwargs):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        children.append(child)
        assert kwargs["private"]
        runtime._write_private_file(
            kwargs["runtime_dir"] / "config.yaml", kwargs["config_text"]
        )
        return child, {}

    async def wait(_runner):
        polling.set()
        await asyncio.Future()

    monkeypatch.setattr(runtime, "_host_litellm_for", executable)
    monkeypatch.setattr(runtime, "_launch_host_proxy", launch)
    monkeypatch.setattr(runtime, "_poll_host_health", wait)
    monkeypatch.setattr(runtime, "host_proxy_ahead", lambda: False)
    env = {"DEEPSEEK_API_KEY": "synthetic-credential-value"}
    route = resolve_litellm_route("deepseek/deepseek-chat", env)
    with secrets_file(private_file):
        task = asyncio.create_task(
            runtime._start_host_litellm(
                route=route,
                master_key="synthetic-master-key",
                agent_env=env,
                environment="local",
                session_id="canary",
                agent_name="openhands",
            )
        )
        await asyncio.wait_for(polling.wait(), 5)
        (folder,) = private_file.parent.glob("bf-proxy-*")
        assert (folder / "config.yaml").stat().st_mode & 0o777 == 0o600
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert children[0].poll() is not None
    assert not folder.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [True, False])
async def test_docker_relay_uses_verified_image_id(tmp_path, monkeypatch, verified):
    from types import SimpleNamespace
    from typing import cast
    from unittest.mock import AsyncMock

    from benchflow.providers._docker_proxy_forwarder import DockerProxyForwarder
    from benchflow.sandbox import _metadata_helper
    from benchflow.sandbox.docker import DockerSandbox

    selected = "sha256:" + "a" * 64
    task_image = "sha256:" + "b" * 64
    images = {
        "python:3.12-slim": task_image,
        selected: selected if verified else task_image,
    }
    launched = []

    async def docker(args, *, timeout):
        if args[0] == "inspect":
            stdout = "trial_bridge"
        elif args[:2] == ["image", "inspect"]:
            image_id = images[args[-1]]
            stdout = f"{image_id}\tmetadata\t{_metadata_helper.HELPER_RECIPE}"
        elif args[0] == "run":
            pull = args.index("--pull")
            assert args[pull + 1] == "never"
            launched.append(images[args[pull + 2]])
            stdout = "relay-id"
        else:
            assert args[0] == "logs"
            stdout = "12345"
        return SimpleNamespace(return_code=0, stdout=stdout)

    monkeypatch.setattr(
        _metadata_helper, "ensure_image", AsyncMock(return_value=selected)
    )
    sandbox = SimpleNamespace(
        _main_container_id=AsyncMock(return_value="main-id"),
        _remote_daemon=False,
        _helper_docker=docker,
        _helper_daemon=lambda: "local-test-daemon",
    )
    forwarder = DockerProxyForwarder(
        cast(DockerSandbox, sandbox), tmp_path / "proxy.sock"
    )

    if verified:
        assert await forwarder.start() == "http://127.0.0.1:12345"
        assert launched == [selected]
    else:
        with pytest.raises(RuntimeError, match="verified proxy forwarder image"):
            await forwarder.start()
        assert not launched
