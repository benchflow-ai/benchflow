"""A declared artifact is placed on Docker when the
controller's uid is not the sandbox user's.

The agent's turn hands the bind-mounted /logs/artifacts (the trial's own
artifacts/ folder) to the sandbox user, so the controller's rename of a staged
declared artifact into it failed with EACCES and the artifact was lost with the
container. Collection now hands the folder back to the host user first.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from benchflow.task.config import ArtifactConfig
from tests.test_artifacts_collection import LocalTransport, _collect, _layout


class _MountedSandbox(LocalTransport):
    """Docker's hook in miniature: the in-container chown of the mount point
    makes the host folder the controller's again."""

    is_mounted = True

    def __init__(self, host_folder: Path) -> None:
        super().__init__()
        self.host_folder = host_folder
        self.handed_back: list[tuple[str, bool]] = []

    async def _chown_to_host_user(
        self, path: str, recursive: bool = False, service: str = "main"
    ) -> None:
        self.handed_back.append((path, recursive))
        self.host_folder.chmod(0o755)


def _sandbox_owned(folder: Path) -> None:
    """As the agent's turn leaves it: not writable by this (controller) uid."""
    folder.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)


needs_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="root writes the folder whatever its mode"
)


@needs_permissions
@pytest.mark.asyncio
async def test_a_declared_artifact_lands_in_a_mounted_folder_the_agent_held(
    tmp_path: Path,
) -> None:
    logs, workspace, trial = _layout(tmp_path)
    (workspace / "out").mkdir()
    (workspace / "out" / "answer.txt").write_text("hello\n")
    host_folder = trial / "artifacts"
    _sandbox_owned(host_folder)
    env = _MountedSandbox(host_folder)
    try:
        manifest = await _collect(
            env,
            logs,
            workspace,
            trial,
            artifacts=[
                ArtifactConfig(source=str(workspace / "out"), destination="out")
            ],
            mounted=True,
        )
    finally:
        host_folder.chmod(0o755)

    assert env.handed_back == [(str(logs), False)], "only the folder, not its files"
    assert (host_folder / "out" / "answer.txt").read_text() == "hello\n"
    declared = [c for c in manifest["collections"] if c["kind"] == "declared"]
    assert [c["status"] for c in declared] == ["collected"], declared


@pytest.mark.asyncio
async def test_nothing_changes_owner_without_a_declared_artifact(
    tmp_path: Path,
) -> None:
    logs, workspace, trial = _layout(tmp_path)
    env = _MountedSandbox(trial / "artifacts")
    await _collect(env, logs, workspace, trial, mounted=True)
    assert env.handed_back == []


@pytest.mark.asyncio
async def test_a_downloaded_logs_folder_is_never_handed_back(tmp_path: Path) -> None:
    """Daytona and the other downloading sandboxes copy files out as the
    controller; nothing in the sandbox changes owner."""
    logs, workspace, trial = _layout(tmp_path)
    (workspace / "report.txt").write_text("r\n")
    env = _MountedSandbox(trial / "artifacts")
    await _collect(env, logs, workspace, trial, artifacts=["report.txt"], mounted=False)
    assert env.handed_back == []
    assert (trial / "artifacts" / "report.txt").read_text() == "r\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [(0, 0), (12345, 12346)])
async def test_handoff_uses_the_host_owner_seen_by_the_container(owner):
    """At e5d6aa3f1 the controller's numeric uid meant a subordinate uid on rootless Docker."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from benchflow.sandbox.docker import DockerSandbox
    from benchflow.sandbox.protocol import ExecResult

    sandbox = SimpleNamespace(
        _services_are_kept=False,
        _host_owner_in_sandbox=owner,
        exec=AsyncMock(return_value=ExecResult(0, "", "")),
    )
    await DockerSandbox._chown_to_host_user(sandbox, "/logs/artifacts")
    assert sandbox.exec.await_args.args == (
        f"chown {owner[0]}:{owner[1]} /logs/artifacts",
    )


@pytest.mark.asyncio
async def test_destination_access_error_is_a_transfer_failure(tmp_path, monkeypatch):
    """A controller lookup error at e5d6aa3f1 blamed a declared source for being a link."""
    from benchflow._utils.reachable_write import ReachablePath

    logs, workspace, trial = _layout(tmp_path)
    (workspace / "answer.txt").write_text("good")
    exists = ReachablePath.exists

    def denied(path):
        if path.name == "answer.txt":
            raise PermissionError(13, "cannot inspect destination")
        return exists(path)

    monkeypatch.setattr(ReachablePath, "exists", denied)
    manifest = await _collect(
        LocalTransport(), logs, workspace, trial, artifacts=["answer.txt"]
    )
    _, record = manifest["collections"]
    assert record["status"] == "error"
    assert "cannot inspect destination" in record["reason"]
    assert "cause" not in record


@pytest.mark.asyncio
@pytest.mark.parametrize("remapped", [True, False])
async def test_private_logs_without_declarations_are_handed_to_separate_verifier(
    tmp_path,
    remapped,
):
    """Guard #480: private logs need a handoff on either kind of bind mount."""
    logs, workspace, trial = _layout(tmp_path)
    env = _MountedSandbox(trial / "artifacts")
    env.private_artifact_copies = remapped
    await _collect(env, logs, workspace, trial, mounted=True, transfer_to_verifier=True)
    assert env.handed_back == [(str(logs), True)]


@pytest.mark.parametrize(
    ("mode", "group", "kernel_allows", "refused"),
    [
        (0o640, 20, True, False),  # Supplementary controller group can read.
        (0o604, 20, False, True),  # Group class wins over other-read.
        (0o600, 30, True, False),  # A named ACL can admit the controller.
        (0o600, 30, False, True),  # Writer's private leaf on either kind of mount.
    ],
)
def test_foreign_artifact_uses_the_controllers_effective_access(
    mode, group, kernel_allows, refused
):
    """Guard #475 against attributing a readable group or ACL-protected file to the solver."""
    from unittest.mock import Mock

    from benchflow.rollout._artifacts import _check_inventory_mode, _UnreadableOutput

    info = os.stat_result((stat.S_IFREG | mode, 1, 1, 1, 101, group, 0, 0, 0, 0))
    path = Mock()
    path.permits_inventory.return_value = kernel_allows
    if refused:
        with pytest.raises(_UnreadableOutput):
            _check_inventory_mode(path, "note", info, 100, {10, 20})
    else:
        _check_inventory_mode(path, "note", info, 100, {10, 20})
