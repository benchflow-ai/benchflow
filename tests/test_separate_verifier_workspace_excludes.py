"""An already frozen workspace can itself be a declared artifact."""

import json
from pathlib import Path

import pytest

from benchflow.rollout._separate_verifier import build_transfer_payload
from benchflow.task.config import ArtifactConfig
from tests.test_separate_verifier import _agent_trial, _collect_empty_logs, _members


@pytest.mark.asyncio
@pytest.mark.parametrize("artifacts_only", [False, True])
async def test_workspace_excludes_are_applied_at_transfer(
    tmp_path: Path, artifacts_only: bool
) -> None:
    workspace = tmp_path / "box/app"
    workspace.mkdir(parents=True)
    (workspace / "executable").write_bytes(b"fixture")
    (workspace / "compile.sh").write_text("build\n")
    _, _, trial = await _agent_trial(
        tmp_path,
        artifacts=[ArtifactConfig(source=str(workspace), exclude=["executable"])],
    )
    frozen = trial / "evidence/workspace/executable"
    assert frozen.read_bytes() == b"fixture"
    archive = tmp_path / "payload.tar"
    result = build_transfer_payload(trial, archive, artifacts_only=artifacts_only)
    names = _members(archive)
    assert not any(n.endswith("/app/executable") for n in names)
    assert any(n.endswith("/app/compile.sh") for n in names)
    assert any(n.endswith("/app/src/answer.txt") for n in names)
    assert names["logs/artifacts/mode.txt"] == b"separate\n"
    assert frozen.read_bytes() == b"fixture"
    assert result["artifacts"][0]["left_out"] == [
        {"path": str(workspace / "executable"), "reason": "task_exclude"}
    ]


@pytest.mark.asyncio
async def test_directory_and_glob_exclusions_match_at_the_declared_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "box/app"
    # _agent_trial creates src, so set up a different directory here.
    out = root / "output"
    (out / "cache/nested").mkdir(parents=True)
    (out / "cache/nested/ignored.dat").write_text("ignore")
    (out / "answer.dat").write_text("keep")
    (out / "scratch.bin").write_text("ignore")
    (root / "scratch.bin").write_text("outside")
    _, _, trial = await _agent_trial(
        tmp_path,
        artifacts=[ArtifactConfig(source=str(out), exclude=["cache", "*.bin"])],
    )
    whole = tmp_path / "whole.tar"
    selected = tmp_path / "selected.tar"
    build_transfer_payload(trial, whole)
    build_transfer_payload(trial, selected, artifacts_only=True)
    for output in (whole, selected):
        names = _members(output)
        assert any(n.endswith("app/output/answer.dat") for n in names)
        assert not any(n.endswith("app/output/scratch.bin") for n in names)
        assert not any("app/output/cache" in n for n in names)
    assert any(n.endswith("app/scratch.bin") for n in _members(whole))
    assert not any(n.endswith("app/scratch.bin") for n in _members(selected))


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_explicit_in_workspace_include_remains_covered(
    tmp_path: Path, reverse: bool
) -> None:
    root = tmp_path / "box/app"
    files = root / "output"
    files.mkdir(parents=True)
    (files / "wanted.bin").write_text("include")
    (files / "other.bin").write_text("exclude")
    declarations = [
        ArtifactConfig(source=str(root), exclude=["output/*.bin"]),
        ArtifactConfig(source=str(files / "wanted.bin")),
    ]
    if reverse:
        declarations.reverse()
    _, _, trial = await _agent_trial(tmp_path, artifacts=declarations)
    archive = tmp_path / "payload.tar"
    build_transfer_payload(trial, archive, artifacts_only=True)
    names = _members(archive)
    assert sum(n.endswith("/app/output/wanted.bin") for n in names) == 1
    assert not any(n.endswith("/app/output/other.bin") for n in names)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pattern,kept", [(".*", True), ("?", True), (".", True), ("*.txt", False)]
)
async def test_single_file_filter_uses_basename(
    tmp_path: Path, pattern: str, kept: bool
) -> None:
    answer = tmp_path / "box/app/src/answer.txt"
    _, _, trial = await _agent_trial(
        tmp_path, artifacts=[ArtifactConfig(source=str(answer), exclude=[pattern])]
    )
    # Exercise the frozen evidence separately from the host-side collector.
    await _collect_empty_logs(trial)
    for only in (True, False):
        archive = tmp_path / "payload.tar"
        result = build_transfer_payload(trial, archive, artifacts_only=only)
        assert any(n.endswith("/src/answer.txt") for n in _members(archive)) is kept
        assert result["excluded"] == int(not kept)


@pytest.mark.asyncio
async def test_explicit_include_on_same_root_does_not_warn(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from benchflow.rollout._separate_verifier import _warn_left_out

    root = str(tmp_path / "box/app")
    _, _, trial = await _agent_trial(
        tmp_path, artifacts=[ArtifactConfig(source=root, exclude=["*.txt"]), root]
    )
    # Extra includes are declared to evidence capture, not collected twice.
    await _collect_empty_logs(trial)
    archive = tmp_path / "payload.tar"
    summary = build_transfer_payload(trial, archive)
    assert summary["artifacts"][0]["left_out"]
    assert "left_out" not in summary["artifacts"][1]
    assert summary["excluded"] == 0
    assert any(n.endswith("/src/answer.txt") for n in _members(archive))
    _warn_left_out(summary, [root])
    assert "--separate-verifier-include" not in caplog.text


@pytest.mark.asyncio
async def test_live_filter_differs_from_legacy_evidence(tmp_path: Path) -> None:
    from benchflow.task.verifier_sandbox import SeparateVerifierError

    root = str(tmp_path / "box/app")
    _, _, trial = await _agent_trial(tmp_path, artifacts=[root])
    path = trial / "evidence/manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["artifacts"][0].pop("exclude", None)
    path.write_text(json.dumps(manifest))
    payload = tmp_path / "payload.tar"
    build_transfer_payload(trial, payload, artifacts=[root])
    assert any(n.endswith("/src/answer.txt") for n in _members(payload))
    with pytest.raises(SeparateVerifierError, match="exclusions differ"):
        build_transfer_payload(
            trial,
            tmp_path / "other.tar",
            artifacts=[ArtifactConfig(source=root, exclude=["*.txt"])],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["missing", "subfolder"])
async def test_live_artifact_requires_the_frozen_source(
    tmp_path: Path, change: str
) -> None:
    from benchflow.task.verifier_sandbox import SeparateVerifierError

    root = tmp_path / "box/app"
    declaration = ArtifactConfig(source=str(root), exclude=["*.txt"])
    _, _, trial = await _agent_trial(tmp_path, artifacts=[declaration])
    path = trial / "evidence/manifest.json"
    data = json.loads(path.read_bytes())
    if change == "missing":
        data["artifacts"].clear()
    else:
        data["artifacts"][0]["source"] = str(root / "src")
    path.write_text(json.dumps(data))
    with pytest.raises(SeparateVerifierError, match="declaration"):
        build_transfer_payload(
            trial, tmp_path / "different.tar", artifacts=[declaration]
        )


@pytest.mark.asyncio
async def test_workspace_source_matches_pristine_resolution(tmp_path: Path) -> None:
    root = tmp_path / "box/app"
    config = ArtifactConfig(source=str(root / "src"), exclude=["*.tmp"])
    _, _, trial = await _agent_trial(tmp_path, artifacts=[config])
    link = str(root / "alias")
    payload = tmp_path / "payload.tar"
    build_transfer_payload(
        trial,
        payload,
        artifacts=[ArtifactConfig(source=link, exclude=["*.tmp"])],
        pristine={"workspace": str(root), "resolved": {link: config.source}},
    )
    assert any(n.endswith("/src/answer.txt") for n in _members(payload))
