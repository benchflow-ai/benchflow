"""The names in the verifier's outputs folder are read back only when they
are what root's test.sh left there (#1264).

The close before test.sh makes ``/logs/verifier`` root's, 0755, and sweeps
out other users' names and hard-linked files. A test.sh may open the folder
while it runs (for a tool of another user's) and close it before it exits; a
process of another uid alive in that window (the agent's own, in integrity
audit and off) could then leave a name there that BenchFlow read as test.sh's
output: a file of its own, a hard link to a file it may write, a top-level
link (root's download follows it), or a root reward file left writable by
others, rewritten or renamed over. Before the download, and before the copy
of a mounted folder at test.sh's exit, root now lists the names directly in
the folder (bfx, depth 1, no link followed) and holds the outputs
(``VerifierOutputsHeldError``, as for a folder not root's) on any of these,
or when the listing is not complete.

Guards the fix from PR #1266 for #1264 against the read-back that looked at
the folder's path alone.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from benchflow.task.paths import RolloutPaths, SandboxPaths
from benchflow.task.verifier_core import (
    _OUTPUTS_HELD,
    Verifier,
    VerifierOutputsHeldError,
)
from tests.exec_diet_fakes import docker_available

FOLDER = "/logs/verifier"
#: Root's honest outputs: a reward, a log, and its own subfolder.
HONEST = {
    "reward.txt": {"type": "file", "uid": 0, "mode": 0o644, "nlink": 1},
    "test-stdout.txt": {"type": "file", "uid": 0, "mode": 0o644, "nlink": 1},
    "logs": {"type": "dir", "uid": 0, "mode": 0o755, "nlink": 2},
}


class FakeBfx:
    """bfx's ``scan`` as read-back asks it: each component of ``paths``
    (root's 0755 folders), and the folder's own names for a depth-1 walk,
    the folder marked ``listing`` once every name was read."""

    def __init__(self, names, *, listing=True, errors=(), raises=None, gone=False):
        self.names = names
        self.listing = listing
        self.gone = gone
        self.errors = list(errors)
        self.raises = raises
        self.requests: list[dict] = []

    async def __call__(self, cmd, args=None, *, timeout_sec=None):
        assert cmd == "scan", cmd
        args = dict(args or {})
        self.requests.append(args)
        if self.raises is not None:
            raise self.raises
        entries: list[dict] = []
        for path in args.get("paths") or ():
            parts = [p for p in path.split("/") if p]
            for i in range(len(parts) + 1):
                at = "/" + "/".join(parts[:i])
                if self.gone and at == FOLDER:
                    entries.append({"path": at, "exists": False})
                    break
                entries.append(
                    {
                        "path": at,
                        "type": "dir",
                        "uid": 0,
                        "mode": 0o755,
                        "nlink": 2,
                        "exists": True,
                    }
                )
        for walk in args.get("walks") or ():
            assert walk == {"root": FOLDER, "depth": 1}, walk
            if self.gone:
                continue
            folder = next(e for e in entries if e["path"] == FOLDER)
            if self.listing:
                folder["listing"] = True
            for name, facts in self.names.items():
                if isinstance(name, bytes):
                    # Not UTF-8: bfx gives the path as base64 bytes.
                    raw = FOLDER.encode() + b"/" + name
                    at = {"path_b64": base64.b64encode(raw).decode()}
                else:
                    at = {"path": f"{FOLDER}/{name}"}
                entries.append({**at, "exists": True, **facts})
        return {"entries": entries, "errors": self.errors}


def _verifier(tmp_path: Path, bfx: FakeBfx, *, alive: bool = True) -> Verifier:
    rollout_paths = RolloutPaths(tmp_path)
    rollout_paths.mkdir()
    task = MagicMock()
    task.config.verifier.user = "root"
    sandbox = SimpleNamespace(
        bfx_call=bfx,
        bfx_delivery="bind",
        is_mounted=False,
        exec=AsyncMock(
            return_value=SimpleNamespace(return_code=0, stdout="", stderr="")
        ),
        download_dir=AsyncMock(),
        download_file=AsyncMock(),
    )
    verifier = Verifier(task=task, rollout_paths=rollout_paths, sandbox=sandbox)
    verifier.agent_processes_alive = alive
    return verifier


def _with(name: str, **facts) -> dict:
    return {
        **HONEST,
        name: {"type": "file", "uid": 0, "mode": 0o644, "nlink": 1, **facts},
    }


#: name: (the names in the folder at test.sh's exit, what the refusal says)
SHAPES = {
    # A file of another user's (the Docker row of #1264).
    "own file": (_with("reward.txt", uid=1000), "reward.txt is owned by uid 1000"),
    # A hard link to a file another user may write.
    "hard link": (_with("reward.txt", nlink=2), "reward.txt has 2 links"),
    # A top-level link: root's download follows it (the Daytona row).
    "link": (
        _with("reward.txt", type="link", uid=1000, mode=0o777, link="/etc/secret"),
        "reward.txt is a link",
    ),
    # Another user's link that is no reward: root's download follows it too.
    "other link": (
        _with("latest", type="link", uid=1000, mode=0o777, link="/etc/secret"),
        "latest is a link",
    ),
    # A reward that is a link, root's own too: a reward is a file.
    "root's reward link": (
        _with("reward.json", type="link", mode=0o777, link="out.json"),
        "reward.json is a link",
    ),
    # Another user's name that is no reward: ctrf.json, a log.
    "other name": (_with("ctrf.json", uid=1000), "ctrf.json is owned by uid 1000"),
    # Root's reward file, left 0666: anyone may rewrite it, or rename a
    # root 0666 file whose content it chose over it.
    "writable reward": (
        _with("reward.txt", mode=0o666),
        "reward.txt is writable by group or others (666)",
    ),
    "group reward": (
        _with("reward.json", mode=0o620),
        "reward.json is writable by group or others (620)",
    ),
    "others' reward": (
        _with("reward.json", mode=0o602),
        "reward.json is writable by group or others (602)",
    ),
}


@pytest.mark.parametrize("shape", list(SHAPES))
async def test_each_name_another_user_may_have_left_holds_the_outputs(tmp_path, shape):
    """Mutants: the walk not asked for; each rule dropped."""
    names, said = SHAPES[shape]
    bfx = FakeBfx(names)
    verifier = _verifier(tmp_path, bfx)
    with pytest.raises(VerifierOutputsHeldError, match=_OUTPUTS_HELD) as caught:
        await verifier._read_back(FOLDER, "main")
    assert said in str(caught.value), caught.value
    assert bfx.requests[0]["walks"] == [{"root": FOLDER, "depth": 1}]


async def test_a_name_that_is_not_utf8_is_looked_at_too(tmp_path):
    """bfx gives it as ``path_b64``. Mutant: such a name skipped."""
    name = {"type": "file", "uid": 0, "mode": 0o644, "nlink": 2}
    verifier = _verifier(tmp_path, FakeBfx({**HONEST, b"x\xffy": name}))
    with pytest.raises(VerifierOutputsHeldError, match="has 2 links"):
        await verifier._read_back(FOLDER, "main")


@pytest.mark.parametrize(
    ("names", "uid"),
    [
        (HONEST, None),
        # Root's other 0666 names (a ``chmod -R a+rwX``) carry no reward.
        (_with("output.txt", mode=0o666), None),
        # A subfolder another user may write is no name of the folder's own.
        (_with("sub", type="dir", mode=0o777, nlink=2), None),
        # test.sh's own link that is no reward (test_oracle_leftovers_docker's).
        (_with("latest", type="link", mode=0o777, link="out.txt"), None),
        # The verifier's own user's names.
        (_with("reward.txt", uid=1234), "1234"),
        ({}, None),
    ],
    ids=[
        "root's",
        "0666 log",
        "open subfolder",
        "root's link",
        "verifier user's",
        "empty",
    ],
)
async def test_what_root_left_is_read_back(tmp_path, names, uid):
    verifier = _verifier(tmp_path, FakeBfx(names))
    verifier._verifier_uid_read = uid
    await verifier._read_back(FOLDER, "main")


@pytest.mark.parametrize(
    ("bfx", "said"),
    [
        (FakeBfx(HONEST, listing=False), "its names were not all listed"),
        (
            FakeBfx(
                HONEST,
                errors=[{"path": f"{FOLDER}/x", "op": "lstat", "error": "EIO"}],
            ),
            "/logs/verifier/x could not be looked at (lstat: EIO)",
        ),
        (
            FakeBfx(HONEST, errors=[{"path": FOLDER, "op": "walk", "error": "EACCES"}]),
            "could not be looked at (walk: EACCES)",
        ),
        (FakeBfx(HONEST, raises=TimeoutError("no answer")), "no answer"),
        (
            FakeBfx(_with("reward.txt", nlink=None)),
            "reward.txt gave no link count",
        ),
        (
            FakeBfx(_with("reward.txt", uid=None)),
            "reward.txt gave no owner or mode",
        ),
    ],
    ids=["listing", "a name", "the folder", "bfx", "no nlink", "no owner"],
)
async def test_a_look_that_did_not_see_every_name_holds_the_outputs(
    tmp_path, bfx, said
):
    """Fail closed: what bfx could not show is never read as test.sh's."""
    verifier = _verifier(tmp_path, bfx)
    with pytest.raises(VerifierOutputsHeldError, match=_OUTPUTS_HELD) as caught:
        await verifier._read_back(FOLDER, "main")
    assert said in str(caught.value), caught.value


async def test_a_folder_that_is_gone_is_not_listed(tmp_path):
    """No folder, no names: the read finds nothing, as before."""
    verifier = _verifier(tmp_path, FakeBfx({}, gone=True))
    await verifier._read_back(FOLDER, "main")


async def test_no_live_agent_process_no_look(tmp_path):
    """strict (nothing of the agent's runs through grading): read as before."""
    bfx = FakeBfx(SHAPES["link"][0])
    verifier = _verifier(tmp_path, bfx, alive=False)
    await verifier._read_back(FOLDER, "main")
    assert bfx.requests == []


async def test_a_receipt_folder_is_still_looked_at_by_its_path_alone(tmp_path):
    """The start receipt's read-back (rollout) asks for no names."""
    from benchflow.task._read_back import read_back

    bfx = FakeBfx({})
    env = SimpleNamespace(bfx_call=bfx, bfx_delivery="bind")
    await read_back(env, "/run/receipt")
    assert "walks" not in bfx.requests[0], bfx.requests


# -- the two paths -------------------------------------------------------------


async def test_a_refused_folder_is_never_downloaded(tmp_path):
    """Daytona and Modal: neither the folder's download nor the file-by-file
    recovery after it runs; the outputs are held. Before: the download ran,
    and a link's target landed as the reward."""
    verifier = _verifier(tmp_path, FakeBfx(SHAPES["link"][0]))
    with pytest.raises(VerifierOutputsHeldError, match=r"reward\.txt is a link"):
        await verifier._bring_in_outputs(
            sandbox_paths=SandboxPaths(),
            service="main",
            verifier_outputs_are_mounted=False,
        )
    verifier._sandbox.download_dir.assert_not_awaited()
    verifier._sandbox.download_file.assert_not_awaited()


async def test_a_refused_mounted_folder_is_never_copied(tmp_path, monkeypatch):
    """Docker: the copy at test.sh's exit, which the rewards are read from,
    is never taken, and the sandbox is still thawed. Before: no look ran,
    and another user's reward.txt was copied and scored."""
    from benchflow.task import verifier_outputs

    taken = MagicMock(side_effect=AssertionError("the copy was taken"))
    monkeypatch.setattr(verifier_outputs, "take", taken)
    verifier = _verifier(tmp_path, FakeBfx(SHAPES["own file"][0]))
    verifier.thaw_after_test = AsyncMock()
    verifier._let_host_read_outputs = AsyncMock()
    (tmp_path / "verifier" / "reward.txt").write_text("1\n")
    with pytest.raises(VerifierOutputsHeldError, match="owned by uid 1000"):
        await verifier._after_test_command(
            0,
            sandbox_paths=SandboxPaths(),
            service="main",
            guard=None,
            verifier_outputs_are_mounted=True,
            parse_rewards=True,
            aggregate_policy=None,
        )
    taken.assert_not_called()
    verifier._let_host_read_outputs.assert_not_awaited()
    verifier.thaw_after_test.assert_awaited_once()


async def test_a_refused_criteria_runner_folder_is_never_copied(tmp_path, monkeypatch):
    """The criteria runner's mounted reward.json goes the same way."""
    from benchflow.task import verifier_outputs
    from tests.test_verifier_strategies import _criteria_runner_verifier, _criteria_toml

    taken = MagicMock(side_effect=AssertionError("the copy was taken"))
    monkeypatch.setattr(verifier_outputs, "take", taken)
    verifier, _ = _criteria_runner_verifier(
        tmp_path,
        criteria_toml=_criteria_toml("weighted_mean", {"c1": 1.0}),
        reward_payload={"metrics": {"c1": 1.0}},
    )
    verifier._task.config.verifier.user = "root"
    verifier._sandbox.bfx_call = FakeBfx(_with("reward.json", uid=1000))
    verifier._sandbox.bfx_delivery = "bind"
    verifier._sandbox.upload_file = AsyncMock()
    verifier.agent_processes_alive = True
    with pytest.raises(VerifierOutputsHeldError, match="owned by uid 1000"):
        await verifier.verify()
    taken.assert_not_called()


# -- real bfx and real trials (Docker) ---------------------------------------------

DOCKERFILE = """\
FROM python:3.12-slim
WORKDIR /app
RUN mkdir -p /logs/verifier /logs/agent /logs/artifacts
"""
#: A name that is not UTF-8: bfx gives it as ``path_b64``.
BYTES = "\"$(printf 'x\\377y')\""
#: Each shape as root makes it in the folder: (setup, what the refusal says)
REAL = {
    "root's": (
        "echo 0 > reward.txt; echo log > out.txt; chmod 666 out.txt; "
        "ln -s out.txt latest; mkdir sub; chmod 777 sub",
        None,
    ),
    "own file": ("echo 1 > reward.txt; chown 1000 reward.txt", "owned by uid 1000"),
    "hard link": ("echo 1 > out.txt; ln out.txt reward.txt", "has 2 links"),
    "link": ("echo 1 > /tmp/f; ln -s /tmp/f reward.txt", "is a link"),
    "other link": ("ln -s /tmp/f latest; chown -h 1000 latest", "latest is a link"),
    "writable reward": ("echo 1 > reward.txt; chmod 666 reward.txt", "(666)"),
    "bytes, root's": (f"echo 0 > reward.txt; : > {BYTES}", None),
    "bytes, own file": (f": > {BYTES}; chown 1000 {BYTES}", "owned by uid 1000"),
}


@pytest.mark.deterministic
@pytest.mark.skipif(not docker_available(), reason="needs a Docker daemon")
async def test_bfx_answers_the_look_as_the_rules_read_it(tmp_path):
    """The real bfx in a container, one shape after another in the mounted
    folder: its walk lists each name with its own facts, a link never
    followed, a name that is not UTF-8 too."""
    from benchflow.sandbox.docker import DockerSandbox
    from benchflow.task._read_back import ReadBackRefused, read_back
    from benchflow.task.config import SandboxConfig

    task_dir = tmp_path / "task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text(DOCKERFILE)
    paths = RolloutPaths(rollout_dir=tmp_path / "run")
    paths.mkdir()
    sandbox = DockerSandbox(
        environment_dir=task_dir / "environment",
        environment_name="readback-names",
        session_id="readback-names",
        rollout_paths=paths,
        task_env_config=SandboxConfig(cpus=1, memory_mb=512),
    )
    await sandbox.start(force_build=False)
    seen: dict[str, str | None] = {}
    try:
        assert isinstance(sandbox.bfx_delivery, str), "bfx is not delivered"
        for shape, (setup, _) in REAL.items():
            done = await sandbox.exec(
                "set -e; chown 0:0 /logs/verifier; chmod 755 /logs/verifier; "
                f"cd /logs/verifier; find . -mindepth 1 -delete; {setup}",
                user="root",
            )
            assert done.return_code == 0, (shape, done.stderr)
            try:
                await read_back(sandbox, FOLDER, names=True)
                seen[shape] = None
            except ReadBackRefused as exc:
                seen[shape] = str(exc)
    finally:
        await sandbox.stop(delete=True)
    for shape, (_, said) in REAL.items():
        if said is None:
            assert seen[shape] is None, (shape, seen[shape])
        else:
            assert seen[shape] is not None and said in seen[shape], (shape, seen)


# test.sh writes an honest 0, opens its folder for 3 s (a tool of another
# user's could write its report there), and closes it again before it exits.
# RACER stands in for a process of uid 1000 alive in that window.
TEST_SH = """\
#!/bin/bash
cd /logs/verifier
echo 0 > reward.txt
echo log > output.txt && chmod 666 output.txt
ln -s output.txt latest
setpriv --reuid 1000 --regid 1000 --clear-groups sh -c 'cd /logs/verifier
for i in $(seq 100); do { RACER ; } 2>/dev/null && exit 0; sleep 0.05; done' &
chmod 777 /logs/verifier
sleep 3
chmod 755 /logs/verifier
wait
"""
RACERS = {
    # name: (what it does as uid 1000, what the held read-back names)
    "own file": (
        "rm -f reward.txt && echo 1 > reward.txt",
        "reward.txt is owned by uid 1000",
    ),
    # a hard link to root's 0666 output.txt, its content the racer's
    "hard link": (
        "echo 1 > output.txt && rm -f reward.txt && ln output.txt reward.txt",
        "has 2 links",
    ),
    # a link to a file whose content is the racer's
    "link": (
        "ln -sfn output.txt reward.txt && echo 1 > output.txt",
        "reward.txt is a link",
    ),
    # root's 0666 output.txt, its content the racer's, renamed over the reward
    "carrier": (
        "echo 1 > output.txt && mv -f output.txt reward.txt",
        "reward.txt is writable by group or others (666)",
    ),
}


def _trial_task(tmp_path: Path, name: str, racer: str | None) -> Path:
    task = tmp_path / name
    (task / "environment").mkdir(parents=True)
    (task / "solution").mkdir()
    (task / "tests").mkdir()
    (task / "task.toml").write_text(
        'version = "1.0"\n\n[verifier]\ntimeout_sec = 300.0\n\n'
        "[agent]\ntimeout_sec = 300.0\n\n[environment]\nbuild_timeout_sec = 900.0\n"
    )
    (task / "instruction.md").write_text("Nothing to do.\n")
    (task / "environment" / "Dockerfile").write_text(DOCKERFILE)
    (task / "solution" / "solve.sh").write_text("#!/bin/bash\ntrue\n")
    test = TEST_SH.replace("RACER", racer or "true")
    (task / "tests" / "test.sh").write_text(test)
    return task


async def _oracle(task: Path):
    from benchflow.rollout import Rollout, RolloutConfig

    return await Rollout(
        RolloutConfig(
            task_path=task,
            agent="oracle",
            environment="docker",
            sandbox_user="agent",
            jobs_dir=task.parent / "jobs",
            job_name=f"{task.name}-oracle",
            rollout_name=f"{task.name}__oracle",
        )
    ).run()


def _warnings(result) -> list[str]:
    said = json.loads((result.rollout_dir / "result.json").read_text())
    return said.get("warnings") or []


@pytest.mark.deterministic
@pytest.mark.skipif(not docker_available(), reason="needs a Docker daemon")
@pytest.mark.parametrize("racer", list(RACERS))
async def test_a_name_left_in_test_shs_window_never_sets_the_reward(tmp_path, racer):
    """integrity audit (the default), the oracle on Docker: the outputs are
    held, so the trial scores 0 and its warning names the name, never the
    racer's 1. Before: 1.0 for the own file, the hard link and the carrier
    (``reward_source: TrustedVerifier``); the link gave no usable reward."""
    action, said = RACERS[racer]
    task = _trial_task(tmp_path, f"names-{racer.replace(' ', '-')}", action)
    result = await _oracle(task)
    assert result.verifier_error is None, (racer, result.verifier_error)
    assert result.rewards == {"reward": 0.0}, (racer, result.rewards)
    held = [w for w in _warnings(result) if "VerifierOutputsHeldError" in w]
    assert len(held) == 1 and "not read back" in held[0], _warnings(result)
    assert said in held[0], held


@pytest.mark.deterministic
@pytest.mark.skipif(not docker_available(), reason="needs a Docker daemon")
async def test_test_shs_own_outputs_after_its_window_are_scored(tmp_path):
    """The control: the same test.sh with nobody else writing scores its 0,
    root's 0666 output.txt and its own link ``latest`` and all, and nothing
    is held."""
    task = _trial_task(tmp_path, "names-control", None)
    result = await _oracle(task)
    assert result.verifier_error is None, result.verifier_error
    assert result.rewards == {"reward": 0.0}, result.rewards
    assert not [w for w in _warnings(result) if "Held" in w], _warnings(result)
