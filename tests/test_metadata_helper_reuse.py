"""A later script for the same main runs in the running helper.

Each rule change, count and proof of the verifier network comes to the
helper as a script of its own (``verifier_network._via_helper``). Each one
used to remove the running helper and start a new one: ``docker rm --force``,
``docker run``, ``docker exec`` and ``docker inspect``, about 1 s each on a
quiet host (#1263). Now it is one ``docker exec`` in
the running helper while that helper still serves main, and a new helper
otherwise: main started again in place (its new namespace is one the running
helper never joined), a failed or stopped script, a removal under way, a
helper gone, near its end or on another image.

Guards the fix from PR #1265 against the new helper per script.
"""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from benchflow.sandbox import _metadata_helper as helper_mod
from benchflow.sandbox._exec_receipt import unwrap_receipt_command
from tests.test_cloud_metadata_block import ROOT_OK
from tests.test_metadata_helper import (  # noqa: F401
    MAIN,
    STATUS1,
    FakeDocker,
    _helper,
    fresh_images,
)

START = "true 4242 2026-12-01T08:00:00.000000001Z"


class LiveMain(FakeDocker):
    """FakeDocker that also answers main's start (``main_start``: running,
    PID 1, start time; None for an inspect that fails). ``gates`` hold a
    call until their event is set: ``start`` (main's start), ``build``,
    ``exec``, and ``rm`` or ``rm <container>``; ``held`` lists each call
    held."""

    def __init__(self) -> None:
        super().__init__()
        self.main_start: str | None = START
        self.gates: dict[str, asyncio.Event] = {}
        self.held: list[list[str]] = []
        # Main's start the helper's docker run moves it to (a start of main
        # right after the helper read it).
        self.start_at_run: str | None = None

    async def __call__(self, args, *, timeout, stdin=None):
        start = args[:1] == ["inspect"] and "{{.State.Pid}}" in " ".join(args)
        keys = ["start"] if start else [args[0], f"{args[0]} {args[-1]}"]
        gate = next((self.gates[k] for k in keys if k in self.gates), None)
        if gate is not None:
            self.held.append(list(args))
            await gate.wait()
        if start:
            self.calls.append(list(args))
            self.stdin.append(stdin)
            if self.main_start is None:
                return SimpleNamespace(
                    stdout="", stderr="Error: No such object\n", return_code=1
                )
            return SimpleNamespace(
                stdout=self.main_start + "\n", stderr="", return_code=0
            )
        if args[:1] == ["run"] and "stat" not in args and self.start_at_run:
            self.main_start = self.start_at_run
        return await super().__call__(args, timeout=timeout, stdin=stdin)

    def scripts(self) -> list[tuple[str, str]]:
        """Each exec's container and the script it ran."""
        out = []
        for call in self.of("exec"):
            framed = unwrap_receipt_command(call[-1])
            out.append((call[1], framed[0] if framed else call[-1]))
        return out


async def _installed(helper, command: str = "echo rules", **kwargs):
    return await helper.installed(MAIN, command, **kwargs)


@pytest.mark.asyncio
async def test_another_script_for_the_same_main_runs_in_the_running_helper():
    docker = LiveMain()
    docker.exec_outs = [
        ROOT_OK,
        "BF verifier-network status=0\n",
        "BF verifier-network refused 1 status=0\n",
        "BF verifier-network refused 2 status=0\n",
    ]
    helper = _helper(docker)
    helper.install_early(MAIN, "echo rules")
    assert await _installed(helper) is not None

    rules, _ = await _installed(helper, "echo verifier rules")
    first, _ = await _installed(helper, ": a; echo count")
    second, _ = await _installed(helper, ": b; echo count")

    assert rules.stdout == "BF verifier-network status=0\n"
    assert "refused 1 " in first.stdout and "refused 2 " in second.stdout
    (container,) = docker.containers
    assert len(docker.runs()) == 1 and docker.of("rm") == []
    assert docker.scripts() == [
        (container, "echo rules"),
        (container, "echo verifier rules"),
        (container, ": a; echo count"),
        (container, ": b; echo count"),
    ]
    # Each script's report is read as a new helper's, and its answer is the
    # install the next ask of the same script gets back, with nothing run.
    assert await _installed(helper, ": b; echo count") == (second, "")
    assert len(docker.of("exec")) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start",
    [
        "true 5151 2026-12-01T08:00:09.000000001Z",  # started again in place
        "true 0 2026-12-01T08:00:09.000000001Z",  # restarting
        "false 0 2026-12-01T08:00:09.000000001Z",  # stopped
        None,  # unreadable
    ],
    ids=["started again", "restarting", "stopped", "unread"],
)
async def test_a_main_started_again_gets_a_new_helper_in_its_new_namespace(start):
    """Docker gives a main started again in place a new network namespace
    and leaves a helper joined to it running in the old one. A script run
    there would add its rules where main no longer is, and a re-proof would
    read the old namespace's rules as held."""
    docker = LiveMain()
    helper = _helper(docker)
    assert await _installed(helper) is not None
    assert await _installed(helper, "echo verifier rules") is not None
    assert len(docker.runs()) == 1

    docker.main_start = start
    outcome = await _installed(helper, "echo rule check")

    old, *new = docker.containers
    assert ["rm", "--force", old] in docker.of("rm")
    assert (old, "echo rule check") not in docker.scripts()
    if start is not None and start.startswith("true 5151"):
        # A new helper joins main where it is now, and runs the script there.
        assert outcome is not None and len(new) == 1
        assert docker.scripts()[-1] == (new[0], "echo rule check")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("read", "then"),
    [
        (START, "true 5151 2026-12-01T08:00:09.000000001Z"),
        ("true 0 2026-12-01T08:00:09.000000001Z",) * 2,
    ],
    ids=["started again after the read", "restarting at the read"],
)
async def test_a_main_not_steady_before_the_helpers_run_never_gets_it_reused(
    read, then
):
    """Main's start is read before the helper's docker run joins it. A start
    of main between the two is one the record never matches, and a main
    read restarting (PID 0) leaves no record at all."""
    docker = LiveMain()
    docker.main_start, docker.start_at_run = read, then
    helper = _helper(docker)
    assert await _installed(helper) is not None

    assert await _installed(helper, "echo verifier rules") is not None

    assert len(docker.runs()) == 2
    assert docker.scripts()[-1] == (docker.containers[1], "echo verifier rules")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", [STATUS1, "sh: no report\n"], ids=["status 1", "no report"]
)
async def test_a_script_that_failed_in_the_running_helper_leaves_the_next_to_a_new_one(
    answer,
):
    docker = LiveMain()
    docker.exec_outs = [ROOT_OK, answer, ROOT_OK]
    helper = _helper(docker)
    assert await _installed(helper) is not None

    assert await _installed(helper, "echo verifier rules") is None
    assert (
        "could not add the rules (status 1)" in helper.unavailable
        if answer == STATUS1
        else "did not report" in helper.unavailable
    )
    assert len(docker.runs()) == 1

    assert await _installed(helper, "echo count") is not None
    first, second = docker.containers
    assert docker.scripts()[-1] == (second, "echo count")
    assert ["rm", "--force", first] in docker.of("rm")


@pytest.mark.asyncio
async def test_a_script_that_failed_in_the_running_helper_gets_its_retry_from_a_new_one():
    """A main without NET_ADMIN of its own (``retry``): the script runs once
    more in a new helper, as after a new helper's failed script."""
    docker = LiveMain()
    docker.exec_outs = [ROOT_OK, STATUS1, "BF verifier-network status=0\n"]
    helper = _helper(docker)
    assert await _installed(helper) is not None

    result, _ = await _installed(helper, "echo verifier rules", retry=True)

    assert result.stdout == "BF verifier-network status=0\n"
    first, second = docker.containers
    assert docker.scripts()[1:] == [
        (first, "echo verifier rules"),
        (second, "echo verifier rules"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["gone", "near its end", "another image", "unread"])
async def test_a_running_helper_that_is_unfit_never_runs_the_next_script(
    monkeypatch, why
):
    docker = LiveMain()
    helper = _helper(docker)
    assert await _installed(helper) is not None
    (old,) = docker.containers
    if why == "gone":
        docker.gone.add(old)
    elif why == "near its end":
        now = helper_mod._clock()
        later = helper_mod._HELPER_LIFETIME_SEC - 60
        monkeypatch.setattr(helper_mod, "_clock", lambda: now + later)
    elif why == "another image":
        docker.container_image = "sha256:" + "cd" * 32
    else:

        async def unread(args, *, timeout, stdin=None):
            if args[:1] == ["inspect"] and args[-1] == old:
                raise TimeoutError("inspect")
            return await LiveMain.__call__(docker, args, timeout=timeout, stdin=stdin)

        helper._docker = unread

    await _installed(helper, "echo verifier rules")

    assert (old, "echo verifier rules") not in docker.scripts()
    assert ["rm", "--force", old] in docker.of("rm")


@pytest.mark.asyncio
@pytest.mark.parametrize("room", [True, False], ids=["room", "no room"])
async def test_a_running_helper_runs_a_script_only_with_its_margin_left_after_it(
    monkeypatch, room
):
    """_served checks the margin again once the script is done, and a helper
    that reached it meanwhile has the script run again in a new one (a
    second capture finds nothing added). So the running helper takes the
    script only when its margin is left after the script's whole bound."""
    from benchflow.sandbox.lockdown import _CLOUD_METADATA_EXEC_SEC

    docker = LiveMain()
    helper = _helper(docker)
    now = [1000.0]
    monkeypatch.setattr(helper_mod, "_clock", lambda: now[0])
    assert await _installed(helper) is not None
    (old,) = docker.containers
    left = helper_mod._BLOCK_MARGIN_SEC + (_CLOUD_METADATA_EXEC_SEC if room else 1)
    now[0] += helper_mod._HELPER_LIFETIME_SEC - left

    async def slow(args, *, timeout, stdin=None):
        if args[:1] == ["exec"]:
            now[0] += 2
        return await LiveMain.__call__(docker, args, timeout=timeout, stdin=stdin)

    helper._docker = slow

    assert await _installed(helper, "echo verifier rules") is not None

    ran = [c for c, script in docker.scripts() if script == "echo verifier rules"]
    assert ran == ([old] if room else [docker.containers[1]])


@pytest.mark.asyncio
async def test_a_cancel_beside_a_closed_helpers_removal_leaves_teardown_waiting():
    """The caller is cancelled in the one step _restart gives the removal:
    the removal is kept by then, so the teardown still waits for it."""
    docker = LiveMain()
    helper = _helper(docker)
    assert await _installed(helper) is not None
    (old,) = docker.containers
    docker.gates[f"rm {old}"] = asyncio.Event()
    helper.close()
    asking = asyncio.ensure_future(_installed(helper, "echo verifier rules"))
    await asyncio.sleep(0)
    assert docker.held == [["rm", "--force", old]]
    asking.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asking

    teardown = asyncio.ensure_future(helper.aclose())
    await asyncio.sleep(0.01)
    assert not teardown.done()
    docker.gates[f"rm {old}"].set()
    await asyncio.wait_for(teardown, 5)
    assert docker.of("rm") == [["rm", "--force", old]]
    assert len(docker.runs()) == 1


@pytest.mark.asyncio
async def test_a_closed_helpers_removal_goes_on_beside_the_new_one_and_teardown_waits():
    """The block closes its helper once proven (in the background), and the
    next script needs one again: the new helper starts without waiting for
    the old one's ``docker rm``, and the teardown waits for both."""
    docker = LiveMain()
    helper = _helper(docker)
    assert await _installed(helper) is not None
    (old,) = docker.containers
    docker.gates[f"rm {old}"] = asyncio.Event()
    helper.close()
    await asyncio.sleep(0)

    outcome = await asyncio.wait_for(_installed(helper, "echo verifier rules"), 5)

    assert outcome is not None
    new = docker.containers[1]
    assert docker.scripts()[-1] == (new, "echo verifier rules")
    # The old helper's removal is still waiting for its docker rm.
    assert docker.held == [["rm", "--force", old]] and docker.of("rm") == []
    closing = asyncio.ensure_future(helper.aclose())
    await asyncio.sleep(0.01)
    assert docker.of("rm") == [["rm", "--force", new]]
    assert not closing.done()
    docker.gates[f"rm {old}"].set()
    await asyncio.wait_for(closing, 5)
    assert docker.of("rm") == [["rm", "--force", new], ["rm", "--force", old]]


@pytest.mark.asyncio
async def test_a_close_while_the_running_helper_is_checked_gives_the_script_a_new_one():
    """The helper is closed (its removal begun) while the reads that decide
    on it are under way: the script goes to a new helper, never to the one
    being removed."""
    docker = LiveMain()
    helper = _helper(docker)
    assert await _installed(helper) is not None
    (old,) = docker.containers
    docker.gates["start"] = asyncio.Event()
    asking = asyncio.ensure_future(_installed(helper, "echo verifier rules"))
    await asyncio.sleep(0.01)
    assert [call[-1] for call in docker.held] == [MAIN]
    helper.close()
    docker.gates.pop("start").set()

    outcome = await asyncio.wait_for(asking, 5)

    assert outcome is not None, helper.unavailable
    new = docker.containers[1]
    assert docker.scripts()[-1] == (new, "echo verifier rules")
    assert (old, "echo verifier rules") not in docker.scripts()


@pytest.mark.asyncio
async def test_a_close_right_before_the_next_script_never_stops_its_new_helper(
    monkeypatch,
):
    """close() makes the removal task, which reads the install and container
    to remove when it first runs. The next script, asked with no await in
    between (here after a start that failed before its docker run, so there
    is nothing to remove), is served by a new helper that the removal never
    stops."""
    docker = LiveMain()
    helper = _helper(docker)
    real = helper_mod.host_netns
    verdicts = ["unread"]

    async def netns(*args):
        return verdicts.pop() if verdicts else await real(*args)

    monkeypatch.setattr(helper_mod, "host_netns", netns)
    assert await _installed(helper) is None
    assert "could not be told from the host's" in helper.unavailable
    helper.close()

    outcome = await _installed(helper, "echo verifier rules")

    assert outcome is not None, helper.unavailable
    assert docker.scripts() == [(docker.containers[0], "echo verifier rules")]


@pytest.mark.asyncio
async def test_a_close_during_a_start_then_the_next_script_keeps_the_new_install():
    """close() while the helper's start still waits for its image, then the
    next script: the removal stops the earlier start, and the helper keeps
    the new helper's install, so the script after it runs there too."""
    docker = LiveMain()
    docker.gates["build"] = asyncio.Event()
    helper = _helper(docker)
    helper.install_early(MAIN, "echo rules")
    await asyncio.sleep(0.01)
    assert [c[0] for c in docker.held] == ["build"] and not docker.runs()
    helper.close()
    docker.gates.pop("build")

    outcome = await asyncio.wait_for(_installed(helper, "echo verifier rules"), 5)

    assert outcome is not None, helper.unavailable
    assert helper._install is not None and helper._install.done()
    assert await _installed(helper, "echo count") is not None
    (container,) = docker.containers
    assert docker.scripts() == [
        (container, "echo verifier rules"),
        (container, "echo count"),
    ]


@pytest.mark.asyncio
async def test_a_script_cancelled_in_the_running_helper_leaves_the_next_to_a_new_one():
    """The caller's cancel stops the wait, not the script, which may still
    run in the helper: the next script never shares that helper, and the
    teardown removes both helpers."""
    docker = LiveMain()
    helper = _helper(docker)
    assert await _installed(helper) is not None
    (old,) = docker.containers
    docker.gates["exec"] = asyncio.Event()
    asking = asyncio.ensure_future(_installed(helper, "echo verifier rules"))
    await asyncio.sleep(0.01)
    (held,) = docker.held
    assert held[1] == old
    assert unwrap_receipt_command(held[-1])[0] == "echo verifier rules"
    asking.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asking
    docker.gates.pop("exec")

    assert await _installed(helper, "echo count") is not None

    new = docker.containers[1]
    assert docker.scripts()[-1] == (new, "echo count")
    assert ["rm", "--force", old] in docker.of("rm")
    await helper.aclose()
    assert ["rm", "--force", new] in docker.of("rm")
