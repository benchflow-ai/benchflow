"""A transient Daytona failure before the agent's launch is retried as one.

Guards the fix in PR #1279. In a 2026-12-24 eval a trial's env-file exec in
``DaytonaPtyProcess.start`` raised the SDK's
``DaytonaConnectionTimeoutError: Failed to execute command:``. That class is
no ``ConnectionError``, so connect_acp's retry loop let it through as
non-retryable and the trial ended as ``other``, which no retry rule covers.
Before the launch line nothing of the agent runs: the SDK's transient error
is now stamped (``TransientSandboxTransportError``, a ``ConnectionError``),
so connect_acp retries it on a new PTY and the last one reads as an
infrastructure failure. A failure that is not the transport's, and any
failure after the launch line, stands as it was.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from benchflow._utils.scoring import INFRA_ERROR, classify_error
from benchflow.diagnostics import TransientSandboxTransportError
from benchflow.evaluation import RetryConfig
from benchflow.sandbox.daytona_pty import DaytonaSandboxStoppedError
from benchflow.sandbox.process.daytona import DaytonaPtyProcess
from tests.test_daytona_pty_liveness import _BOOTSTRAP_OK, FakePtyHandle


def _daytona_error(name: str, *bases: type) -> type[Exception]:
    return type(name, bases or (Exception,), {"__module__": "daytona.common.errors"})


_ConnectionTimeout = _daytona_error("DaytonaConnectionTimeoutError")
_Connection = _daytona_error("DaytonaConnectionError")
_Plain = _daytona_error("DaytonaError")


class _LaunchFails(FakePtyHandle):
    """The agent's launch line, the last input start() sends, fails."""

    async def send_input(self, data: str) -> None:
        if "runtime_pty_exec_" in data:
            raise _Connection("websocket closed (close_code=1006)")
        await super().send_input(data)


def _process(*, exec_effects=None, handle=FakePtyHandle, connect_error=None):
    handles: list[FakePtyHandle] = []
    sandbox = MagicMock()

    async def create_pty_session(*, id, on_data, envs=None):
        pty = handle(on_data)
        if connect_error is not None:
            pty.wait_for_connection = AsyncMock(side_effect=connect_error)
        handles.append(pty)
        return pty

    sandbox.process.create_pty_session = AsyncMock(side_effect=create_pty_session)
    sandbox.process.exec = AsyncMock(
        side_effect=exec_effects, return_value=_BOOTSTRAP_OK
    )
    return DaytonaPtyProcess(sandbox, "", "docker compose -p t"), sandbox, handles


@pytest.mark.parametrize(
    ("step", "kwargs"),
    [
        (
            "env file",
            {"exec_effects": [_ConnectionTimeout("Failed to execute command: ")]},
        ),
        (
            "launch script",
            {
                "exec_effects": [
                    _BOOTSTRAP_OK,
                    _ConnectionTimeout("Failed to execute command: "),
                ]
            },
        ),
        ("websocket", {"connect_error": _Connection("Connection failed")}),
    ],
)
async def test_a_transient_setup_failure_is_a_retried_transport_loss(step, kwargs):
    proc, _, handles = _process(**kwargs)
    with pytest.raises(TransientSandboxTransportError) as caught:
        await proc.start(command="codex-acp", env={"K": "v"})
    error = caught.value
    # connect_acp retries a ConnectionError on a new PTY.
    assert isinstance(error, ConnectionError)
    assert type(error.__cause__).__name__ in {
        "DaytonaConnectionTimeoutError",
        "DaytonaConnectionError",
    }
    assert handles[0].killed
    # The last attempt's text reads as what it is, and the job retries it.
    assert classify_error(str(error)) == INFRA_ERROR
    assert RetryConfig().should_retry(str(error))


async def test_a_failure_that_is_not_the_transports_stands():
    failed = MagicMock(exit_code=1, result="permission denied\n")
    proc, _, _ = _process(exec_effects=[failed])
    with pytest.raises(RuntimeError, match="Failed to bootstrap") as caught:
        await proc.start(command="codex-acp", env={"K": "v"})
    assert not isinstance(caught.value, ConnectionError)

    proc, _, _ = _process(exec_effects=[_Plain("Unauthorized")])
    with pytest.raises(_Plain):
        await proc.start(command="codex-acp", env={"K": "v"})


async def test_a_stopped_sandbox_is_named_not_retried():
    stopped = _Plain("Is the Sandbox started? SANDBOX_NOT_RUNNING")
    proc, _, _ = _process(exec_effects=[stopped])
    with pytest.raises(DaytonaSandboxStoppedError) as caught:
        await proc.start(command="codex-acp", env={"K": "v"})
    assert not isinstance(caught.value, ConnectionError)


async def test_after_the_launch_line_nothing_is_stamped():
    """The agent may be running: connect_acp must not start a second one."""
    proc, _, handles = _process(handle=_LaunchFails)
    with pytest.raises(_Connection):
        await proc.start(command="codex-acp")
    assert any("echo '__BENCHFLOW_ACP_" in sent for sent in handles[0].inputs)
