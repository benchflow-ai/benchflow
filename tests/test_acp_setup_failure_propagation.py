"""Regression tests for #365: ``connect_acp`` must fail closed when
``session/set_model`` errors out.

Before the fix, a failed ``set_model`` was caught and logged as a warning;
the rollout then continued on the agent's default/previous model while
result metadata still claimed the requested model. That silently
mis-attributes the entire trajectory.

The fix raises ``RuntimeError`` (after closing the half-built client) so the
caller aborts before prompting.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from benchflow.acp.client import ACPClient
from benchflow.agents.registry import AGENT_LAUNCH
from benchflow.diagnostics import (
    RolloutDiagnostics,
    TransportClosedDiagnostic,
    TransportClosedError,
)
from benchflow.sandbox.protocol import ExecResult


def _stock_acp_mock() -> AsyncMock:
    """An ACPClient mock whose handshake succeeds — only model config varies."""
    mock_session = MagicMock()
    mock_session.session_id = "s1"
    mock_init = MagicMock()
    mock_init.agent_info = None

    mock_acp = AsyncMock(spec=ACPClient)
    mock_acp.connect = AsyncMock()
    mock_acp.initialize = AsyncMock(return_value=mock_init)
    mock_acp.session_new = AsyncMock(return_value=mock_session)
    mock_acp.set_config_option = AsyncMock()
    mock_acp.close = AsyncMock()
    return mock_acp


async def test_set_model_failure_aborts_rollout(tmp_path) -> None:
    """If ``session/set_model`` raises, ``connect_acp`` must propagate the
    failure — not log-and-continue with a corrupt session.
    """
    from benchflow.acp.runtime import connect_acp

    mock_acp = _stock_acp_mock()
    mock_acp.set_model = AsyncMock(side_effect=RuntimeError("unsupported model"))
    mock_env = AsyncMock()

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
        pytest.raises(RuntimeError, match="Failed to set model"),
    ):
        await connect_acp(
            env=mock_env,
            agent="test-agent",
            agent_launch="test-agent",
            agent_env={},
            sandbox_user=None,
            model="claude-sonnet-4-6",
            rollout_dir=tmp_path,
            environment="docker",
            agent_cwd="/app",
        )

    # The half-built client must be closed so the agent subprocess does not
    # leak when the rollout aborts.
    mock_acp.close.assert_awaited()


async def test_config_option_failure_aborts_rollout(tmp_path) -> None:
    """Claude ACP config-option failures must fail closed like set_model."""
    from benchflow.acp.runtime import connect_acp

    mock_acp = _stock_acp_mock()
    mock_acp.session_new.return_value.config_options = [{"id": "model"}]
    mock_acp.set_config_option = AsyncMock(side_effect=RuntimeError("bad option"))
    mock_env = AsyncMock()

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
        pytest.raises(RuntimeError, match="Failed to set ACP model config option"),
    ):
        await connect_acp(
            env=mock_env,
            agent="claude-agent-acp",
            agent_launch="claude-agent-acp",
            agent_env={},
            sandbox_user=None,
            model="claude-opus-4-8",
            rollout_dir=tmp_path,
            environment="docker",
            agent_cwd="/app",
        )

    mock_acp.close.assert_awaited()


async def test_set_model_timeout_aborts_rollout(tmp_path) -> None:
    """A ``set_model`` timeout (TimeoutError) must also fail closed — not
    silently leave the run on the previous model.
    """
    from benchflow.acp.runtime import connect_acp

    mock_acp = _stock_acp_mock()
    mock_acp.set_model = AsyncMock(side_effect=TimeoutError())
    mock_env = AsyncMock()

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
        pytest.raises(RuntimeError, match="Failed to set model"),
    ):
        await connect_acp(
            env=mock_env,
            agent="test-agent",
            agent_launch="test-agent",
            agent_env={},
            sandbox_user=None,
            model="claude-sonnet-4-6",
            rollout_dir=tmp_path,
            environment="docker",
            agent_cwd="/app",
        )

    mock_acp.close.assert_awaited()


async def test_set_model_success_still_returns_session(tmp_path) -> None:
    """Happy path stays happy — only failures must abort."""
    from benchflow.acp.runtime import connect_acp

    mock_acp = _stock_acp_mock()
    mock_acp.set_model = AsyncMock()  # succeeds
    mock_env = AsyncMock()

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
    ):
        client, session, _adapter, agent_name = await connect_acp(
            env=mock_env,
            agent="test-agent",
            agent_launch="test-agent",
            agent_env={},
            sandbox_user=None,
            model="claude-sonnet-4-6",
            rollout_dir=tmp_path,
            environment="docker",
            agent_cwd="/app",
        )

    mock_acp.set_model.assert_awaited_once()
    mock_acp.close.assert_not_awaited()
    assert client is mock_acp
    assert session.session_id == "s1"
    assert agent_name == "test-agent"


async def test_no_model_does_not_call_set_model(tmp_path) -> None:
    """``model=None`` is a legitimate flow (model comes from agent env) — the
    fail-closed branch must not trigger when set_model is intentionally
    skipped.
    """
    from benchflow.acp.runtime import connect_acp

    mock_acp = _stock_acp_mock()
    mock_acp.set_model = AsyncMock()
    mock_env = AsyncMock()

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
    ):
        await connect_acp(
            env=mock_env,
            agent="test-agent",
            agent_launch="test-agent",
            agent_env={},
            sandbox_user=None,
            model=None,
            rollout_dir=tmp_path,
            environment="docker",
            agent_cwd="/app",
        )

    mock_acp.set_model.assert_not_awaited()
    mock_acp.close.assert_not_awaited()


async def test_initialize_timeout_is_transport_failure_not_agent_timeout(
    tmp_path,
) -> None:
    """Guards PR #921 against classifying ACP bootstrap stalls as task timeout."""
    from benchflow.acp.runtime import connect_acp

    mock_acp = _stock_acp_mock()
    mock_acp.initialize = AsyncMock(side_effect=TimeoutError())
    mock_env = AsyncMock()

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
        patch("benchflow.acp.runtime.asyncio.sleep", new_callable=AsyncMock),
        pytest.raises(TransportClosedError) as exc_info,
    ):
        await connect_acp(
            env=mock_env,
            agent="test-agent",
            agent_launch="test-agent",
            agent_env={},
            sandbox_user=None,
            model=None,
            rollout_dir=tmp_path,
            environment="docker",
            agent_cwd="/app",
        )

    assert exc_info.value.diagnostic.transport_diagnosis == "acp_initialize_timeout"
    assert mock_acp.initialize.await_count == 4
    mock_acp.close.assert_awaited()


async def test_skip_install_reports_missing_acp_harness_before_prompt(tmp_path):
    """PR #419 keeps Docker's exit code and stderr when ACP launch fails."""
    from benchflow.acp.runtime import connect_acp

    mock_acp = _stock_acp_mock()
    mock_acp.initialize.side_effect = TransportClosedError(
        "Process closed stdout (rc=127)",
        TransportClosedDiagnostic(
            process_exit_code=127,
            transport_diagnosis="process_exited",
            stderr_snippet="openhands: command not found",
        ),
    )
    mock_env = AsyncMock()
    mock_env.exec.return_value = ExecResult(0, "/usr/local/bin/openhands\n", "")

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
        pytest.raises(
            TransportClosedError, match=r"--skip-agent-install.*openhands.*image"
        ) as exc_info,
    ):
        await connect_acp(
            env=mock_env,
            agent="openhands",
            agent_launch="openhands acp",
            agent_env={},
            sandbox_user=None,
            model=None,
            rollout_dir=tmp_path,
            environment="docker",
            agent_cwd="/app",
            skip_agent_install=True,
        )

    mock_acp.initialize.assert_awaited_once()
    mock_acp.session_new.assert_not_awaited()
    mock_acp.close.assert_awaited_once()

    diagnostics = RolloutDiagnostics()
    diagnostics.capture_transport(exc_info.value)
    assert diagnostics.category_for_channel("error") == "pipe_closed"
    record = diagnostics.to_result_fields()["transport_error_info"]
    assert record is not None
    assert record["process_exit_code"] == 127
    assert record["stderr_snippet"] == "openhands: command not found"


@pytest.mark.parametrize("environment", ["agentcore", "docker"])
async def test_skip_install_checks_wrapped_launcher_before_connect(
    tmp_path, environment
) -> None:
    """PR #419 refuses a missing launcher even when the PTY EOF has no status."""
    from benchflow.acp.runtime import connect_acp
    from benchflow.failures import cause_of

    async def lookup(command, **kwargs):
        if "command -v openhands" in command:
            return ExecResult(127, "", "openhands: command not found\n")
        return ExecResult(0, "export\n", "")

    mock_env = AsyncMock()
    mock_env.exec.side_effect = lookup
    mock_acp = _stock_acp_mock()
    mock_acp.initialize.side_effect = TransportClosedError(
        "AgentCore shell closed by the remote session",
        TransportClosedDiagnostic(transport_diagnosis="remote_session_killed"),
    )

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
        patch("benchflow.acp.runtime.asyncio.sleep", new_callable=AsyncMock),
        pytest.raises(
            TransportClosedError, match=r"--skip-agent-install.*openhands.*image"
        ) as exc_info,
    ):
        await connect_acp(
            env=mock_env,
            agent="openhands",
            agent_launch=AGENT_LAUNCH["openhands"],
            agent_env={},
            sandbox_user=None,
            model=None,
            rollout_dir=tmp_path,
            environment=environment,
            agent_cwd="/app",
            skip_agent_install=True,
        )

    mock_env.exec.assert_awaited_once()
    mock_env.live_process.assert_not_awaited()
    mock_acp.connect.assert_not_awaited()
    assert exc_info.value.diagnostic.process_exit_code == 127
    assert exc_info.value.diagnostic.stderr_snippet == "openhands: command not found"
    cause = cause_of(
        {
            "error": str(exc_info.value),
            "error_category": "pipe_closed",
            "transport_error_info": exc_info.value.diagnostic.to_dict(),
        }
    )
    assert cause is not None
    assert cause.key == "acp_launcher_not_found"


async def test_no_web_firewall_runs_before_the_agent_connects(tmp_path) -> None:
    """Fail-closed egress isolation first, then the agent's bootstrap: the
    firewall holds the agent from its launch. PR #921 had moved it
    after session/new, which left the agent's process on the network until
    then."""
    from benchflow.acp.runtime import connect_acp

    events: list[str] = []
    mock_acp = _stock_acp_mock()

    async def connect(*args, **kwargs):
        events.append("connect")

    async def session_new(*args, **kwargs):
        events.append("session_new")
        return MagicMock(session_id="s1")

    async def enforce(*args, **kwargs):
        events.append("firewall")

    mock_acp.connect = AsyncMock(side_effect=connect)
    mock_acp.session_new = AsyncMock(side_effect=session_new)
    mock_env = AsyncMock()

    with (
        patch("benchflow.acp.runtime.ContainerTransport", return_value=MagicMock()),
        patch("benchflow.acp.runtime.ACPClient", return_value=mock_acp),
        patch(
            "benchflow.acp.runtime.enforce_agent_egress_firewall",
            new_callable=AsyncMock,
            side_effect=enforce,
        ) as mock_firewall,
    ):
        await connect_acp(
            env=mock_env,
            agent="openhands",
            agent_launch="openhands acp",
            agent_env={
                "BENCHFLOW_DISALLOW_WEB_TOOLS": "1",
                "LLM_BASE_URL": "http://127.0.0.1:1234",
            },
            sandbox_user="agent",
            model=None,
            rollout_dir=tmp_path,
            environment="docker",
            agent_cwd="/app",
        )

    assert events == ["firewall", "connect", "session_new"]
    mock_firewall.assert_awaited_once_with(
        mock_env,
        "agent",
        {
            "BENCHFLOW_DISALLOW_WEB_TOOLS": "1",
            "LLM_BASE_URL": "http://127.0.0.1:1234",
        },
    )
