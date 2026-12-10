"""ACP transport bring-up and the multi-turn prompt loop.

Owns the live agent-side of a run:
    - connect_acp: spawn the agent process inside the container, wrap it in
      the ACP stdio transport, run initialize → session_new → model/effort config
    - execute_prompts: send each prompt through the session, capture the
      ACP-native trajectory, and report tool-call counts

The allowed horizontal phase imports in this refactor live here:
``from benchflow.sandbox.lockdown import build_priv_drop_cmd`` (connect_acp
wraps the agent launch command in the sandbox user's privilege-drop prefix
before handing it to the transport) and the shared timeout-env parser from
``benchflow.sandbox.process._base``. Both are single pure-function calls
with no shared state — not a coupling of concerns.

Does not own:
    - Verifier hardening or model-set authentication — see _sandbox /
      _credentials respectively
"""

import asyncio
import contextlib
import logging
import re
import shlex
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from benchflow._utils.artifact_names import agent_log_name
from benchflow._utils.reachable_write import ReachablePath
from benchflow.acp.client import ACPClient
from benchflow.acp.container_transport import ContainerTransport
from benchflow.acp.selection import selected_acp_transport
from benchflow.acp.timeout_cleanup import (
    cancel_and_drain_prompt_task,
    cancel_prompt_after_timeout,
)
from benchflow.acp.types import McpServerSpec, PromptResult
from benchflow.acp.watchdog import (
    PENDING_GRACE_MULTIPLIER,
    IdleWatchdog,
    pending_grace_from_env,
)
from benchflow.agents.codex_config import apply_codex_launch_config
from benchflow.agents.errors import AgentProtocolError, UsageLimitError
from benchflow.agents.launch_env import agent_launch_env
from benchflow.agents.protocol import ACPSessionAdapter
from benchflow.agents.providers import (
    find_provider,
    find_provider_for_bare_model,
    strip_provider_prefix,
)
from benchflow.agents.registry import (
    ACPX_KEY_PREFIX,
    AGENTS,
    OPENCODE_PROXY_PROVIDER_ID,
    routes_gemini_natively,
)
from benchflow.diagnostics import (
    AgentEffortNotOfferedError,
    AgentModelNotOfferedError,
    AgentPromptTimeoutDiagnostic,
    AgentPromptTimeoutError,
    IdleTimeoutError,
    TransportClosedDiagnostic,
    TransportClosedError,
)
from benchflow.native_harness.claude_code import THINKING_DISPLAY
from benchflow.sandbox._exec_output import diagnostic_result, exec_raw
from benchflow.sandbox.lockdown import (
    build_priv_drop_cmd,
    build_root_no_web_launch,
    enforce_agent_egress_firewall,
    no_web_root_agent,
    refuse_task_processes_before_launch,
)
from benchflow.sandbox.process._base import _timeout_sec_from_env
from benchflow.trajectories._capture import _capture_session_trajectory
from benchflow.trust.state import IngressKind, admit

# Re-exported for backwards compatibility — tests and downstream code
# import ``IdleTimeoutError`` from this module. The canonical definition
# lives in :mod:`benchflow.diagnostics` (issue #503).
__all__ = [
    "AgentPromptTimeoutError",
    "IdleTimeoutError",
    "connect_acp",
    "execute_prompts",
    "selected_acp_transport",
]

logger = logging.getLogger(__name__)


_ACP_CONNECT_MAX_RETRIES = 3
_ACP_CONNECT_BASE_DELAY = 2.0
_ACP_HANDSHAKE_TIMEOUT_ENV = "BENCHFLOW_ACP_HANDSHAKE_TIMEOUT"
_ACP_HANDSHAKE_TIMEOUT_DEFAULT_SEC = 60.0
_OPENHANDS_DISABLE_SUBAGENTS_ENV = "BENCHFLOW_OPENHANDS_DISABLE_SUBAGENTS"


def _acp_handshake_timeout_sec() -> float:
    """Effective timeout for the pre-prompt ACP handshake, in seconds.

    Agent startup cost scales with the task image — heavyweight images
    (workspace scanning, kernel prep) can push the ``initialize`` response
    past the 60s default, so operators can override it with
    ``BENCHFLOW_ACP_HANDSHAKE_TIMEOUT`` (seconds). Parsing (use-time read,
    positive-float validation, warn-and-fall-back) is shared with the other
    transport timeout knobs in :mod:`benchflow.sandbox.process._base`.
    """
    return _timeout_sec_from_env(
        _ACP_HANDSHAKE_TIMEOUT_ENV,
        _ACP_HANDSHAKE_TIMEOUT_DEFAULT_SEC,
    )


async def _prepare_openhands_direct_execution(
    env,
    *,
    agent: str,
    agent_env: dict[str, str],
) -> dict[str, str]:
    """Patch OpenHands as root before a sandbox-user privilege drop.

    OpenHands is installed as a uv tool in BenchFlow's protected tree
    (``/opt/runtime/uv-tools``, its entry point in ``/opt/runtime/bin``),
    which the sandbox user may read but not write, so the opt-in patch runs
    here as root rather than from the sandbox user's launch command.

    Apply the same narrow patch through the environment's root execution plane,
    then disable the duplicate launch-time patch for this process.  The caller's
    environment mapping is copied so recorded run provenance still reflects the
    requested opt-in value.
    """
    if agent != "openhands" or agent_env.get(_OPENHANDS_DISABLE_SUBAGENTS_ENV) != "1":
        return agent_env

    from benchflow._runtime_tree import runtime_custody_check

    # Root runs the tool's own Python, from BenchFlow's protected tree, only
    # after the tree holding it is shown root's alone (C8): never a program
    # found under a HOME (PT-R8-SIB-1).
    patch_cmd = (
        runtime_custody_check(
            ("/opt/runtime/uv-tools", "/opt/runtime/bin", "/opt/runtime/python"),
            "OpenHands' runtime",
        )
        + " && cd / && "
        "OH_BIN=/opt/runtime/bin/openhands; "
        '[ -x "$OH_BIN" ] || { echo "Cannot locate OpenHands executable" >&2; exit 127; }; '
        'OH_PY="$(dirname "$(readlink -f "$OH_BIN")")/python"; '
        'case "$OH_PY" in /opt/runtime/uv-tools/*) ;; *) '
        'echo "OpenHands tool interpreter is outside the protected tree" >&2; exit 127;; esac; '
        '[ -x "$OH_PY" ] || { '
        'echo "Cannot locate OpenHands tool interpreter" >&2; exit 127; }; '
        '"$OH_PY" -I -c \'from pathlib import Path; '
        "import openhands_cli.utils as u; "
        "p=Path(u.__file__); s=p.read_text(); "
        'old="        Tool(name=task_tool_name),\\n"; '
        'new="        # BenchFlow: delegation disabled for this run.\\n"; '
        "assert old in s or new in s; "
        "p.write_text(s.replace(old,new,1)) if old in s else None; "
        "assert new in p.read_text()'"
    )
    result = await exec_raw(env.exec, patch_cmd, user="root", timeout_sec=30)
    return_code = getattr(
        result,
        "return_code",
        getattr(result, "exit_code", 1),
    )
    if return_code != 0:
        stdout = (diagnostic_result(result).stdout.render() or "").strip()
        stderr = (diagnostic_result(result).stderr.render() or "").strip()
        detail = stderr or stdout or "no output"
        raise RuntimeError(
            "Failed to prepare OpenHands direct-execution mode as root "
            f"(exit code {return_code}): {detail[:2000]}"
        )

    launch_env = dict(agent_env)
    launch_env[_OPENHANDS_DISABLE_SUBAGENTS_ENV] = "0"
    logger.info("Prepared OpenHands direct-execution mode before privilege drop")
    return launch_env


async def _wait_for_acp_handshake(awaitable, *, phase: str):
    timeout_sec = _acp_handshake_timeout_sec()
    try:
        return await asyncio.wait_for(awaitable, timeout=timeout_sec)
    except TimeoutError as e:
        msg = f"ACP {phase} timed out after {timeout_sec:g}s before the first prompt"
        raise TransportClosedError(
            msg,
            TransportClosedDiagnostic(
                raw_message=msg,
                transport_diagnosis=f"acp_{phase}_timeout",
            ),
        ) from e


# models.dev provider inference — used when acp_model_format="provider/model"
# to reconstruct "provider/model" from a bare model name.
_MODELSDEV_PROVIDER_HEURISTICS: list[tuple[str, str]] = [
    # (substring in model name, models.dev provider ID)
    ("gemini", "google"),
    ("gemma", "google"),
    ("gpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("claude", "anthropic"),
    ("haiku", "anthropic"),
    ("sonnet", "anthropic"),
    ("opus", "anthropic"),
    ("mistral", "mistral"),
    ("codestral", "mistral"),
]


def _codex_model_name(model_id: str) -> str:
    """Return the bare model name from a Codex ACP ``model[effort]`` ID."""
    return model_id.split("[", 1)[0]


def _codex_reasoning_effort(model_id: str) -> str:
    """Return the reasoning effort suffix from a Codex ACP model ID."""
    if "[" not in model_id or not model_id.endswith("]"):
        return ""
    return model_id.rsplit("[", 1)[1][:-1]


# The requested model is not among the models the Codex session offers.
CodexModelNotOffered = AgentModelNotOfferedError


def _codex_session_model_id(
    model: str,
    session: object | None,
    reasoning_effort: str | None = None,
) -> str:
    """Map a bare Codex model to the exact ACP modelId returned by session/new.

    ``@agentclientprotocol/codex-acp`` validates ``session/set_model`` against
    model IDs shaped as ``model[reasoning-effort]``. BenchFlow's public model
    IDs stay effort-free, so use the session's advertised model state to choose
    the concrete Codex ACP ID.
    """
    state = getattr(session, "model_state", None)
    if not isinstance(state, dict):
        return model

    requested_name = _codex_model_name(model)
    # A model id's own [effort] is a request too: rc3 dropped it here
    # and ran gpt-6-astra[ultra] at medium, gpt-6.1-sol[ultra] at low.
    reasoning_effort = reasoning_effort or _codex_reasoning_effort(model) or None
    current_model = state.get("currentModelId")
    if (
        isinstance(current_model, str)
        and _codex_model_name(current_model) == requested_name
        and (
            not reasoning_effort
            or _codex_reasoning_effort(current_model) == reasoning_effort
        )
    ):
        return current_model

    available = state.get("availableModels")
    if not isinstance(available, list):
        return model
    candidates = [
        entry.get("modelId")
        for entry in available
        if isinstance(entry, dict)
        and isinstance(entry.get("modelId"), str)
        and _codex_model_name(entry["modelId"]) == requested_name
    ]
    if not candidates:
        offered = sorted(
            {
                _codex_model_name(entry["modelId"])
                for entry in available
                if isinstance(entry, dict) and isinstance(entry.get("modelId"), str)
            }
        )
        if offered:
            # Sending the name anyway gets an opaque -32603 from codex-acp,
            # and the same answer on every retry.
            raise AgentModelNotOfferedError("codex-acp", requested_name, offered)
        return model

    # A requested reasoning effort rides the codex model id: codex-acp's
    # session/set_model validates ``model[effort]`` ids, so picking the
    # matching advertised variant is the only way the run's effort reaches the
    # agent. No such variant: the model does not take that effort here, and
    # another variant would run it at an effort the run did not ask for.
    if reasoning_effort:
        for candidate in candidates:
            if _codex_reasoning_effort(candidate) == reasoning_effort:
                return candidate
        offered_efforts = list(
            dict.fromkeys(e for c in candidates if (e := _codex_reasoning_effort(c)))
        )
        raise AgentEffortNotOfferedError(
            "codex-acp", requested_name, reasoning_effort, offered_efforts
        )
    # Nothing asked: Codex's own default for the model (its pinned catalog),
    # as the native CLI would run it, then BenchFlow's levels from medium.
    from benchflow._utils.config import EFFORT_LEVELS
    from benchflow.agents.codex_models import CODEX_MODEL_EFFORTS

    default = CODEX_MODEL_EFFORTS.get(requested_name, (None, ()))[0]
    middle = EFFORT_LEVELS.index("medium")
    order = (
        default,
        *EFFORT_LEVELS[middle:],
        *reversed(EFFORT_LEVELS[:middle]),
    )
    for effort in order:
        for candidate in candidates:
            if _codex_reasoning_effort(candidate) == effort:
                return candidate
    return candidates[0]


def _format_acp_model(model: str, agent: str) -> str:
    """Format a model ID for ACP session/set_model based on agent requirements.

    NOTE on "provider/model": this is NOT a non-standard ACP method. BenchFlow
    only ever sends the standard ``session/set_model`` request (see
    ``ACPClient.set_model``). ``provider/model`` is one of three *modelId string
    formats* (``acp_model_format`` in the agent registry) describing how the
    ``modelId`` argument of that standard call must be shaped for a given agent.
    It deliberately does not appear in ``acp.meta.AGENT_METHODS``.

    Most agents expect a bare model name (e.g. "claude-sonnet-4-6").
    Agents with acp_model_format="provider/model" (e.g. opencode) need the
    models.dev provider prefix (e.g. "google/gemini-3.1-pro-preview").
    Agents with acp_model_format="registered-provider/model" (e.g. pi-acp)
    need BenchFlow's registered provider prefix preserved for custom providers
    because the launcher registers that provider key in the agent config.

    Strips benchflow's custom provider prefixes first, then re-adds the
    models.dev provider prefix when the agent requires it.
    """
    bare = strip_provider_prefix(model)
    agent_cfg = AGENTS.get(agent)
    # Gemini-native agents (Gemini CLI, Antigravity CLI) take bare Google model
    # IDs. ``google/`` is a models.dev provider prefix rather than a registered
    # BenchFlow provider, so the generic normalizer intentionally leaves it
    # alone. An acpx runtime key is only registered once resolve_agent_key has
    # run, so fall back to the wrapped agent's own entry.
    native_cfg = agent_cfg or AGENTS.get(agent.removeprefix(ACPX_KEY_PREFIX))
    if routes_gemini_natively(native_cfg) and model.startswith(
        ("google/gemini-", "google/gemma-")
    ):
        bare = model.removeprefix("google/")
    if agent_cfg and agent_cfg.acp_model_format == "registered-provider/model":
        # Proxy mode: BenchFlow's LiteLLM proxy serves the model under the alias
        # "runtime-…" (older releases: "benchflow-…"), which the pi-acp launcher
        # registers under the "litellm" provider (BENCHFLOW_PROVIDER_NAME) in
        # models.json. The alias carries no provider prefix, so sending it bare
        # leaves Pi unable to resolve it — the model calls then bypass the proxy
        # and no llm_trajectory.jsonl is written.
        # Send the registered-provider-qualified id so Pi hits the gateway route.
        if model.startswith(("runtime-", "benchflow-")):
            return f"litellm/{model}"
        return model if find_provider(model) else bare
    if not agent_cfg or agent_cfg.acp_model_format != "provider/model":
        return bare
    # LiteLLM's ``gemini/`` route (Google AI Studio) is models.dev's ``google``.
    if bare.startswith("gemini/"):
        return "google/" + bare.removeprefix("gemini/")
    # Already has a slash — assume it's provider/model already
    if "/" in bare:
        return bare
    # BenchFlow's ``<binary>-proxy`` wrapper registers the gateway alias under a
    # dedicated provider id (OPENCODE_PROXY_PROVIDER_ID) that OpenCode routes
    # through the chat-completions path. It must NOT be the built-in ``openai``
    # id: OpenCode hard-codes the Responses API there (``provider.responses(id)``)
    # which the gateway/DeepSeek cannot serve (the model call then crashes or
    # 404s with zero tool calls). Aliases are always "runtime-…" (older
    # releases: "benchflow-…").
    if bare.startswith(("runtime-", "benchflow-")):
        return f"{OPENCODE_PROXY_PROVIDER_ID}/{bare}"
    # Provider ownership lives in the registry: if a ProviderConfig claims this
    # bare model family via its declared model_prefixes, route through it
    # (e.g. mimo-v2.5 -> xiaomi, deepseek-v4-flash -> deepseek). This keeps
    # provider/model-family knowledge in the provider registry instead of
    # growing provider-specific branches in the runtime.
    registry_match = find_provider_for_bare_model(bare)
    if registry_match is not None:
        return f"{registry_match[0]}/{bare}"
    # Fallback: infer a models.dev provider for families without a registered
    # ProviderConfig (e.g. openai/anthropic/google) from the bare model name.
    m = bare.lower()
    for substring, provider in _MODELSDEV_PROVIDER_HEURISTICS:
        if substring in m:
            return f"{provider}/{bare}"
    logger.warning(
        "Cannot infer models.dev provider for %r — defaulting to anthropic/", bare
    )
    return f"anthropic/{bare}"


def _select_acp_model_id(
    model: str,
    agent: str,
    session: object | None,
    reasoning_effort: str | None = None,
) -> str:
    """Return the concrete modelId to send through ACP session/set_model."""
    formatted = _format_acp_model(model, agent)
    if agent == "codex-acp":
        return _codex_session_model_id(formatted, session, reasoning_effort)
    return formatted


def _model_selection_owned_by_env(
    agent: str,
    model: str | None,
    agent_env: dict[str, str],
    *,
    launch_config_owns_model: bool = False,
) -> bool:
    """Return True when launch/env config should own model selection.

    Custom provider runtimes such as Bedrock can expose a model ID through
    agent-native env vars (for Claude ACP this is ``ANTHROPIC_MODEL``).
    In that case ACP model configuration can be actively harmful because the
    agent may validate the model ID against its native catalog before it ever
    hits the custom provider endpoint.
    """
    if not model:
        return False
    agent_cfg = AGENTS.get(agent)
    if not agent_cfg:
        return False
    # LiteLLM routing: when the model is delivered through an agent-native env
    # var (e.g. LLM_MODEL/ANTHROPIC_MODEL + BENCHFLOW_LITELLM_MODEL_VIA_ENV)
    # the agent must not also receive ACP model config. Agents without a native
    # model env mapping (codex-acp) still need ACP configuration so they do not
    # fall back to their own defaults.
    if agent_env.get("BENCHFLOW_LITELLM_MODEL_VIA_ENV") in {"1", "true", "True"}:
        mapped_model_env = agent_cfg.env_mapping.get("BENCHFLOW_PROVIDER_MODEL")
        if mapped_model_env and agent_env.get(mapped_model_env):
            return True
        return launch_config_owns_model
    if agent_env.get("BENCHFLOW_LITELLM_MODEL_ALIAS"):
        return False
    provider = find_provider(model)
    if provider is None:
        return False
    _provider_name, provider_cfg = provider
    if provider_cfg.auth_type != "aws":
        return False
    if agent_env.get("CLAUDE_CODE_USE_BEDROCK") in {"1", "true", "True"}:
        return False
    mapped_model_env = agent_cfg.env_mapping.get("BENCHFLOW_PROVIDER_MODEL")
    if not mapped_model_env:
        return False
    override = agent_env.get(mapped_model_env)
    if not override:
        return True
    return strip_provider_prefix(model) == override


def _model_left_to_env(
    agent_cfg: object | None,
    agent_env: dict[str, str],
    model_id: str,
    offered: list[str],
) -> str | None:
    """The agent-native variable that already names a model the agent does not
    list, when the agent talks to a provider's own endpoint; else None.

    Claude Code straight against a third-party Anthropic-compatible API (MiMo,
    Kimi): the model is the provider's own id in ``ANTHROPIC_MODEL``, which is
    the adapter's ``default``, and claude-agent-acp 0.81 refuses that id as a
    value of its model option (with ``ANTHROPIC_MODEL`` set, its session lists
    no model values at all). Against Anthropic itself, or a model the agent
    lists, the option is set as before, so a model a login does not offer
    still fails as ``agent_model``.
    """
    mapping = getattr(agent_cfg, "env_mapping", None) or {}
    model_env = mapping.get("BENCHFLOW_PROVIDER_MODEL")
    if model_id in offered or not model_env:
        return None
    if agent_env.get(model_env) != model_id:
        return None
    url = agent_env.get(
        mapping.get("BENCHFLOW_PROVIDER_BASE_URL") or ""
    ) or agent_env.get("BENCHFLOW_PROVIDER_BASE_URL", "")
    host = (urlparse(url).hostname or "").lower()
    if not host or host == "anthropic.com" or host.endswith(".anthropic.com"):
        return None
    return model_env


def _resolve_acp_model_input(agent: str, model: str, agent_env: dict[str, str]) -> str:
    """Pick the model string that should be sent through ACP model config."""
    litellm_alias = agent_env.get("BENCHFLOW_LITELLM_MODEL_ALIAS")
    if litellm_alias and agent != "codex-acp":
        return litellm_alias
    agent_cfg = AGENTS.get(agent)
    if not agent_cfg:
        return model
    provider = find_provider(model)
    if provider is None:
        return model
    _provider_name, provider_cfg = provider
    if provider_cfg.auth_type != "aws":
        return model
    mapped_model_env = agent_cfg.env_mapping.get("BENCHFLOW_PROVIDER_MODEL")
    if not mapped_model_env:
        return model
    return agent_env.get(mapped_model_env, model)


def _session_config_option_ids(session: object | None) -> set[str]:
    options = getattr(session, "config_options", None)
    if not isinstance(options, (list, tuple)):
        return set()
    ids: set[str] = set()
    for option in options:
        if isinstance(option, dict) and isinstance(option.get("id"), str):
            ids.add(option["id"])
    return ids


def _resolve_acp_model_option_id(
    agent_cfg: object | None, session: object | None
) -> str | None:
    """Config option id to drive model selection — capability-first.

    The running agent's advertised ``session/new`` config options are the source
    of truth; the registry's ``acp_model_config_id`` is an override/hint. Returns
    ``None`` when no model config option applies, in which case the caller falls
    back to ``session/set_model``.

    This is what lets the ``@agentclientprotocol`` family migrate from
    ``session/set_model`` to a ``"model"`` config option with no registry
    change: a member that advertises a model option is configured through it
    automatically, while a member that does not keeps using
    ``session/set_model``.

    codex-acp is the documented exception: 1.6.0 and 1.13.1 advertise a "model" config
    option whose values reject the ``model[effort]`` ids its own
    ``session/set_model`` requires (-32602 Invalid params, verified live
    2026-08-19), so codex stays on the set_model path.
    """
    declared = getattr(agent_cfg, "acp_model_config_id", "") or ""
    if declared:
        return declared
    if getattr(agent_cfg, "name", "") == "codex-acp":
        return None
    if "model" in _session_config_option_ids(session):
        return "model"
    return None


def _config_option_current(session: object | None, config_id: str) -> str | None:
    """A config option's ``currentValue`` in the session, or None."""
    for option in getattr(session, "config_options", None) or ():
        if isinstance(option, dict) and option.get("id") == config_id:
            current = option.get("currentValue")
            return current if isinstance(current, str) else None
    return None


def _config_option_values(session: object | None, config_id: str) -> list[str]:
    """The values a ``select`` config option offers (groups flattened)."""
    for option in getattr(session, "config_options", None) or ():
        if not isinstance(option, dict) or option.get("id") != config_id:
            continue
        values: list[str] = []
        stack = list(option.get("options") or ())
        while stack:
            choice = stack.pop(0)
            if not isinstance(choice, dict):
                continue
            if isinstance(choice.get("options"), list):  # a group of choices
                stack[:0] = choice["options"]
            elif isinstance(choice.get("value"), str):
                values.append(choice["value"])
        return values
    return []


# "not available" is deliberately absent: a provider answering "model
# temporarily not available" is a transient failure that must stay retried,
# and it reads the same as a refusal.
_REFUSAL_MARKERS = ("invalid value", "not offered", "unknown model")


def _refuses_value(exc: BaseException, value: str = "") -> bool:
    """Whether an ACP error answer says the value itself was refused.

    The answer has to both read as a refusal and name the value, so a
    transient error on the same request stays the retried error it was.
    """
    if not isinstance(exc, AgentProtocolError):
        return False
    data = getattr(exc, "data", None)
    details = data.get("details") if isinstance(data, dict) else data
    text = f"{getattr(exc, 'message', '')} {details or ''}".lower()
    if value and value.lower() not in text:
        return False
    return any(marker in text for marker in _REFUSAL_MARKERS)


async def _set_acp_model(
    acp_client: ACPClient,
    *,
    agent: str,
    model_id: str,
) -> None:
    try:
        await asyncio.wait_for(acp_client.set_model(model_id), timeout=60)
        logger.info(f"Model set to: {model_id}")
    except UsageLimitError:
        raise
    except Exception as e:
        logger.error(
            "ACP session/set_model failed for agent=%s model=%s: %s",
            agent,
            model_id,
            e,
        )
        raise RuntimeError(
            f"Failed to set model {model_id!r} via ACP for agent {agent!r}: {e}"
        ) from e


async def _set_acp_config_option(
    acp_client: ACPClient,
    session: object | None,
    *,
    agent: str,
    config_id: str,
    value: str,
    label: str,
) -> Any:
    """Set one session config option; return the agent's answer."""
    option_ids = _session_config_option_ids(session)
    if option_ids and config_id not in option_ids:
        raise RuntimeError(
            f"ACP agent {agent!r} does not expose {label} config option "
            f"{config_id!r}; available options: {sorted(option_ids)!r}"
        )
    try:
        answer = await asyncio.wait_for(
            acp_client.set_config_option(config_id, value), timeout=60
        )
        logger.info(f"ACP {label} config option {config_id!r} set to: {value}")
        return answer
    except UsageLimitError:
        raise
    except Exception as e:
        logger.error(
            "ACP session/set_config_option failed for agent=%s config=%s value=%s: %s",
            agent,
            config_id,
            value,
            e,
        )
        offered = _config_option_values(session, config_id)
        if (
            label == "model"
            and offered
            and value not in offered
            and _refuses_value(e, value)
        ):
            # The agent refused a value it does not list (claude-agent-acp:
            # -32603 "Internal error" with data.details "Invalid value for
            # config option model: <value>") and will on every retry: an
            # unscored agent_model integration failure that names what it
            # offers, like codex's set_model. Anything else stays a retried
            # error: a transient failure must not become permanent.
            raise AgentModelNotOfferedError(agent, value, offered) from e
        raise RuntimeError(
            f"Failed to set ACP {label} config option {config_id!r}="
            f"{value!r} for agent {agent!r}: {e}"
        ) from e


async def _configure_acp_session(
    acp_client: ACPClient,
    session: object | None,
    *,
    agent: str,
    model: str | None,
    agent_env: dict[str, str],
    reasoning_effort: str | None,
    launch_config_owns_model: bool = False,
) -> str | None:
    """Select the session's model and effort; return the effort it applied.

    The applied effort is the session's own word where it has one: the
    ``model[effort]`` id codex-acp took (its default when none was asked
    for), or the effort option's value the agent answered with after it was
    set (an adapter may map a value onto its own scale, as the Antigravity
    shim maps ``max`` to ``high``). With the launch config owning the model
    it is the effort that config carries. None when nothing says.
    """
    agent_cfg = AGENTS.get(agent)
    effort_configured = False
    applied: str | None = None
    if agent == "codex-acp" and not reasoning_effort:
        # A model[effort] suffix or CODEX_CONFIG's model_reasoning_effort asks
        # too; the session selects that variant, never another one.
        from benchflow.effort_request import effort_request

        reasoning_effort = effort_request(agent, model, None, agent_env).launch

    if model and _model_selection_owned_by_env(
        agent,
        model,
        agent_env,
        launch_config_owns_model=launch_config_owns_model,
    ):
        # The launch config carries the effort; the session says nothing of
        # it, so applied stays unknown (never the request echoed).
        effort_configured = bool(reasoning_effort and launch_config_owns_model)
        logger.info(
            f"Skipping ACP model configuration for {agent} — launch/env config owns model selection"
        )
    elif model:
        acp_model_input = _resolve_acp_model_input(agent, model, agent_env)
        acp_model_id = _select_acp_model_id(
            acp_model_input, agent, session, reasoning_effort
        )
        model_option_id = _resolve_acp_model_option_id(agent_cfg, session)
        model_env = (
            _model_left_to_env(
                agent_cfg,
                agent_env,
                acp_model_id,
                _config_option_values(session, model_option_id),
            )
            if model_option_id
            else None
        )
        if model_env:
            logger.info(
                f"{agent} does not list model {acp_model_id!r}; leaving it to "
                f"{model_env}, which names it for the provider's own endpoint"
            )
        elif model_option_id and (
            _config_option_current(session, model_option_id) == acp_model_id
        ):
            # Already the session's model (claude-agent-acp 0.81 starts on
            # ANTHROPIC_MODEL, and refuses to set a provider's id it does not
            # list even when that id is the current one).
            logger.info(
                f"ACP model config option {model_option_id!r} is already {acp_model_id}"
            )
        elif model_option_id:
            # Capability-first: the agent advertises a model config option (or
            # the registry declares one), so configure the model through it —
            # this is how the @agentclientprotocol family is replacing
            # session/set_model, and it needs no per-agent registry change.
            await _set_acp_config_option(
                acp_client,
                session,
                agent=agent,
                config_id=model_option_id,
                value=acp_model_id,
                label="model",
            )
        elif not agent_cfg or agent_cfg.supports_acp_set_model:
            # No model config option advertised/declared — use the legacy
            # session/set_model path. Fails closed if the agent rejects it.
            await _set_acp_model(acp_client, agent=agent, model_id=acp_model_id)
        else:
            logger.info(
                f"Skipping ACP model configuration for {agent} — launch/env config owns model selection"
            )
        if agent == "codex-acp":
            # The model[effort] id the session took: codex-acp lists one per
            # level it offers and set_model refuses any other, but answers
            # with no current model to read back. What each call ran at is
            # Codex's own turn_context (effort.sent), the check on this.
            applied = _codex_reasoning_effort(acp_model_id) or None
        effort_configured = bool(reasoning_effort and applied == reasoning_effort)

    effort_config_id = getattr(agent_cfg, "acp_effort_config_id", "") or (
        "effort" if "effort" in _session_config_option_ids(session) else None
    )
    if not reasoning_effort:
        if applied is None and effort_config_id:
            applied = _config_option_current(session, effort_config_id)
        return applied
    if effort_configured:
        # The effort already rides the selected ``model[effort]`` id (codex),
        # or its launch config, so there is nothing further to configure.
        logger.info(
            f"Reasoning effort {reasoning_effort!r} applied with model selection for {agent}"
        )
        return applied
    if not effort_config_id:
        raise RuntimeError(
            f"reasoning_effort={reasoning_effort!r} was requested for agent "
            f"{agent!r}, but that agent does not declare or advertise an ACP effort config option"
        )
    answer = await _set_acp_config_option(
        acp_client,
        session,
        agent=agent,
        config_id=effort_config_id,
        value=reasoning_effort,
        label="reasoning effort",
    )
    if isinstance(answer, dict) and "configOptions" in answer:
        # The options the agent answered with (the client keeps them on the
        # session): what it set, on its own scale.
        return _config_option_current(session, effort_config_id)
    # The agent said nothing of what it set: unknown, never the request
    # echoed back. The calls say what ran.
    return None


async def _check_preinstalled_acp_launcher(
    env: Any,
    agent: str,
    agent_launch: str,
    agent_env: dict[str, str],
    sandbox_user: str | None,
    agent_cwd: str,
) -> str | None:
    """Check the launcher with shell builtins before opening a live transport."""
    config = AGENTS.get(agent)
    check = ""
    if config and agent_launch in (
        config.launch_cmd,
        config.launch_cmd + config.disallow_web_tools_launch_suffix,
        config.launch_cmd + config.disallow_hosted_search_launch_suffix,
    ):
        check = config.acp_launch_check

    wrapped = bool(check)
    launcher_name = agent
    if not wrapped:
        # A custom shell program can construct its own command at runtime.
        # Probe only a literal executable word here, without running the program.
        literal = re.match(r"(?!-)[\w./+-]+(?=\s|$)", agent_launch.lstrip())
        if literal is None:
            return None
        launcher_name = literal[0]
        executable = shlex.quote(launcher_name)
        check = f"command -v {executable}"
        if "/" in launcher_name:
            check = f"[ -x {executable} ] && [ ! -d {executable} ] && {check}"

    probe_env = {}
    if "PATH" in agent_env:
        probe_env["BF_ACP_LOOKUP_PATH"] = agent_env["PATH"]
    if sandbox_user:
        probe_env["BF_ACP_LOOKUP_HOME"] = f"/home/{sandbox_user}"
    elif "HOME" in agent_env:
        probe_env["BF_ACP_LOOKUP_HOME"] = agent_env["HOME"]
    missing = shlex.quote(f"{launcher_name}: ACP launcher not found")
    result = await exec_raw(
        env.exec,
        '(PATH="${BF_ACP_LOOKUP_PATH-${_BENCHFLOW_IMAGE_PATH-$PATH}}"; '
        'HOME="${BF_ACP_LOOKUP_HOME-$HOME}"; '
        f"{{ {check}; }} || {{ printf '%s\\n' {missing} >&2; exit 127; }})",
        cwd=agent_cwd,
        env=probe_env or None,
        timeout_sec=10,
    )
    exit_code = result.return_code
    if exit_code == 127:
        message = (
            f"--skip-agent-install requires the ACP harness for {agent!r} "
            "in the sandbox image (launcher not found). "
            "Preinstall the harness in the image or omit --skip-agent-install."
        )
        raise TransportClosedError(
            message,
            TransportClosedDiagnostic(
                raw_message=message[:500],
                process_exit_code=exit_code,
                transport_diagnosis="acp_launcher_not_found",
                stderr_snippet=diagnostic_result(result).stderr.render().strip()[:500],
            ),
        )
    if not wrapped and exit_code == 0:
        return (result.stdout or "").strip() or None
    return None


async def connect_acp(
    env,
    agent: str,
    agent_launch: str,
    agent_env: dict,
    sandbox_user: str | None,
    model: str | None,
    rollout_dir: Path,
    environment: str,
    agent_cwd: str,
    reasoning_effort: str | None = None,
    mcp_servers: list[McpServerSpec] | None = None,
    resume_session_id: str | None = None,
    *,
    skip_agent_install: bool = False,
) -> tuple[ACPClient, object, ACPSessionAdapter, str]:
    """Create ACP transport, connect, init session, and configure model/effort.

    ``resume_session_id`` opens that existing session with ``session/load``
    (a branch child resuming its parent's conversation, whose transcript the
    sandbox snapshot captured) instead of ``session/new``. An agent that does
    not advertise ``loadSession`` is refused.

    Returns ``(client, session, session_adapter, agent_name)``. ``session`` is
    the raw :class:`~benchflow.acp.session.ACPSession` (still passed to
    ``execute_prompts`` for trajectory capture and the idle watchdog).
    ``session_adapter`` is the :class:`ACPSessionAdapter` bound to ``client``;
    registering an ``on_ask_user`` handler on it is the only way a handler
    reaches the live ``session/request_permission`` path on the wire. Without
    instantiating the adapter here, every handler the kernel registers stayed
    dormant and the auto-approve policy ran unconditionally (#382 follow-up).

    ``mcp_servers`` are the task's configured MCP servers (mapped from
    ``[[sandbox.mcp_servers]]``); they are attached to the ACP session at
    ``session/new`` so the agent can reach them. ``None`` attaches none.

    Retries with exponential backoff on ConnectionError (Daytona SSH storms).
    """
    if agent == "claude-agent-acp" and mcp_servers:
        # The connector policy refused it already on a rollout's path; a
        # direct caller of connect_acp gets the same refusal.
        from benchflow.agents.claude_connector_policy import MCP_REFUSAL

        raise RuntimeError(MCP_REFUSAL)
    if skip_agent_install:
        full_path = await _check_preinstalled_acp_launcher(
            env, agent, agent_launch, agent_env, sandbox_user, agent_cwd
        )
        if environment != "docker" and full_path:
            _, *args = agent_launch.lstrip().split(maxsplit=1)
            agent_launch = " ".join([shlex.quote(full_path), *args])
            logger.info(f"Resolved agent path: {agent_launch}")
    agent_env, launch_config_owns_model = apply_codex_launch_config(
        agent,
        agent_env,
        model=model,
        reasoning_effort=reasoning_effort,
        sandboxed=bool(sandbox_user),
    )
    agent_env = await _prepare_openhands_direct_execution(
        env,
        agent=agent,
        agent_env=agent_env,
    )
    # Resolution inherited every host login to pick the route; the agent
    # process gets only the selected route's credentials.
    agent_env = agent_launch_env(agent, model, agent_env)

    # Resolve agent binary path for non-docker environments. ``command -v`` is
    # the shell's own lookup: this runs as the sandbox's default user (root),
    # and a ``which`` on the image's PATH could be the agent's (C8). It is
    # root's plumbing, so PATH is pinned; the lookup itself (a builtin, which
    # runs nothing) reads the task's PATH, kept as _BENCHFLOW_IMAGE_PATH.
    if environment != "docker" and not skip_agent_install:
        which_result = await exec_raw(
            env.exec,
            '(PATH="${_BENCHFLOW_IMAGE_PATH-$PATH}"; command -v '
            + shlex.quote(agent_launch.split()[0])
            + ")",
            timeout_sec=10,
        )
        if which_result.return_code == 0 and (which_result.stdout or "").strip():
            full_path = which_result.stdout.strip()
            parts = agent_launch.split()
            parts[0] = full_path
            agent_launch = " ".join(parts)
            logger.info(f"Resolved agent path: {agent_launch}")

    from benchflow.sandbox.process._acp_lines import line_limit

    # The legacy su -l privilege-drop route clears inherited env. Keep the
    # transport budget after that boundary for every spelling or custom shim.
    agent_launch = (
        f"export BENCHFLOW_ACP_LINE_LIMIT={line_limit() or 0}; {agent_launch}"
    )

    from benchflow.agents.visible_runtime import visible_env, visible_launch

    agent_launch = visible_launch(agent_launch)
    if sandbox_user:
        agent_launch = build_priv_drop_cmd(agent_launch, sandbox_user)
        logger.info(f"Agent sandboxed as: {sandbox_user}")
    elif no_web_root_agent(sandbox_user, agent_env):
        # Held under no-web as root: its group is what the
        # uid firewall matches, and it cannot change the rules.
        agent_launch = build_root_no_web_launch(agent_launch)
        logger.info("Agent runs as root under the no-web policy (restricted launch)")

    # R1: main is quiet before the agent's process starts, under a
    # policy whose firewall holds only the agent.
    await refuse_task_processes_before_launch(env, agent_env)
    # The agent's uid firewall (no-web, denylist) goes in before its process
    # starts, as the native harness's does: from its first instruction the
    # agent reaches only what the policy allows, and a firewall that cannot
    # go in means the agent never starts.
    await enforce_agent_egress_firewall(env, sandbox_user, agent_env)

    acp_client: ACPClient | None = None
    session: object | None = None
    agent_name = agent
    # Pin the log directory once, including across connection retries.
    agent_log = ReachablePath.rollout(rollout_dir, "agent") / agent_log_name(agent)
    agent_log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(_ACP_CONNECT_MAX_RETRIES + 1):
        if attempt > 0:
            delay = _ACP_CONNECT_BASE_DELAY * (2 ** (attempt - 1))
            logger.info(
                f"ACP connect retry {attempt}/{_ACP_CONNECT_MAX_RETRIES} after {delay:.0f}s"
            )
            await asyncio.sleep(delay)

        try:
            # The sandbox owns its transport: it knows how to reach into
            # itself, so there is no provider-name branch here. Backends with
            # no live-process transport raise an actionable NotImplementedError
            # from BaseSandbox.live_process rather than silently receiving
            # another backend's transport (Modal previously fell through to
            # DaytonaProcess and failed deep inside SSH setup).
            admission = admit(env, "main", IngressKind.AGENT_LAUNCH)
            live_proc = await env.live_process(agent=agent, admission=admission)

            transport = ContainerTransport(
                container_process=live_proc,
                command=agent_launch,
                env=visible_env(agent_env),
                cwd=agent_cwd,
                agent_log_path=agent_log,
            )
            agent_config = AGENTS.get(agent)
            acp_client = ACPClient(
                transport,
                subagent_transcript=bool(
                    agent_config and agent_config.acp_subagent_transcript
                ),
                typed_failures=bool(getattr(agent_config, "acp_typed_failures", False)),
                # The pinned adapter forwards these SDK options on both new
                # and resumed sessions. Set only display: retain the agent's
                # adaptive/disabled mode and any MAX_THINKING_TOKENS budget.
                # The native harness passes the same display to print mode.
                session_meta=(
                    {
                        "claudeCode": {
                            "options": {
                                "extraArgs": {"thinking-display": THINKING_DISPLAY}
                            }
                        }
                    }
                    if agent == "claude-agent-acp"
                    else None
                ),
            )
            await acp_client.connect()

            init_result = await _wait_for_acp_handshake(
                acp_client.initialize(),
                phase="initialize",
            )
            agent_name = (
                init_result.agent_info.name if init_result.agent_info else agent
            )
            logger.info(f"ACP agent: {agent_name}")

            if resume_session_id is not None:
                capabilities = getattr(init_result, "agent_capabilities", None)
                if not getattr(capabilities, "load_session", False):
                    raise RuntimeError(
                        f"{agent_name} does not advertise loadSession, so a branch "
                        "child cannot resume the parent's conversation; branch "
                        "without resume_session (fresh sessions)"
                    )
                session = await _wait_for_acp_handshake(
                    acp_client.session_load(
                        resume_session_id, cwd=agent_cwd, mcp_servers=mcp_servers
                    ),
                    phase="session_load",
                )
                # (events, tool calls) the load replayed: the caller skips
                # them, as they belong to the resumed conversation's prefix.
                session.replayed_prefix = (
                    len(_capture_session_trajectory(session)),
                    len(session.tool_calls),
                )
            else:
                session = await _wait_for_acp_handshake(
                    acp_client.session_new(cwd=agent_cwd, mcp_servers=mcp_servers),
                    phase="session_new",
                )
            logger.info(f"Session: {session.session_id}")
            break
        except ConnectionError as e:
            # Close the failed client before retrying
            if acp_client:
                with contextlib.suppress(Exception):
                    await acp_client.close()
                acp_client = None
            if (
                skip_agent_install
                and isinstance(e, TransportClosedError)
                and e.diagnostic.process_exit_code == 127
            ):
                raise TransportClosedError(
                    f"--skip-agent-install requires the ACP harness for {agent!r} "
                    "in the sandbox image (agent launch exited 127). "
                    "Preinstall the harness in the image or omit --skip-agent-install.",
                    e.diagnostic,
                ) from e
            if attempt == _ACP_CONNECT_MAX_RETRIES:
                raise
            logger.warning(f"ACP connect failed (attempt {attempt + 1}): {e}")
            continue
        except Exception:
            # Non-retryable error — close client to prevent leak
            if acp_client:
                with contextlib.suppress(Exception):
                    await acp_client.close()
            raise

    if acp_client is None or session is None:
        raise RuntimeError("ACP connection did not initialize")

    try:
        session.effort_applied = await _configure_acp_session(
            acp_client,
            session,
            agent=agent,
            model=model,
            agent_env=agent_env,
            reasoning_effort=reasoning_effort,
            launch_config_owns_model=launch_config_owns_model,
        )
    except Exception:
        with contextlib.suppress(Exception):
            await acp_client.close()
        raise

    session_adapter = ACPSessionAdapter(acp_client)
    return acp_client, session, session_adapter, agent_name


# One watchdog poll (at most 30 s) plus margin: the watchdog reports silence
# before the transport guard would.
_SILENCE_GUARD_SLACK_SEC = 60


def transport_silence_budget(
    timeout: int, idle_timeout: int | None, pending_tool_grace: int | None = None
) -> int:
    """The longest silence a prompt allows its transport, plus one poll.

    With the idle watchdog on, a pending tool call defers the idle abort for
    its grace: ``pending_tool_grace`` when given, else
    BENCHFLOW_AGENT_PENDING_TOOL_GRACE_SEC, else ``PENDING_GRACE_MULTIPLIER``
    idle budgets (acp/watchdog.py). A silent tool call may legitimately run
    that long, and silence up to the idle budget is always allowed, so the read
    guard covers the longer of the two and must not cut either first (#1143).
    Without the watchdog the wall budget decides. A long guard is safe because
    a closed Daytona websocket fails the read at once (DaytonaPtyProcess), not
    at the guard.
    """
    if idle_timeout is None:
        return timeout + _SILENCE_GUARD_SLACK_SEC
    grace = (
        pending_tool_grace
        if pending_tool_grace is not None
        else pending_grace_from_env()
    )
    if grace is None:
        grace = PENDING_GRACE_MULTIPLIER * idle_timeout
    return max(grace, idle_timeout) + _SILENCE_GUARD_SLACK_SEC


async def execute_prompts(
    acp_client: ACPClient,
    session,
    prompts: list[str],
    timeout: int,
    idle_timeout: int | None = None,
    pending_tool_grace: int | None = None,
    on_deadline: Callable[[], Awaitable[Any]] | None = None,
) -> tuple[list[dict], int]:
    """Send prompts via ACP and capture trajectory. Return (trajectory, n_tool_calls).

    timeout      — wall-clock budget for each prompt (full agent budget).
    idle_timeout — abort the prompt if no tool call or message arrives for
                   this many seconds. Catches agents that hung silently while
                   the agent process is still alive (e.g. gemini-cli not
                   responding). None disables idle detection.
    pending_tool_grace — seconds a silent pending tool call may defer the
                   idle abort; None reads BENCHFLOW_AGENT_PENDING_TOOL_GRACE_SEC,
                   else 3x idle_timeout (IdleWatchdog).
    on_deadline  — the stop's first step when a budget ends the prompt: the
                   trial's model gate, awaited before the agent is
                   asked to stop.

    The transport's read guard is raised to the silence this call allows
    plus one watchdog poll, so the watchdog, not a fixed transport timeout,
    decides when silence is too long (#1143): see
    :func:`transport_silence_budget`.
    """
    expect_silence = getattr(acp_client, "expect_silence", None)
    if callable(expect_silence):
        expect_silence(
            timeout + _SILENCE_GUARD_SLACK_SEC
            if callable(getattr(session, "model_request_activity", None))
            else transport_silence_budget(timeout, idle_timeout, pending_tool_grace)
        )
    for i, prompt in enumerate(prompts):
        logger.info(
            f"Prompt {i + 1}/{len(prompts)}: {(prompt or '<instruction.md>')[:80]}..."
        )
        session.record_user_prompt(prompt)
        if idle_timeout is None:
            try:
                prompt_result = await _prompt_with_wall_clock_budget(
                    acp_client, session, prompt, timeout, on_deadline=on_deadline
                )
            except AgentPromptTimeoutError as e:
                e.executed_prompts = prompts[: i + 1]
                raise
        else:
            try:
                prompt_result = await _prompt_with_idle_watchdog(
                    acp_client,
                    session,
                    prompt,
                    timeout,
                    idle_timeout,
                    pending_tool_grace=pending_tool_grace,
                    on_deadline=on_deadline,
                )
            except AgentPromptTimeoutError as e:
                e.executed_prompts = prompts[: i + 1]
                raise
        session.mark_prompt_end()
        # SDK ``PromptResponse.stop_reason`` is a plain string (e.g. "end_turn").
        logger.info(
            f"  → {prompt_result.stop_reason}, "
            f"{len(session.tool_calls)} total tool calls"
        )
    trajectory = _capture_session_trajectory(session)
    return trajectory, len(session.tool_calls)


def _agent_prompt_timeout_error(session, timeout: int) -> AgentPromptTimeoutError:
    session.mark_prompt_end()
    pending_tool_call_ids = session.pending_tool_call_ids()
    terminal_complete = not pending_tool_call_ids
    session.record_agent_timeout(
        timeout_sec=float(timeout),
        pending_tool_call_ids=pending_tool_call_ids,
        terminal_trajectory_complete=terminal_complete,
    )
    diagnostic = AgentPromptTimeoutDiagnostic(
        timeout_sec=float(timeout),
        n_tool_calls=len(session.tool_calls),
        pending_tool_call_ids=pending_tool_call_ids,
        terminal_event_recorded=True,
        terminal_trajectory_complete=terminal_complete,
    )
    return AgentPromptTimeoutError(
        f"Agent prompt exceeded wall-clock budget {timeout}s",
        trajectory=_capture_session_trajectory(session),
        diagnostic=diagnostic,
    )


async def _timed_prompt(
    acp_client: ACPClient, prompt: str
) -> tuple[PromptResult, float]:
    """Record completion in the prompt task, before a delayed observer runs."""
    result = await acp_client.prompt(prompt)
    return result, asyncio.get_running_loop().time()


def _completed_prompt_result(
    prompt_task: asyncio.Task[tuple[PromptResult, float]],
    session,
    *,
    deadline: float,
    timeout: int,
) -> PromptResult:
    """A delayed watchdog must distinguish late completion from late observation."""
    result, completed_at = prompt_task.result()
    if completed_at > deadline:
        raise _agent_prompt_timeout_error(session, timeout)
    return result


async def _prompt_with_wall_clock_budget(
    acp_client: ACPClient,
    session,
    prompt: str,
    timeout: int,
    *,
    on_deadline: Callable[[], Awaitable[Any]] | None = None,
):
    """Run a prompt until either it finishes or BenchFlow's budget expires."""
    deadline = asyncio.get_running_loop().time() + timeout
    prompt_task = asyncio.create_task(_timed_prompt(acp_client, prompt))
    cleanup_attempted = False
    try:
        done, _pending = await asyncio.wait({prompt_task}, timeout=timeout)
        if done:
            return _completed_prompt_result(
                prompt_task, session, deadline=deadline, timeout=timeout
            )
        cleanup_attempted = True
        if await cancel_prompt_after_timeout(
            acp_client, prompt_task, before_cancel=on_deadline
        ):
            raise _agent_prompt_timeout_error(session, timeout)
        raise TimeoutError(f"Agent prompt exceeded wall-clock budget {timeout}s")
    finally:
        if not prompt_task.done() and not cleanup_attempted:
            cleanup_attempted = True
            await cancel_and_drain_prompt_task(prompt_task)


async def _prompt_with_idle_watchdog(
    acp_client: ACPClient,
    session,
    prompt: str,
    timeout: int,
    idle_timeout: int,
    *,
    pending_tool_grace: int | None = None,
    on_deadline: Callable[[], Awaitable[Any]] | None = None,
):
    """Run one ACP prompt with wall-clock and idle-watchdog budgets."""
    prompt_task = asyncio.create_task(_timed_prompt(acp_client, prompt))
    cleanup_attempted = False
    loop = asyncio.get_running_loop()
    watchdog = IdleWatchdog.start(
        session,
        idle_timeout_sec=idle_timeout,
        wall_timeout_sec=timeout,
        now=loop.time(),
        pending_grace_sec=pending_tool_grace,
    )

    try:
        while not prompt_task.done():
            # Wake on completion, not only at the next poll: with the default
            # 600 s idle budget a poll is 30 s, which would otherwise be added
            # to every prompt's agent time. Nor past the wall clock's deadline
            # the agent gets its budget, never up to a poll more.
            await asyncio.wait(
                {prompt_task},
                timeout=min(
                    watchdog.poll_interval_sec,
                    max(0.0, watchdog.deadline - loop.time()),
                ),
            )
            if prompt_task.done():
                break
            now = loop.time()
            watchdog.observe(session, now=now)
            if watchdog.idle_expired(now):
                error = watchdog.timeout_error(session, now=now)
                cleanup_attempted = True
                await cancel_prompt_after_timeout(
                    acp_client, prompt_task, before_cancel=on_deadline
                )
                raise error
            if watchdog.wall_clock_expired(now):
                cleanup_attempted = True
                if await cancel_prompt_after_timeout(
                    acp_client, prompt_task, before_cancel=on_deadline
                ):
                    raise _agent_prompt_timeout_error(session, timeout)
                raise TimeoutError(
                    f"Agent prompt exceeded wall-clock budget {timeout}s"
                )

        return _completed_prompt_result(
            prompt_task, session, deadline=watchdog.deadline, timeout=timeout
        )
    finally:
        # Always cancel + drain the prompt task on exit, including the
        # external-cancellation path (CancelledError from sleep). Bound the
        # drain so a non-cooperative Daytona/ACP read cannot hide the watchdog
        # timeout forever; cleanup will tear down the live process.
        if not prompt_task.done() and not cleanup_attempted:
            cleanup_attempted = True
            await cancel_and_drain_prompt_task(prompt_task)
