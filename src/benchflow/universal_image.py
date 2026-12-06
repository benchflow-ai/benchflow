"""Pinned Agent inventory shared by the universal image and mounted runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class UniversalAgent:
    package: str
    version: str

    @property
    def package_spec(self) -> str:
        return f"{self.package}@{self.version}"

    @property
    def probe_command(self) -> str:
        return (
            "NPM_CONFIG_CACHE=/tmp/benchflow-npm-cache "
            "/opt/benchflow/node/bin/npm list -g --depth=0 "
            f"--prefix /opt/benchflow/js-agents {self.package_spec}"
        )


UNIVERSAL_AGENTS = {
    "codex-acp": UniversalAgent("@agentclientprotocol/codex-acp", "0.0.45"),
    "claude-agent-acp": UniversalAgent(
        "@agentclientprotocol/claude-agent-acp", "0.40.0"
    ),
    "opencode": UniversalAgent("@opencode/cli", "2.4.3"),
}


async def probe_universal_agent(env: Any, agent: str) -> str:
    spec = UNIVERSAL_AGENTS.get(agent)
    if spec is None:
        supported = ", ".join(sorted(UNIVERSAL_AGENTS))
        raise ValueError(
            f"Agent {agent!r} is not in the Phase 1 universal image; "
            f"choose one of {supported} in the selected BFF universal image"
        )
    result = await env.exec(spec.probe_command, timeout_sec=30, user="root")
    if result.return_code != 0:
        detail = (result.stderr or result.stdout or "no output").strip()
        raise RuntimeError(
            f"universal image is missing {agent} {spec.version}: {detail}"
        )
    return spec.version
