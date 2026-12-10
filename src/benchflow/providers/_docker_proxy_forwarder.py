"""Expose a private host Unix socket only on the trial's own loopback."""

from __future__ import annotations

import asyncio
import csv
import io
import secrets
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from benchflow.sandbox.docker import DockerSandbox

# The forwarder shares main's network namespace and mounts only the socket
# inode. The proxy runtime directory, config and files stay on the host.
_SOCKET = "/benchflow-proxy.sock"
_FORWARD = """
import asyncio
from contextlib import suppress

async def copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        with suppress(OSError):
            writer.write_eof()

async def forward(reader, writer):
    try:
        upstream, proxy = await asyncio.open_unix_connection('/benchflow-proxy.sock')
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(copy(reader, proxy))
                group.create_task(copy(upstream, writer))
        finally:
            proxy.close()
            with suppress(OSError):
                await proxy.wait_closed()
    finally:
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()

async def main():
    server = await asyncio.start_server(forward, '127.0.0.1', 0)
    async with server:
        print(server.sockets[0].getsockname()[1], flush=True)
        # When the controller exits unexpectedly, the proxy socket eventually
        # stops accepting. The relay then exits and Docker removes it.
        while True:
            await asyncio.sleep(2)
            try:
                _, health = await asyncio.open_unix_connection('/benchflow-proxy.sock')
            except OSError:
                return
            health.close()

asyncio.run(main())
"""


class DockerProxyForwarder:
    def __init__(self, sandbox: DockerSandbox, path: Path) -> None:
        self.sandbox = sandbox
        self.path = path
        self.name = f"bf-proxy-{secrets.token_hex(12)}"

    async def start(self) -> str:
        from benchflow.sandbox import _metadata_helper
        from benchflow.sandbox._docker_sweep import (
            OWNED_LABEL,
            OWNED_VALUE,
            PROCESS_LABEL,
            process_token,
        )

        sandbox = self.sandbox
        main = await sandbox._main_container_id()
        if not main or sandbox._remote_daemon:
            raise RuntimeError("--secrets-file needs a local Docker sandbox.")
        call = sandbox._helper_docker
        mode = await call(
            ["inspect", "--format", "{{.HostConfig.NetworkMode}}", main], timeout=15
        )
        # A host or externally shared container namespace is not trial-private.
        network_mode = (mode.stdout or "").strip()
        if (
            mode.return_code
            or not network_mode
            or network_mode == "host"
            or network_mode.startswith(("container:", "service:"))
        ):
            raise RuntimeError(
                "--secrets-file needs a private Docker network namespace."
            )
        # Task Compose builds share this daemon and can reassign tags. The
        # metadata helper is built/pulled from pinned inputs and resolved by
        # verified content ID. Docker must never fall back to pulling by name.
        image = await _metadata_helper.ensure_image(call, sandbox._helper_daemon())
        if not await _metadata_helper._still_ours(call, image):
            raise RuntimeError("The verified proxy forwarder image is unavailable.")
        mount = io.StringIO()
        csv.writer(mount).writerow(
            ["type=bind", f"src={self.path}", f"dst={_SOCKET}", "readonly"]
        )
        result = await call(
            [
                "run",
                "--detach",
                "--rm",
                "--name",
                self.name,
                "--network",
                f"container:{main}",
                "--mount",
                mount.getvalue().strip(),
                "--label",
                f"{OWNED_LABEL}={OWNED_VALUE}",
                "--label",
                f"{PROCESS_LABEL}={process_token()}",
                "--read-only",
                "--cap-drop",
                "ALL",
                "--env",
                "DO_NOT_TRACK=1",
                "--env",
                "HARBOR_TELEMETRY=off",
                "--security-opt",
                "no-new-privileges",
                "--user",
                "65534:65534",
                "--entrypoint",
                "/usr/bin/python3",
                "--pull",
                "never",
                image,
                "-I",
                "-c",
                _FORWARD,
            ],
            timeout=180,
        )
        if result.return_code:
            raise RuntimeError(
                f"Could not start the private proxy forwarder: {result.stderr}"
            )
        async with asyncio.timeout(15):
            while True:
                logs = await call(["logs", self.name], timeout=5)
                if logs.return_code:
                    raise RuntimeError(
                        "The private proxy forwarder stopped unexpectedly."
                    )
                port = (logs.stdout or "").strip()
                if port.isascii() and port.isdecimal() and 0 < int(port) <= 65535:
                    return f"http://127.0.0.1:{port}"
                await asyncio.sleep(0.1)

    async def stop(self) -> None:
        await self.sandbox._helper_docker(
            ["stop", "--time", "0", self.name], timeout=10
        )
