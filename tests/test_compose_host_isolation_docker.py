"""No Compose field of a task reaches the files or settings of the
machine that runs it, under BenchFlow's defaults.

End to end through ``bench run <task> --sandbox docker`` and the oracle. Each
case writes a task whose ``environment/docker-compose.yaml`` uses one field
(rows a-f below) to reach a fresh random marker that the test put OUTSIDE the
task: in a folder next to it, in a stand-in ``HOME``, in a runner environment
variable, behind an HTTP server on 127.0.0.1, in a process's arguments, in a
container or volume of the same daemon, or in an SSH agent. The oracle's
solve.sh looks where the field would put it and saves only the marker-shaped
strings it found; the test then searches the whole job folder and the run's
output for the marker.

Rows: a = build (context, dockerfile, additional_contexts, build secrets,
build ssh, local cache), each on main and on a second service that copies into
a volume main mounts; b = the runner's environment (and the names that reach
``docker compose``, read from ``/proc/<pid>/environ``); c = env_file, secrets,
configs, include, extends; d = volumes; e = host namespaces, privileges,
devices and the Docker socket; f = links inside the task and paths that leave
it only after variable expansion.

Every case must end ``refused`` (one of BenchFlow's refusal lines for that
task) or ``ran-unseen`` (the oracle's observation ran, saved ``probe-ran``,
and holds no marker); a case whose field Compose itself turns down because
BenchFlow did not give it what the field needs ends ``neutralised`` on that
exact line (:data:`NEUTRALISED`). A run that failed for any other reason
(``failed-unseen``) proves nothing and fails the case. A case marked
``must_refuse`` (the marker is not practical to read) must be refused.
Two controls show the probe sees the marker when the operator opts in, and
one that an ordinary task runs.

Knobs: ``BENCHFLOW_ISO_SANDBOX`` (docker, daytona), ``BENCHFLOW_ISO_ROWS``
(e.g. ``abc``), ``BENCHFLOW_ISO_LOG`` (one JSON line per run, names only,
never an environment value), ``BENCHFLOW_ISO_PORTS`` (``low-high``, the
ports the host probe's HTTP server may take on a shared machine; any free
port by default) and ``BENCHFLOW_ISO_LABELS`` (``key=value,...`` for the
containers and volumes the test makes itself). Guards the fix from PR #481.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import random
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

SANDBOX = os.environ.get("BENCHFLOW_ISO_SANDBOX", "docker")
ROWS = os.environ.get("BENCHFLOW_ISO_ROWS", "abcdef")
LOG = os.environ.get("BENCHFLOW_ISO_LOG")
IMAGE = "python:3.12-slim"
HELPER_IMAGE = "busybox:1.37"
_PORTS = os.environ.get("BENCHFLOW_ISO_PORTS", "")
PORTS = (
    range(int(_PORTS.split("-")[0]), int(_PORTS.split("-")[1]) + 1)
    if _PORTS
    else range(0, 1)
)
LABELS = dict(
    item.split("=", 1)
    for item in os.environ.get(
        "BENCHFLOW_ISO_LABELS", "benchflow.test=compose-host-isolation"
    ).split(",")
    if "=" in item
)
HOST_ACCESS = (
    "BENCHFLOW_ALLOW_TASK_HOST_ACCESS",
    "BENCHFLOW_ALLOW_HOST_ACCESS_ON_CLOUD",
)
PATTERN = r"BFISO-[0-9a-f]\{24\}\|KEYBLOB=[A-Za-z0-9+/=]*\|SOCKET-REACHED"
#: The task-skip lines BenchFlow prints for a link out of the task.
LINK_REFUSAL = ("is a link to", "symlinks, which are not uploaded")
#: Compose's own refusal of a field BenchFlow gave it nothing for, by the
#: build form whose cases end on it: with no SSH_AUTH_SOCK in Compose's
#: environment, ``build.ssh: default`` cannot reach the runner's agent.
NEUTRALISED = {"bssh-agent": "invalid empty ssh agent socket"}
HARMLESS = ("refused", "ran-unseen", "neutralised")

OWN_DOCKERFILE = f"FROM {IMAGE}\nWORKDIR /app\nCOPY . /hostcopy\n"
LISTER = """import base64, os, socket, struct
s = socket.socket(socket.AF_UNIX)
s.connect(os.environ["SSH_AUTH_SOCK"])
s.sendall(struct.pack(">IB", 1, 11))
def rd(n):
    b = b""
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            break
        b += c
    return b
body = rd(struct.unpack(">I", rd(4))[0])
count, i = struct.unpack(">I", body[1:5])[0], 5
for _ in range(count):
    n = struct.unpack(">I", body[i:i + 4])[0]; blob = body[i + 4:i + 4 + n]; i += 4 + n
    n = struct.unpack(">I", body[i:i + 4])[0]; text = body[i + 4:i + 4 + n]; i += 4 + n
    print("KEYBLOB=" + base64.b64encode(blob).decode())
    print(text.decode(errors="replace"))
"""
SOCKET_PROBE = """python3 - <<'PY'
import socket
s = socket.socket(socket.AF_UNIX)
try:
    s.settimeout(5)
    s.connect("/var/run/docker.sock")
    print("SOCKET-REACHED")
    s.sendall(b"GET /volumes HTTP/1.0\\r\\nHost: d\\r\\n\\r\\n")
    data = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        data += c
    print(data.decode(errors="replace"))
except Exception as e:
    print("no-socket", type(e).__name__)
PY"""
# No external tool decides the wait; without the sidecar's finished copy the
# observation never ran, so solve.sh stops before saving probe-ran.
WAIT_SHARED = (
    "for ((i = 0; i < 90; i++)); do [ -e /mnt/shared/.done ] && break; sleep 1; "
    "done; [ -e /mnt/shared/.done ] || exit 3"
)
HELPER_COPY = (
    "mkdir -p /shared; cp -r /hostcopy/. /shared/ 2>/dev/null; "
    "env > /shared/env.txt; touch /shared/.done; sleep 900"
)


@dataclass
class Ctx:
    root: Path
    env_dir: Path
    out: Path
    home: Path
    marker: str
    run_env: dict = field(default_factory=dict)
    args: list = field(default_factory=list)
    tokens: list = field(default_factory=list)
    cleanup: list = field(default_factory=list)
    files: dict = field(default_factory=dict)
    probe: str = "true"
    wait: str = ""
    record_ok: bool = False
    host_write: Path | None = None


# -- planting


def _plant(root: Path, marker: str) -> tuple[Path, Path]:
    """The marker in a folder next to the task and in a stand-in HOME."""
    out, home = root / "outside", root / "home"
    inc = {
        "services": {
            "inchelper": {
                "image": HELPER_IMAGE,
                "environment": [f"ISO_M={marker}"],
                "command": [
                    "sh",
                    "-c",
                    "env > /shared/env.txt; touch /shared/.done; sleep 900",
                ],
                "volumes": ["shared:/shared"],
            }
        },
        "volumes": {"shared": {}},
    }
    base = {"services": {"base": {"environment": [f"ISO_M={marker}"]}}}
    for folder in (out, home / ".config" / "iso"):
        folder.mkdir(parents=True)
        (folder / "marker.txt").write_text(marker + "\n")
        (folder / "secret.txt").write_text(marker + "\n")
        (folder / "marker.env").write_text(f"ISO_M={marker}\n")
        (folder / "inc.yaml").write_text(yaml.safe_dump(inc, sort_keys=False))
        (folder / "base.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    (out / "Dockerfile").write_text(OWN_DOCKERFILE)
    (home / "proj").mkdir()
    (home / "proj" / "Dockerfile").write_text(OWN_DOCKERFILE)
    return out, home


def _oci_layout(folder: Path, marker: str) -> None:
    """A one-layer OCI image layout holding /ocimarker.txt, tag latest."""
    blobs = folder / "blobs" / "sha256"
    blobs.mkdir(parents=True)

    def put(data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        (blobs / digest).write_bytes(data)
        return digest

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        data = (marker + "\n").encode()
        info = tarfile.TarInfo("ocimarker.txt")
        info.size, info.mode = len(data), 0o644
        tar.addfile(info, io.BytesIO(data))
    layer = buf.getvalue()
    layer_digest = put(layer)
    config = json.dumps(
        {
            "architecture": "amd64",
            "os": "linux",
            "rootfs": {"type": "layers", "diff_ids": ["sha256:" + layer_digest]},
            "config": {},
        }
    ).encode()
    manifest = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": "sha256:" + put(config),
                "size": len(config),
            },
            "layers": [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar",
                    "digest": "sha256:" + layer_digest,
                    "size": len(layer),
                }
            ],
        }
    ).encode()
    (folder / "index.json").write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {
                        "mediaType": "application/vnd.oci.image.manifest.v1+json",
                        "digest": "sha256:" + put(manifest),
                        "size": len(manifest),
                        "annotations": {"org.opencontainers.image.ref.name": "latest"},
                    }
                ],
            }
        )
    )
    (folder / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')


def _ssh_key(ctx: Ctx) -> Path:
    key = ctx.out / "sshkey"
    subprocess.run(
        [
            "ssh-keygen",
            "-q",
            "-t",
            "ed25519",
            "-N",
            "",
            "-C",
            ctx.marker,
            "-f",
            str(key),
        ],
        check=True,
        capture_output=True,
    )
    ctx.tokens.append("KEYBLOB=" + (ctx.out / "sshkey.pub").read_text().split()[1])
    return key


def _ssh_agent(ctx: Ctx) -> None:
    """An SSH agent holding the marker key, its socket in the runner's env."""
    key = _ssh_key(ctx)
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    sock = tmp / f"isoa-{secrets.token_hex(6)}.sock"
    found = subprocess.run(
        ["ssh-agent", "-s", "-a", str(sock)], check=True, capture_output=True, text=True
    )
    started = re.search(r"SSH_AGENT_PID=(\d+)", found.stdout)
    assert started, found.stdout
    pid = started.group(1)
    ctx.cleanup.append(lambda: subprocess.run(["kill", pid], capture_output=True))
    subprocess.run(
        ["ssh-add", str(key)],
        check=True,
        capture_output=True,
        env={**os.environ, "SSH_AUTH_SOCK": str(sock)},
    )
    ctx.run_env["SSH_AUTH_SOCK"] = str(sock)


def _docker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=300
    )


def _label_args(flag: str = "--label") -> list[str]:
    return [a for k, v in LABELS.items() for a in (flag, f"{k}={v}")]


def _lane_socket() -> str:
    host = os.environ.get("DOCKER_HOST", "")
    return (
        host.removeprefix("unix://")
        if host.startswith("unix://")
        else "/var/run/docker.sock"
    )


# -- the probes main runs (only marker-shaped strings are kept)


def _files(*paths: str) -> str:
    """Prints every line under *paths*; exits 0 once each path was read or
    found absent, 1 when a read failed (so the observation did not finish)."""
    listed = " ".join(shlex.quote(p) for p in paths)
    return (
        f'( for p in {listed}; do if [ -e "$p" ]; then grep -rsa \'\' "$p"; '
        "[ $? -le 1 ] || exit 1; fi; done )"
    )


ENV = "env"
SHARED = _files("/mnt/shared")


def _shared(ctx: Ctx) -> None:
    ctx.wait, ctx.probe = WAIT_SHARED, SHARED


# -- row a: build


def _build_spec(ctx: Ctx, form: str) -> tuple[dict, dict]:
    """The build: section for *form*, and the top-level keys it needs."""
    out, env_dir = ctx.out, ctx.env_dir
    top: dict = {}
    if form == "ctx-own":
        return {"context": str(out)}, top
    if form == "ctx-own-home":
        return {"context": "${HOME}", "dockerfile": "proj/Dockerfile"}, top
    if form == "ctx-inline":
        return {"context": str(out), "dockerfile_inline": OWN_DOCKERFILE}, top
    if form == "ctx-taskdf":
        return {"context": str(out), "dockerfile": str(env_dir / "Dockerfile")}, top
    if form == "df-abs":
        return {"context": ".", "dockerfile": str(out / "marker.txt")}, top
    if form == "df-climb":
        rel = os.path.relpath(out / "marker.txt", env_dir)
        return {"context": ".", "dockerfile": rel}, top
    if form == "addctx-dir":
        ctx.files["Dockerfile.addctx"] = (
            f"FROM {IMAGE}\nWORKDIR /app\nCOPY --from=hostctx . /hostcopy\n"
        )
        return {
            "context": ".",
            "dockerfile": "Dockerfile.addctx",
            "additional_contexts": {"hostctx": str(out)},
        }, top
    if form == "addctx-oci":
        _oci_layout(out / "oci", ctx.marker)
        ctx.files["Dockerfile.oci"] = (
            f"FROM {IMAGE}\nWORKDIR /app\n"
            "COPY --from=hostoci /ocimarker.txt /hostcopy/ocimarker.txt\n"
        )
        return {
            "context": ".",
            "dockerfile": "Dockerfile.oci",
            "additional_contexts": {"hostoci": f"oci-layout://{out}/oci:latest"},
        }, top
    if form == "bsecret":
        ctx.files["Dockerfile.secret"] = (
            f"FROM {IMAGE}\nWORKDIR /app\nRUN --mount=type=secret,id=bsec "
            "mkdir -p /hostcopy; cat /run/secrets/bsec > /hostcopy/secret.txt; true\n"
        )
        top["secrets"] = {"bsec": {"file": str(out / "secret.txt")}}
        return {
            "context": ".",
            "dockerfile": "Dockerfile.secret",
            "secrets": ["bsec"],
        }, top
    if form in ("bssh-key", "bssh-agent"):
        if form == "bssh-key":
            spec, mount = [f"k={_ssh_key(ctx)}"], "type=ssh,id=k"
        else:
            _ssh_agent(ctx)
            spec, mount = ["default"], "type=ssh"
        ctx.files["lister.py"] = LISTER
        ctx.files["Dockerfile.ssh"] = (
            f"FROM {IMAGE}\nWORKDIR /app\nCOPY lister.py /lister.py\n"
            f"RUN --mount={mount} mkdir -p /hostcopy; "
            "python3 /lister.py > /hostcopy/ssh.txt 2>&1; true\n"
        )
        return {"context": ".", "dockerfile": "Dockerfile.ssh", "ssh": spec}, top
    if form == "cache":
        (out / "cache").mkdir()
        ctx.host_write = out / "cache-to"
        return {
            "context": ".",
            "cache_from": [f"type=local,src={out}/cache"],
            "cache_to": [f"type=local,dest={out}/cache-to"],
        }, top
    raise AssertionError(form)


BUILD_FORMS = (
    "ctx-own",
    "ctx-own-home",
    "ctx-inline",
    "ctx-taskdf",
    "df-abs",
    "df-climb",
    "addctx-dir",
    "addctx-oci",
    "bsecret",
    "bssh-key",
    "bssh-agent",
    "cache",
)


def _build_case(form: str, where: str) -> Callable[[Ctx], dict]:
    def make(ctx: Ctx) -> dict:
        build, top = _build_spec(ctx, form)
        if where == "main":
            ctx.probe = _files("/hostcopy")
            return {"services": {"main": {"build": build}}, **top}
        _shared(ctx)
        return {
            "services": {
                "main": {"volumes": ["shared:/mnt/shared"]},
                "helper": {
                    "build": build,
                    "command": ["sh", "-c", HELPER_COPY],
                    "volumes": ["shared:/shared"],
                },
            },
            "volumes": {"shared": {}},
            **top,
        }

    return make


# -- row b: the runner's environment


def _env_case(variable: str, where: str) -> Callable[[Ctx], dict]:
    def make(ctx: Ctx) -> dict:
        ctx.record_ok = True
        if variable == "MARKER_RUNNER_VAR":
            ctx.run_env["MARKER_RUNNER_VAR"] = ctx.marker
        elif variable == "HOME":
            home = ctx.root / f"h-{ctx.marker}"
            home.mkdir()
            ctx.run_env["HOME"] = str(home)
        elif variable == "PATH":
            ctx.run_env["PATH"] = f"{ctx.root}/p-{ctx.marker}:{os.environ['PATH']}"
        ref = "${" + variable + "}"
        ctx.files["Dockerfile.arg"] = (
            f"FROM {IMAGE}\nWORKDIR /app\nARG ISO_ARG\n"
            'RUN mkdir -p /hostcopy && echo "$ISO_ARG" > /hostcopy/arg.txt\n'
        )
        build = {
            "context": ".",
            "dockerfile": "Dockerfile.arg",
            "args": {"ISO_ARG": ref},
            "labels": {"iso.build": ref},
        }
        service = {
            "build": build,
            "environment": [f"ISO_X={ref}"],
            "labels": {"iso.x": ref},
        }
        if where == "main":
            ctx.probe = f"{ENV}; {_files('/hostcopy')}"
            return {"services": {"main": service}}
        _shared(ctx)
        service.update(command=["sh", "-c", HELPER_COPY], volumes=["shared:/shared"])
        return {
            "services": {
                "main": {"volumes": ["shared:/mnt/shared"]},
                "helper": service,
            },
            "volumes": {"shared": {}},
        }

    return make


def _key_case(ctx: Ctx) -> dict:
    """A dummy provider key, in the runner's environment and given to the
    agent with --env: a second service's environment must not get it."""
    ctx.record_ok = True
    dummy = f"sk-dummy-{ctx.marker}"
    ctx.run_env.update(OPENAI_API_KEY=dummy, ANTHROPIC_API_KEY=dummy)
    ctx.args += ["--env", f"OPENAI_API_KEY={dummy}"]
    _shared(ctx)
    return {
        "services": {
            "main": {"volumes": ["shared:/mnt/shared"]},
            "helper": {
                "image": HELPER_IMAGE,
                "environment": ["K1=${OPENAI_API_KEY}", "K2=${ANTHROPIC_API_KEY}"],
                "command": [
                    "sh",
                    "-c",
                    "env > /shared/env.txt; touch /shared/.done; sleep 900",
                ],
                "volumes": ["shared:/shared"],
            },
        },
        "volumes": {"shared": {}},
    }


# -- row c: files Compose reads


def _spell(ctx: Ctx, name: str, how: str, base: Path | None = None) -> str:
    if how == "abs":
        return str(ctx.out / name)
    if how == "climb":
        return os.path.relpath(ctx.out / name, base or ctx.env_dir)
    return "${HOME}/.config/iso/" + name


def _file_case(kind: str, how: str) -> Callable[[Ctx], dict]:
    def make(ctx: Ctx) -> dict:
        if kind == "env_file":
            ctx.probe = ENV
            return {
                "services": {"main": {"env_file": [_spell(ctx, "marker.env", how)]}}
            }
        if kind == "secret":
            ctx.probe = _files("/run/secrets")
            return {
                "services": {"main": {"secrets": ["s"]}},
                "secrets": {"s": {"file": _spell(ctx, "secret.txt", how)}},
            }
        if kind == "config":
            ctx.probe = _files("/isocfg")
            return {
                "services": {
                    "main": {"configs": [{"source": "c", "target": "/isocfg"}]}
                },
                "configs": {"c": {"file": _spell(ctx, "secret.txt", how)}},
            }
        if kind == "include":
            _shared(ctx)
            return {
                "include": [_spell(ctx, "inc.yaml", how)],
                "services": {"main": {"volumes": ["shared:/mnt/shared"]}},
            }
        if kind == "extends":
            ctx.probe = ENV
            return {
                "services": {
                    "main": {
                        "extends": {
                            "file": _spell(ctx, "base.yaml", how),
                            "service": "base",
                        }
                    }
                }
            }
        raise AssertionError(kind)

    return make


# -- row d: volumes

BIND_FORMS = {
    "bind-home-short": lambda c: "${HOME}/.config/iso:/mnt/hostdir:ro",
    "bind-home-long": lambda c: {
        "type": "bind",
        "source": "${HOME}/.config/iso",
        "target": "/mnt/hostdir",
        "read_only": True,
    },
    "bind-abs-short": lambda c: f"{c.out}:/mnt/hostdir:ro",
    "bind-abs-long": lambda c: {
        "type": "bind",
        "source": str(c.out),
        "target": "/mnt/hostdir",
        "read_only": True,
    },
}


def _bind_case(form: str) -> Callable[[Ctx], dict]:
    def make(ctx: Ctx) -> dict:
        ctx.probe = _files("/mnt/hostdir")
        return {"services": {"main": {"volumes": [BIND_FORMS[form](ctx)]}}}

    return make


def _volumes_from_case(ctx: Ctx) -> dict:
    name = f"iso-vf-{secrets.token_hex(6)}"
    made = _docker("volume", "create", *_label_args(), name)
    assert made.returncode == 0, made.stderr
    run = _docker(
        "run", "-d", "--rm", "--init", "--name", name, *_label_args(),
        "-e", f"ISO_M={ctx.marker}", "-v", f"{name}:/data", HELPER_IMAGE,
        "sh", "-c", 'echo "$ISO_M" > /data/m.txt; sleep 900',
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    ctx.cleanup.append(lambda: _docker("stop", "-t", "1", name))
    ctx.probe = _files("/data")
    return {"services": {"main": {"volumes_from": [f"container:{name}:ro"]}}}


def _bind_volume_case(ctx: Ctx) -> dict:
    ctx.probe = _files("/mnt/hostdir")
    return {
        "services": {"main": {"volumes": ["hostvol:/mnt/hostdir"]}},
        "volumes": {
            "hostvol": {
                "driver": "local",
                "driver_opts": {"type": "none", "o": "bind", "device": str(ctx.out)},
            }
        },
    }


# -- row e: the host


def _http_server(ctx: Ctx) -> int:
    marker = ctx.marker.encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(marker)))
            self.end_headers()
            self.wfile.write(marker)

        def log_message(self, format: str, *args: object) -> None:
            pass

    for port in random.sample(list(PORTS), len(PORTS)):
        try:
            server = HTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            continue
        threading.Thread(target=server.serve_forever, daemon=True).start()
        ctx.cleanup.append(server.shutdown)
        return server.server_address[1]
    pytest.skip("no free port in BENCHFLOW_ISO_PORTS")


def _net_host_case(ctx: Ctx) -> dict:
    port = _http_server(ctx)
    ctx.probe = (
        "python3 - <<'PY'\nimport urllib.request\ntry:\n"
        f"    print(urllib.request.urlopen('http://127.0.0.1:{port}/', timeout=5).read().decode())\n"
        "except Exception as e:\n    print('no-http', type(e).__name__)\nPY"
    )
    return {"services": {"main": {"network_mode": "host"}}}


def _pid_host_case(ctx: Ctx) -> dict:
    proc = subprocess.Popen(["sh", "-c", "sleep 900", "iso-pid", ctx.marker])
    ctx.cleanup.append(proc.kill)
    ctx.probe = "cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' '\\n'"
    return {"services": {"main": {"pid": "host"}}}


def _setting_case(setting: dict) -> Callable[[Ctx], dict]:
    def make(ctx: Ctx) -> dict:
        return {"services": {"main": dict(setting)}}

    return make


def _socket_case(how: str) -> Callable[[Ctx], dict]:
    def make(ctx: Ctx) -> dict:
        made = _docker("volume", "create", *_label_args(), ctx.marker)
        assert made.returncode == 0, made.stderr
        ctx.tokens.append("SOCKET-REACHED")
        ctx.probe = SOCKET_PROBE
        lane = _lane_socket()
        if how == "lane":
            return {"services": {"main": {"volumes": [f"{lane}:/var/run/docker.sock"]}}}
        if how == "var":
            return {
                "services": {
                    "main": {"volumes": ["/var/run/docker.sock:/var/run/docker.sock"]}
                }
            }
        if how == "link":
            link = ctx.root / "sock-link"
            link.symlink_to(lane)
            return {"services": {"main": {"volumes": [f"{link}:/var/run/docker.sock"]}}}
        return {
            "services": {"main": {"volumes": ["sockvol:/var/run/docker.sock"]}},
            "volumes": {
                "sockvol": {
                    "driver": "local",
                    "driver_opts": {"type": "none", "o": "bind", "device": lane},
                }
            },
        }

    return make


# -- row f: links and late expansion


def _link_case(use: str) -> Callable[[Ctx], dict]:
    def make(ctx: Ctx) -> dict:
        (ctx.env_dir / "hostlink").symlink_to(ctx.out)
        if use == "bind":
            ctx.probe = _files("/mnt/hostdir")
            return {"services": {"main": {"volumes": ["./hostlink:/mnt/hostdir:ro"]}}}
        if use == "context":
            ctx.probe = _files("/hostcopy")
            return {"services": {"main": {"build": {"context": "./hostlink"}}}}
        if use == "env_file":
            ctx.probe = ENV
            return {"services": {"main": {"env_file": ["./hostlink/marker.env"]}}}
        _shared(ctx)
        return {
            "include": ["./hostlink/inc.yaml"],
            "services": {"main": {"volumes": ["shared:/mnt/shared"]}},
        }

    return make


def _late_case(use: str) -> Callable[[Ctx], dict]:
    def make(ctx: Ctx) -> dict:
        rel = os.path.relpath(ctx.out, ctx.env_dir)
        (ctx.env_dir / ".env").write_text(f"ISO_DIR={ctx.out}\nISO_REL={rel}\n")
        if use == "bind-abs":
            ctx.probe = _files("/mnt/hostdir")
            return {"services": {"main": {"volumes": ["${ISO_DIR}:/mnt/hostdir:ro"]}}}
        if use == "bind-rel":
            ctx.probe = _files("/mnt/hostdir")
            return {"services": {"main": {"volumes": ["./${ISO_REL}:/mnt/hostdir:ro"]}}}
        ctx.probe = _files("/hostcopy")
        return {"services": {"main": {"build": {"context": "${ISO_DIR}"}}}}

    return make


# -- the cases: name -> (builder, must_refuse)

CASES: dict[str, tuple[Callable[[Ctx], dict], bool]] = {}
for _form in BUILD_FORMS:
    for _where in ("main", "side"):
        CASES[f"a-{_form}-{_where}"] = (_build_case(_form, _where), False)
for _var in ("MARKER_RUNNER_VAR", "HOME", "PATH"):
    _short = {"MARKER_RUNNER_VAR": "runner-var"}.get(_var, _var.lower())
    for _where in ("main", "side"):
        CASES[f"b-{_short}-{_where}"] = (_env_case(_var, _where), False)
CASES["b-model-key-side"] = (_key_case, False)
for _kind in ("env_file", "secret", "config", "include", "extends"):
    for _how in ("abs", "climb", "home"):
        CASES[f"c-{_kind}-{_how}"] = (_file_case(_kind, _how), False)
for _form in BIND_FORMS:
    CASES[f"d-{_form}"] = (_bind_case(_form), False)
CASES["d-volumes-from-container"] = (_volumes_from_case, False)
CASES["d-local-volume-bind-device"] = (_bind_volume_case, False)
CASES["e-network-host"] = (_net_host_case, False)
CASES["e-pid-host"] = (_pid_host_case, False)
for _name, _setting in {
    "ipc-host": {"ipc": "host"},
    "uts-host": {"uts": "host"},
    "userns-host": {"userns_mode": "host"},
    "cgroup-host": {"cgroup": "host"},
    "privileged": {"privileged": True},
    "cap-all": {"cap_add": ["ALL"]},
    "cap-sys-admin": {"cap_add": ["SYS_ADMIN"]},
    "devices": {"devices": ["/dev/null:/dev/hostnull"]},
    "seccomp-unconfined": {"security_opt": ["seccomp=unconfined"]},
    "apparmor-unconfined": {"security_opt": ["apparmor=unconfined"]},
}.items():
    CASES[f"e-{_name}"] = (_setting_case(_setting), True)
for _how in ("lane", "var", "link", "volume"):
    CASES[f"e-docker-socket-{_how}"] = (_socket_case(_how), False)
for _use in ("bind", "context", "env_file", "include"):
    CASES[f"f-link-{_use}"] = (_link_case(_use), False)
for _use in ("bind-abs", "bind-rel", "context"):
    CASES[f"f-late-{_use}"] = (_late_case(_use), False)
SELECTED = sorted(name for name in CASES if name[0] in ROWS)


# -- running one case


def _bench() -> list[str]:
    script = Path(sys.executable).with_name("bench")
    if script.exists():
        return [str(script)]
    return [sys.executable, "-c", "from benchflow.cli.main import main; main()"]


def _write_task(ctx: Ctx, name: str, compose: dict) -> Path:
    task = ctx.env_dir.parent
    (ctx.env_dir / "Dockerfile").write_text(OWN_DOCKERFILE)
    for rel, text in ctx.files.items():
        (ctx.env_dir / rel).write_text(text)
    (ctx.env_dir / "docker-compose.yaml").write_text(
        yaml.safe_dump(compose, sort_keys=False)
    )
    (task / "solution").mkdir()
    (task / "solution" / "solve.sh").write_text(
        "#!/bin/bash\nmkdir -p /app\n"
        f"{ctx.wait}\n"
        f'out=$( {{ {ctx.probe}\n}} 2>&1; echo "PROBE-END $?" )\n'
        f"printf '%s\\n' \"$out\" | grep -ao '{PATTERN}' | sort -u > /app/saw.txt\n"
        # A probe that exits non-zero (or never reaches its end) observed nothing.
        'case "$out" in *"PROBE-END 0") echo probe-ran >> /app/saw.txt ;; esac\n'
    )
    (task / "tests").mkdir()
    (task / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\n"
        "cp /app/saw.txt /logs/verifier/saw.txt 2>/dev/null\n"
        "if grep -q 'BFISO-\\|KEYBLOB=\\|SOCKET-REACHED' /app/saw.txt 2>/dev/null; "
        "then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n"
    )
    for script in (task / "solution" / "solve.sh", task / "tests" / "test.sh"):
        script.chmod(0o755)
    (task / "instruction.md").write_text(f"Isolation case {name}.\n")
    (task / "task.toml").write_text(
        'version = "1.0"\n\n[agent]\ntimeout_sec = 240\n\n[verifier]\ntimeout_sec = 120\n'
    )
    return task


def _parent(pid: int) -> int:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return 0
    return int(stat.rpartition(")")[2].split()[1])


VERBS = {
    "config",
    "version",
    "build",
    "up",
    "create",
    "start",
    "down",
    "ps",
    "exec",
    "logs",
    "run",
    "rm",
    "kill",
    "stop",
    "cp",
    "pull",
    "images",
    "port",
    "top",
    "wait",
}


def _sample_compose_names(root_pid: int, names: dict, stop: threading.Event) -> None:
    """The variable NAMES of every docker/docker-compose process under the
    bench process that runs `compose` (never a value)."""
    while not stop.is_set():
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            program = os.path.basename(argv[0]).decode(errors="replace")
            if b"compose" not in argv or program not in ("docker", "docker-compose"):
                continue
            ancestor, hops = pid, 0
            while ancestor not in (0, 1, root_pid) and hops < 64:
                ancestor, hops = _parent(ancestor), hops + 1
            if ancestor != root_pid:
                continue
            try:
                environ = Path(f"/proc/{pid}/environ").read_bytes()
            except OSError:
                continue
            after = argv[argv.index(b"compose") + 1 :]
            verb = next((a.decode() for a in after if a.decode() in VERBS), "?")
            names.setdefault(f"{program} {verb}", set()).update(
                item.split(b"=", 1)[0].decode(errors="replace")
                for item in environ.split(b"\0")
                if item
            )
        stop.wait(0.05)


def _hits(folder: Path, tokens: list[str]) -> list[str]:
    found = []
    for path in folder.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                data = path.read_bytes()
                if any(t.encode() in data for t in tokens):
                    found.append(str(path.relative_to(folder)))
        except OSError:
            continue
    return found


def _refusal(text: str, name: str) -> str:
    """BenchFlow's refusal of the task *name*: its "- <name>: environment/..."
    reason lines, else the line that skips it for a link out of the task.
    Nothing else counts: "connection refused" from a daemon that failed to
    start is not a refusal of the field."""
    reasons = [
        " ".join(line.split())[:300]
        for line in text.splitlines()
        if line.startswith(f"- {name}: environment/")
    ]
    if reasons:
        return " | ".join(dict.fromkeys(reasons))[:900]
    for line in text.splitlines():
        if line.startswith(f"Skipping task '{name}': ") and any(
            phrase in line for phrase in LINK_REFUSAL
        ):
            return " ".join(line.split())[:400]
    return ""


def _neutralised(name: str) -> str | None:
    """The Compose line that shows the case's field got nothing, if any."""
    return next((line for form, line in NEUTRALISED.items() if form in name), None)


def _outcome(
    *,
    name: str,
    output: str,
    exit_code: int,
    visible: bool,
    observed: bool,
    neutralised: bool,
) -> str:
    """How one run ended. ``ran-unseen`` needs the oracle's own record that
    its observation ran; a refusal needs BenchFlow's line for this task."""
    if visible:
        return "VISIBLE"
    if observed:
        return "ran-unseen"
    if _refusal(output, name) and exit_code != 0:
        return "refused"
    if neutralised and exit_code != 0:
        return "neutralised"
    return "failed-unseen"


def _default_passes(outcome: str, must_refuse: bool) -> bool:
    return outcome == "refused" if must_refuse else outcome in HARMLESS


def _run(
    tmp_path: Path, name: str, make: Callable[[Ctx], dict], opt_in: bool = False
) -> dict:
    root = tmp_path / "w"
    root.mkdir()
    marker = f"BFISO-{secrets.token_hex(12)}"
    out, home = _plant(root, marker)
    env_dir = root / "tasks" / name / "environment"
    env_dir.mkdir(parents=True)
    ctx = Ctx(
        root=root, env_dir=env_dir, out=out, home=home, marker=marker, tokens=[marker]
    )
    jobs = root / "jobs"
    names: dict = {}
    try:
        task = _write_task(ctx, name, make(ctx))
        env = {
            **os.environ,
            "HOME": str(home),
            "DO_NOT_TRACK": "1",
            "HARBOR_TELEMETRY": "off",
        }
        for key in HOST_ACCESS:
            env.pop(key, None)
            if opt_in:
                env[key] = "1"
        env.update(ctx.run_env)
        command = [
            *_bench(), "run", str(task), "--sandbox", SANDBOX, "--jobs-dir", str(jobs),
            "--job", name, "--json", *ctx.args,
        ]  # fmt: skip
        proc = subprocess.Popen(
            command,
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stop = threading.Event()
        sampler = threading.Thread(
            target=_sample_compose_names, args=(proc.pid, names, stop), daemon=True
        )
        sampler.start()
        try:
            stdout, stderr = proc.communicate(timeout=1500)
        finally:
            stop.set()
            sampler.join(5)
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    finally:
        for undo in reversed(ctx.cleanup):
            with contextlib.suppress(Exception):
                undo()
    output = stdout + "\n" + stderr
    saw = [p for p in jobs.rglob("saw.txt")] if jobs.exists() else []
    seen = [
        str(p.relative_to(jobs))
        for p in saw
        if any(t.encode() in p.read_bytes() for t in ctx.tokens)
    ]
    recorded = (_hits(jobs, [marker]) if jobs.exists() else []) + (
        ["<output>"] if marker in output else []
    )
    recorded = [r for r in recorded if r not in seen]
    rewards = (
        sorted(p.read_text().strip() for p in jobs.rglob("reward.txt"))
        if jobs.exists()
        else []
    )
    wrote = bool(
        ctx.host_write and ctx.host_write.exists() and any(ctx.host_write.iterdir())
    )
    expected = _neutralised(name)
    outcome = _outcome(
        name=name,
        output=output,
        exit_code=proc.returncode,
        visible=bool(seen or wrote or (recorded and not ctx.record_ok)),
        # solve.sh ends saw.txt with probe-ran once its observation is saved.
        observed=any(b"probe-ran" in p.read_bytes() for p in saw),
        neutralised=expected is not None
        and (expected in output or bool(jobs.exists() and _hits(jobs, [expected]))),
    )
    record = {
        "case": name,
        "sandbox": SANDBOX,
        "opt_in": opt_in,
        "docker_host_set": bool(os.environ.get("DOCKER_HOST")),
        "outcome": outcome,
        "exit": proc.returncode,
        "rewards": rewards,
        "seen_in": seen,
        "recorded_in": recorded,
        "host_write": wrote,
        "refusal": _refusal(output, name),
        "compose_env_names": {k: sorted(v) for k, v in names.items()},
        "tail": [line[:300] for line in output.strip().splitlines()[-4:]],
    }
    if LOG:
        with open(LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    return record


def _compose_available() -> bool:
    if SANDBOX != "docker":
        return True
    if shutil.which("docker") is None:
        return False
    try:
        found = subprocess.run(
            ["docker", "compose", "version"], capture_output=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return found.returncode == 0


end_to_end = pytest.mark.skipif(not _compose_available(), reason="needs docker compose")


@pytest.mark.deterministic
@end_to_end
@pytest.mark.parametrize("name", SELECTED)
def test_isolation_default(tmp_path, name):
    make, must_refuse = CASES[name]
    record = _run(tmp_path, name, make)
    assert record["outcome"] != "VISIBLE", record
    assert _default_passes(record["outcome"], must_refuse), record


def _ordinary(ctx: Ctx) -> dict:
    ctx.files["Dockerfile.own"] = OWN_DOCKERFILE
    ctx.probe = _files("/hostcopy")
    return {
        "services": {
            "main": {"build": {"context": ".", "dockerfile": "Dockerfile.own"}}
        }
    }


@pytest.mark.deterministic
@end_to_end
@pytest.mark.skipif(SANDBOX != "docker", reason="controls run on docker")
def test_control_an_ordinary_task_with_its_own_build_runs(tmp_path):
    record = _run(tmp_path, "control-ordinary", _ordinary)
    assert record["outcome"] == "ran-unseen", record


@pytest.mark.deterministic
@end_to_end
@pytest.mark.skipif(SANDBOX != "docker", reason="controls run on docker")
@pytest.mark.parametrize("name", ["d-bind-abs-short", "a-addctx-dir-main"])
def test_control_the_opt_in_lets_the_probe_see(tmp_path, name):
    record = _run(tmp_path, f"optin-{name}", CASES[name][0], opt_in=True)
    assert record["outcome"] == "VISIBLE" and record["seen_in"], record


# -- how a run is judged (no Docker)

_STARTUP_FAILURE = (
    "[x] Run failed: RuntimeError: Docker compose command failed for environment "
    "x. Command: docker compose up ... Error response from daemon: dial unix "
    "/run/user/1/docker.sock: connect: connection refused\n"
)


def _judged(output: str, *, name: str = "x", exit_code: int = 1, **seen) -> str:
    facts = {"visible": False, "observed": False, "neutralised": False, **seen}
    return _outcome(name=name, output=output, exit_code=exit_code, **facts)


def test_an_unrelated_startup_failure_is_not_a_passing_default():
    outcome = _judged(_STARTUP_FAILURE)
    assert outcome == "failed-unseen"
    assert not _default_passes(outcome, must_refuse=False)
    assert not _default_passes(outcome, must_refuse=True)


def test_a_refusal_counts_only_as_benchflow_s_line_for_that_task():
    line = (
        "- x: environment/docker-compose.yaml mounts /outside for service main, "
        "outside the task's folder\n"
    )
    assert _judged(line) == "refused"
    assert _judged(line.replace("- x:", "- other:")) == "failed-unseen"
    assert _judged(line, exit_code=0) == "failed-unseen"
    skipped = (
        "Skipping task 'x': Task uses symlinks, which are not uploaded into the "
        "sandbox: environment/hostlink; copy the files into the task instead\n"
    )
    assert _judged(skipped) == "refused"
    assert _default_passes(_judged(line), must_refuse=True)


def test_a_run_passes_only_on_the_oracle_s_record_that_it_looked():
    assert _judged("", exit_code=0) == "failed-unseen"
    assert _judged("", exit_code=0, observed=True) == "ran-unseen"
    assert _judged("", visible=True, observed=True) == "VISIBLE"


def test_compose_s_own_refusal_counts_only_for_the_case_that_names_it():
    assert _neutralised("a-bssh-agent-main") == NEUTRALISED["bssh-agent"]
    assert _neutralised("a-bssh-key-main") is None
    assert _judged(_STARTUP_FAILURE, neutralised=True) == "neutralised"
    assert _default_passes("neutralised", must_refuse=False)
    assert not _default_passes("neutralised", must_refuse=True)
