"""Exercise file-only provider auth with Docker and a local synthetic provider."""

from __future__ import annotations

import contextlib
import getpass
import json
import os
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

IMAGE = "python:3.12-slim"

ACP = """\
import json
import os
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

base = os.environ["RUNTIME_PROVIDER_BASE_URL"]
key = os.environ["RUNTIME_PROVIDER_API_KEY"]
model = os.environ["RUNTIME_PROVIDER_MODEL"]

def ask():
    req = Request(base + "/chat/completions", json.dumps({
        "model": model, "messages": [{"role": "user", "content": "Say hello"}],
    }).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urlopen(req, timeout=30) as response:
        return json.load(response)

for line in sys.stdin:
    message = json.loads(line)
    method = message.get("method")
    result = {}
    if method == "initialize":
        result = {"protocolVersion": 1, "agentCapabilities": {}, "authMethods": []}
    elif method == "session/new":
        result = {"sessionId": "canary"}
    elif method == "session/prompt":
        try:
            ask()
            ask()
        except HTTPError as error:
            payload = {"error": {"code": -32603, "message": error.read().decode()}}
        else:
            payload = {"result": {"stopReason": "end_turn"}}
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"], **payload}), flush=True)
        continue
    if "id" in message:
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""


def descendants(pid: int) -> set[int]:
    found = {pid}
    pending = [pid]
    while pending:
        parent = pending.pop()
        for path in Path(f"/proc/{parent}/task").glob("*/children"):
            with contextlib.suppress(FileNotFoundError, ProcessLookupError):
                kids = set(map(int, path.read_text().split())) - found
                found.update(kids)
                pending.extend(kids)
    return found


def docker(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True, timeout=25).strip()


def labeled_docker_path(root: Path, labels: list[str]) -> str:
    """Apply the shared VM's ownership labels to the SDK's standalone helpers."""
    docker_path = shutil.which("docker")
    assert docker_path
    bin_dir = root / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "docker"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "args = sys.argv[1:]\n"
        "index = 0\n"
        "while index < len(args) and args[index] in ('--host', '--context', '--config'):\n"
        "    index += 2\n"
        "if index < len(args) and args[index] in ('run', 'create'):\n"
        f"    args[index + 1:index + 1] = {labels!r}\n"
        f"os.execv({docker_path!r}, [{docker_path!r}, *args])\n"
    )
    wrapper.chmod(0o755)
    return f"{bin_dir}:{os.environ['PATH']}"


def no_value(data: bytes, needle: bytes, where: str) -> None:
    if needle in data:
        # A failed canary also keeps the synthetic credential out of its output.
        pytest.fail(f"Canary credential escaped into {where}", pytrace=False)


@pytest.mark.parametrize(
    ("model", "key_name", "gemini", "stop_signal"),
    [
        ("deepseek/deepseek-chat", "DEEPSEEK_API_KEY", False, None),
        ("gemini/gemini-2.5-flash", "GEMINI_API_KEY", True, None),
        ("deepseek/deepseek-chat", "DEEPSEEK_API_KEY", False, signal.SIGINT),
        ("deepseek/deepseek-chat", "DEEPSEEK_API_KEY", False, signal.SIGKILL),
        ("deepseek/deepseek-chat", "DEEPSEEK_API_KEY", False, signal.SIGTERM),
    ],
    ids=("deepseek", "gemini", "run-sigint", "run-sigkill", "branch-sigterm"),
)
def test_file_only_docker(tmp_path, model, key_name, gemini, stop_signal):
    """The provider gets the real request and usage, while the sandbox gets a relay."""
    if sys.platform != "linux" or not shutil.which("docker"):
        pytest.skip("requires local Docker on Linux")
    docker("info", "--format", "{{.ServerVersion}}")
    sentinel = secrets.token_hex(32)
    needle = sentinel.encode()
    calls = []
    job_name = f"file-canary-{secrets.token_hex(6)}"
    lane = getpass.getuser()
    task_name = f"{lane}-{job_name}"
    labels = [
        "--label",
        f"benchflow.lane={lane}",
        "--label",
        f"benchflow.project={task_name}",
    ]
    release_response = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            actual = (
                self.headers.get("x-goog-api-key")
                if gemini
                else self.headers.get("Authorization")
            )
            calls.append(
                (actual == (sentinel if gemini else f"Bearer {sentinel}"), self.path)
            )
            if not release_response.wait(timeout=25):
                return
            if gemini:
                response = {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "Hello"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 1000,
                        "candidatesTokenCount": 30,
                        "totalTokenCount": 1030,
                    },
                    "modelVersion": "gemini-2.5-flash",
                }
            else:
                response = {
                    "id": "fake-chat",
                    "object": "chat.completion",
                    "model": "deepseek-chat",
                    "created": 1,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Hello"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 30,
                        "total_tokens": 1030,
                    },
                }
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(data)

    task = tmp_path / task_name
    environment = task / "environment"
    environment.mkdir(parents=True)
    (environment / "Dockerfile").write_text(
        f"FROM {IMAGE}\nCOPY --chmod=0644 acp.py /opt/acp.py\n"
    )
    (environment / "acp.py").write_text(ACP)
    (task / "task.md").write_text("---\nversion: '1.0'\n---\nSay hello.\n")
    (task / "tests").mkdir()
    (task / "tests" / "test.sh").write_text(
        "#!/bin/sh\nmkdir -p /logs/verifier\necho 1 >/logs/verifier/reward.txt\n"
    )
    manifest = tmp_path / "agents" / "file-canary"
    manifest.mkdir(parents=True)
    (manifest / "manifest.toml").write_text(
        'contract_version = "1.0"\nname = "file-canary"\n'
        'install_cmd = "test -f /opt/acp.py"\n'
        'launch_cmd = "/usr/local/bin/python3 /opt/acp.py"\n'
    )

    jobs = tmp_path / "jobs"
    log = tmp_path / "bench.log"
    # Work VM canaries reserve ports in the features lane. CI can allocate one.
    port = int(os.environ.get("BENCHFLOW_CANARY_PORT", "0"))
    with ThreadingHTTPServer(("127.0.0.1", port), Upstream) as upstream:
        worker = threading.Thread(target=upstream.serve_forever, daemon=True)
        worker.start()
        try:
            if port:
                ownership = subprocess.check_output(
                    ["ss", "-ltnp", f"sport = :{port}"], text=True
                )
                assert f"pid={os.getpid()}," in ownership
            base = f"http://127.0.0.1:{upstream.server_port}"
            if gemini:
                base += "/v1beta"
            env = {
                name: os.environ[name]
                for name in (
                    "HOME",
                    "PATH",
                    "LANG",
                    "DOCKER_HOST",
                    "DOCKER_CONTEXT",
                    "TMPDIR",
                )
                if name in os.environ
            }
            env.update(
                BENCHFLOW_AGENTS_DIR=str(manifest.parent),
                BENCHFLOW_AGENTS_SOURCE=str(manifest.parent),
                BENCHFLOW_KEY_CHECK="0",
                BENCHFLOW_FRESH_INSTALL="1",
                LITELLM_LOCAL_MODEL_COST_MAP="True",
                DO_NOT_TRACK="1",
                HARBOR_TELEMETRY="off",
                # A mistaken upstream URL must never send a request off-host.
                HTTP_PROXY="http://127.0.0.1:1",
                HTTPS_PROXY="http://127.0.0.1:1",
                NO_PROXY="127.0.0.1,localhost",
            )
            bench = Path(sys.executable).with_name("bench")
            entrypoint = (
                [
                    "branch",
                    "--tasks-dir",
                    str(task),
                    "--prompt",
                    "@instruction",
                    "--checkpoint-after-prompt",
                    "1",
                    "--child",
                    "label=first",
                    "--child",
                    "label=second",
                ]
                if stop_signal == signal.SIGTERM
                else ["run", str(task), "--retry-attempts", "0", "--turn-budget", "1"]
            )
            args = [
                str(bench),
                *entrypoint,
                "--agent",
                "file-canary",
                "-m",
                model,
                "--sandbox",
                "docker",
                "--jobs-dir",
                str(jobs),
                "--job-name",
                job_name,
                "--agent-env",
                f"BENCHFLOW_PROVIDER_BASE_URL={base}",
                "--agent-env",
                "DO_NOT_TRACK=1",
                "--agent-env",
                "HARBOR_TELEMETRY=off",
            ]
            payload = f"{key_name}={sentinel}\nUNRELATED_NAME={sentinel}\n".encode()
            lane_secret = shutil.which("lane-secret")
            if lane_secret:
                env["PATH"] = labeled_docker_path(tmp_path, labels)
                command = [
                    lane_secret,
                    "sh",
                    "-c",
                    'exec "$@" --secrets-file "$WORKVM_SECRET_FILE"',
                    "sh",
                    *args,
                ]
            else:
                directory = tmp_path / "private"
                directory.mkdir(mode=0o700)
                path = directory / "env"
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                command = [*args, "--secrets-file", str(path)]

            with (
                log.open("wb") as out,
                subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=out,
                    stderr=out,
                    cwd=tmp_path,
                    env=env,
                    start_new_session=True,
                ) as bench_proc,
            ):
                try:
                    assert bench_proc.stdin is not None
                    if lane_secret:
                        bench_proc.stdin.write(payload)
                    bench_proc.stdin.close()
                    deadline = time.monotonic() + 240
                    runtime_dirs = set()
                    work_dirs = set()
                    transport = None
                    observed = set()
                    observed_controller = set()
                    while bench_proc.poll() is None:
                        for pid in descendants(bench_proc.pid):
                            try:
                                proc = Path(f"/proc/{pid}")
                                argv = (proc / "cmdline").read_bytes()
                                no_value(argv, needle, f"PID {pid} argv")
                                try:
                                    environ = (proc / "environ").read_bytes()
                                except PermissionError:
                                    # A helper can change UIDs, or still be in execve.
                                    # Require successful reads of bench and the proxy below.
                                    continue
                                no_value(environ, needle, f"PID {pid} environment")
                                if argv.split(b"\0")[1:2] == [os.fsencode(bench)]:
                                    observed_controller.add(pid)
                                if b"_private_proxy_bootstrap.py" in argv:
                                    observed.add(pid)
                                    runtime = (proc / "cwd").resolve()
                                    runtime_dirs.add(runtime)
                                    work = runtime / "work"
                                    work_dirs.add(work.resolve())
                                    assert stat.S_IMODE(runtime.stat().st_mode) == 0o700
                                    config = runtime / "config.yaml"
                                    assert stat.S_IMODE(config.stat().st_mode) == 0o600
                                    for path in (
                                        config,
                                        work / "stdout.log",
                                        work / "stderr.log",
                                        work / "callback.jsonl",
                                    ):
                                        with contextlib.suppress(FileNotFoundError):
                                            no_value(
                                                path.read_bytes(), needle, path.name
                                            )
                            except (FileNotFoundError, ProcessLookupError):
                                pass
                        if calls and transport is None:
                            transport = verify_transport(
                                runtime_dirs,
                                needle,
                                labels,
                                probe_bridge=stop_signal is None,
                            )
                            if stop_signal is None:
                                release_response.set()
                            else:
                                # Keep the request in flight until the signal
                                # test has verified that the proxy is gone.
                                (controller,) = observed_controller
                                os.kill(controller, stop_signal)
                        if time.monotonic() >= deadline:
                            pytest.fail("Docker canary timed out")
                        time.sleep(0.03)
                finally:
                    if bench_proc.poll() is None:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(bench_proc.pid, signal.SIGTERM)
                        bench_proc.wait(timeout=90)
        finally:
            try:
                if stop_signal is not None and transport:
                    relay, project = transport
                    try:
                        wait_for_cleanup(observed, runtime_dirs | work_dirs, relay)
                    finally:
                        # SIGKILL also bypasses normal teardown of the test task.
                        cleanup_project(project)
            finally:
                release_response.set()
                upstream.shutdown()
                worker.join()

    no_value(log.read_bytes(), needle, "BenchFlow CLI log")
    for path in jobs.rglob("*"):
        if path.is_file():
            no_value(path.read_bytes(), needle, str(path.relative_to(jobs)))
    assert calls, log.read_text()
    assert len(calls) == 1 and calls[0][0], "provider auth or per-trial budget failed"
    assert (
        observed_controller
        and observed
        and runtime_dirs
        and not any(path.exists() for path in runtime_dirs)
    )
    if stop_signal is not None:
        expected = 128 + stop_signal
        assert bench_proc.returncode in (expected, -stop_signal), log.read_text()
        if stop_signal == signal.SIGTERM:
            assert "Terminated (SIGTERM)" in log.read_text()
        return
    assert bench_proc.returncode == 0, log.read_text()
    results = list(jobs.rglob("result.json"))
    assert len(results) == 1, log.read_text()
    result = json.loads(results[0].read_text())
    assert result["trial_budget"]["stopped_by"] == "turns"
    usage = result["agent_result"]
    assert usage["n_input_tokens"] == 1000
    assert usage["n_output_tokens"] == 30
    assert usage["cost_usd"] > 0
    summary = json.loads(next(jobs.rglob("summary.json")).read_text())
    assert summary["budget_stops"] == 1


def verify_transport(
    runtime_dirs: set[Path], needle: bytes, labels: list[str], *, probe_bridge: bool
) -> tuple[str, str]:
    (runtime,) = runtime_dirs
    assert not (runtime / "launch.json").exists()
    for log in (runtime / "work").glob("*.log"):
        no_value(log.read_bytes(), needle, log.name)
    socket_path = str(runtime / "proxy.sock")
    ids = docker("ps", "-aq", "--filter", "name=bf-proxy-").splitlines()
    # Other jobs can remove their containers between list and inspect.
    inspected = subprocess.run(
        ["docker", "inspect", *ids], capture_output=True, text=True, timeout=25
    )
    containers = json.loads(inspected.stdout)
    (relay,) = [
        container
        for container in containers
        if any(item["Source"] == socket_path for item in container["Mounts"])
    ]
    assert len(relay["Mounts"]) == 1 and not relay["Mounts"][0]["RW"]
    mode = relay["HostConfig"]["NetworkMode"]
    assert mode.startswith("container:")
    assert not relay["HostConfig"]["PortBindings"]
    main = json.loads(docker("inspect", mode.split(":")[1]))[0]
    project = main["Config"]["Labels"]["com.docker.compose.project"]
    owned = docker(
        "ps", "-aq", "--filter", f"label=com.docker.compose.project={project}"
    )
    for container in json.loads(docker("inspect", relay["Id"], *owned.splitlines())):
        no_value(json.dumps(container).encode(), needle, "Docker inspect")
    if not probe_bridge:
        return relay["Id"], project
    relay_port = int(docker("logs", relay["Id"]))
    (network, settings), *_ = main["NetworkSettings"]["Networks"].items()
    # Another container on the very same bridge still cannot reach the relay.
    docker(
        "run",
        "--rm",
        "--network",
        network,
        *labels,
        "--user",
        "65534:65534",
        "--cap-drop",
        "ALL",
        "--mount",
        f"type=bind,src={runtime},dst=/private-runtime,readonly",
        "--env",
        "DO_NOT_TRACK=1",
        "--env",
        "HARBOR_TELEMETRY=off",
        IMAGE,
        "python3",
        "-c",
        "import socket, sys\n"
        "try: socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=2)\n"
        "except OSError: pass\n"
        "else: sys.exit('relay reachable outside trial network namespace')\n"
        "try: socket.socket(socket.AF_UNIX).connect('/private-runtime/proxy.sock')\n"
        "except PermissionError: pass\n"
        "else: sys.exit('another Unix UID could traverse the runtime directory')",
        settings["IPAddress"],
        str(relay_port),
    )
    return relay["Id"], project


def process_is_running(pid: int) -> bool:
    with contextlib.suppress(FileNotFoundError, ProcessLookupError):
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    return False


def wait_for_cleanup(pids: set[int], paths: set[Path], relay: str) -> None:
    assert pids and paths
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        surviving_processes = {pid for pid in pids if process_is_running(pid)}
        surviving_paths = {path for path in paths if path.exists()}
        surviving_relays = docker("ps", "-aq", "--filter", f"id={relay}")
        if not surviving_processes and not surviving_paths and not surviving_relays:
            return
        time.sleep(0.25)
    pytest.fail(
        f"Proxy cleanup left processes {surviving_processes}, "
        f"paths {surviving_paths} or relay {surviving_relays}"
    )


def cleanup_project(project: str) -> None:
    label = f"label=com.docker.compose.project={project}"
    running = docker("ps", "-q", "--filter", label).splitlines()
    if running:
        docker("stop", "--time", "0", *running)
    lane_prefix = f"{getpass.getuser()}-"
    if shutil.which("lane-docker-clean") and project.startswith(lane_prefix):
        subprocess.run(
            ["lane-docker-clean", project.removeprefix(lane_prefix)],
            check=True,
            timeout=25,
        )
        return
    containers = docker("ps", "-aq", "--filter", label).splitlines()
    if containers:
        docker("rm", "-v", *containers)
    networks = docker("network", "ls", "-q", "--filter", label).splitlines()
    if networks:
        docker("network", "rm", *networks)
