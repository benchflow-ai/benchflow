"""Guard the bfx delivery regression in release commit e5d6aa3f, and the
locality proof's review fixes on PR #437 (first head 3d704774): a proof
keyed on the socket and daemon identity and checked again at every use, the
daemon executable matched by identity, a private no-follow nonce folder, and
no kept answer from a probe that could not finish."""

import io
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchflow.sandbox.docker import DockerSandbox, _daemon_sees_this_filesystem
from benchflow.sandbox.protocol import ExecResult
from benchflow.task.compose_env import daemon_filesystem_local, daemon_locality
from benchflow.task.config import SandboxConfig

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux SO_PEERCRED")

_LISTEN = """
import socket, sys
server = socket.socket(socket.AF_UNIX)
server.bind(sys.argv[1])
server.listen(128)
print("ready", flush=True)
sys.stdin.read()
"""


class Endpoint:
    """A socket path in a private /tmp folder, served in this process or by
    an impostor: a copy of this interpreter renamed ``dockerd``. A new
    listener takes the path the way a swap would: bound beside it, then
    renamed over it while the old one still listens."""

    def __init__(self, folder: str, tmp_path: Path):
        self.path = Path(folder) / "docker.sock"
        self._next = Path(folder) / "next.sock"
        self.server: socket.socket | None = None
        self.impostor: subprocess.Popen | None = None
        self._copy = tmp_path / "impostor" / "dockerd"

    def serve_here(self) -> None:
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(self._next))
        server.listen(128)
        self._take_over(server, None)

    def serve_impostor(self) -> None:
        if not self._copy.exists():
            self._copy.parent.mkdir()
            shutil.copy2(os.path.realpath(sys.executable), self._copy)
        env = {
            "PYTHONHOME": sys.base_prefix,
            "LD_LIBRARY_PATH": os.path.join(sys.base_prefix, "lib"),
        }
        impostor = subprocess.Popen(
            [str(self._copy), "-c", _LISTEN, str(self._next)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert impostor.stdout is not None
        if impostor.stdout.readline() != b"ready\n":
            raise AssertionError(impostor.communicate(timeout=10)[1])
        self._take_over(None, impostor)

    def _take_over(self, server, impostor) -> None:
        os.replace(self._next, self.path)
        old_server, old_impostor = self.server, self.impostor
        self.server, self.impostor = server, impostor
        self._close(old_server, old_impostor)

    @staticmethod
    def _close(server, impostor) -> None:
        if server is not None:
            server.close()
        if impostor is not None:
            impostor.kill()
            impostor.communicate(timeout=10)

    def stop(self) -> None:
        self._close(self.server, self.impostor)
        self.server = self.impostor = None
        self.path.unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def fresh_receipts(monkeypatch):
    from benchflow.sandbox import _docker_locality
    from benchflow.task import compose_env

    monkeypatch.setattr(_docker_locality, "_receipts", {})
    monkeypatch.setattr(compose_env, "_CHECK_MEMO", {})


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    # Linux sockets have a short path limit. The abstract namespace would
    # bypass exactly the filesystem ownership check exercised here.
    with tempfile.TemporaryDirectory(prefix="bf-local-", dir="/tmp") as folder:
        served = Endpoint(folder, tmp_path)
        served.serve_here()
        monkeypatch.setenv("DOCKER_HOST", f"unix://{served.path}")
        monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
        monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "docker-config"))
        try:
            yield served
        finally:
            served.stop()


@pytest.fixture
def trust_this_interpreter(monkeypatch):
    """This interpreter's file stands in for the installed dockerd: a socket
    served in this process has a daemon peer, the renamed copy does not."""
    from benchflow.sandbox import _docker_locality

    exe = os.stat("/proc/self/exe")
    monkeypatch.setattr(
        _docker_locality, "_daemon_binaries", lambda: {(exe.st_dev, exe.st_ino)}
    )


@pytest.fixture
def nonce_reads(monkeypatch):
    """Stand in for the container probe: read the bind source here, and
    check the private folder it was given."""
    from benchflow.sandbox import _docker_locality

    calls: list[str] = []
    sources: list[str] = []
    answer = {"bytes": None, "error": None}

    def read_nonce(socket_path, source, config):
        calls.append(socket_path)
        sources.append(source)
        assert os.path.realpath(source) == source
        assert os.stat(source).st_mode & 0o777 == 0o600
        assert os.stat(os.path.dirname(source)).st_mode & 0o777 == 0o700
        assert Path(config).is_dir() and not any(Path(config).iterdir())
        assert os.stat(config).st_mode & 0o777 == 0o700
        assert Path(config) != Path(source).parent
        if answer["error"] is not None:
            error, answer["error"] = answer["error"], None
            raise error
        return answer["bytes"] or Path(source).read_bytes()

    monkeypatch.setattr(_docker_locality, "_read_nonce", read_nonce)
    return SimpleNamespace(calls=calls, sources=sources, answer=answer)


def sandbox(tmp_path, rollout_paths=None):
    return DockerSandbox(
        tmp_path,
        "locality",
        "locality",
        rollout_paths,
        SandboxConfig(docker_image="ubuntu:24.04"),
    )


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("local", "proved"),
        ("forwarder", "socket-peer"),
        ("foreign-owner", "socket-owner"),
        ("nonce-mismatch", "bind-readback"),
    ],
)
async def test_explicit_unix_socket_locality(
    tmp_path, monkeypatch, endpoint, nonce_reads, case, expected
):
    from benchflow._bfx import delivery
    from benchflow.sandbox import _docker_locality
    from benchflow.task.paths import RolloutPaths

    original_lstat = Path.lstat

    def lstat(path, *args, **kwargs):
        result = original_lstat(path, *args, **kwargs)
        if path == endpoint.path and case == "foreign-owner":
            fields = list(result)
            fields[4] = result.st_uid + 1
            return os.stat_result(fields)
        return result

    exe = os.stat("/proc/self/exe")
    trusted = set() if case == "forwarder" else {(exe.st_dev, exe.st_ino)}
    monkeypatch.setattr(_docker_locality, "_daemon_binaries", lambda: trusted)
    if case == "nonce-mismatch":
        nonce_reads.answer["bytes"] = b"wrong"
    monkeypatch.delenv(delivery.DELIVERY_ENV, raising=False)
    monkeypatch.setattr(delivery, "host_dir", lambda arch: tmp_path)
    monkeypatch.setattr(Path, "lstat", lstat)
    for attempt in range(2):
        paths = RolloutPaths(rollout_dir=tmp_path / f"run-{attempt}")
        paths.mkdir()
        env = sandbox(tmp_path, paths)
        env._run_docker_process = info = AsyncMock(
            return_value=ExecResult(return_code=0, stdout="aarch64\n", stderr="")
        )
        await env._prepare_bfx()
        record = {"local": case == "local", "reason": expected}
        assert env.docker_locality_record == record
        assert json.loads((paths.rollout_dir / "docker-locality.json").read_text()) == (
            record
        )
        assert daemon_filesystem_local(os.environ, env._docker_args()) == (
            case == "local"
        )
        assert _daemon_sees_this_filesystem(env) == (case == "local")
        if case == "local":
            assert env.bfx_delivery == "bind"
            info.assert_not_called()
        else:
            assert env.bfx_delivery == "volume"
            assert env._bfx_arch == "aarch64"
            assert info.call_args.args[0] == [
                "docker",
                *env._docker_args(),
                "info",
                "--format",
                "{{.Architecture}}",
            ]
    # A proof and a readback of other bytes hold for the same daemon.
    assert len(nonce_reads.calls) == int(case in {"local", "nonce-mismatch"})


def test_copied_interpreter_named_dockerd_is_not_the_daemon(
    tmp_path, endpoint, trust_this_interpreter, nonce_reads
):
    """A same-user program renamed dockerd is refused by the file it runs,
    before any container probe (an unchanged copy, not a link)."""
    from benchflow.sandbox import _docker_locality

    endpoint.serve_impostor()
    assert Path(f"/proc/{endpoint.impostor.pid}/exe").resolve().name == "dockerd"
    assert _docker_locality.identity(str(endpoint.path)) == "socket-peer"
    assert _docker_locality.prove(str(endpoint.path)) == ("socket-peer", None)
    assert nonce_reads.calls == []
    # The copy is the user's file: never a daemon binary, wherever it is.
    assert not _docker_locality._root_owned(endpoint._copy)


def test_daemon_binaries_are_root_files_in_root_folders(tmp_path):
    from benchflow.sandbox import _docker_locality

    shell = Path(os.path.realpath("/bin/sh"))
    assert _docker_locality._root_owned(shell) == (shell.stat().st_uid == 0)
    mine = tmp_path / "dockerd"
    shutil.copy2(shell, mine)
    assert not _docker_locality._root_owned(mine)


async def test_swapped_socket_is_checked_again_at_every_use(
    tmp_path, monkeypatch, endpoint, trust_this_interpreter, nonce_reads
):
    """The review's live swap, on the sandbox path: a proof made for one
    daemon is not trusted once another listener holds the socket path."""
    from benchflow._bfx import delivery

    monkeypatch.delenv(delivery.DELIVERY_ENV, raising=False)
    monkeypatch.setattr(delivery, "host_dir", lambda arch: tmp_path)
    env = sandbox(tmp_path)
    await env._prepare_bfx()
    assert env.docker_locality_record == {"local": True, "reason": "proved"}
    assert _daemon_sees_this_filesystem(env)
    assert len(nonce_reads.calls) == 1

    # Another socket at the same path, even with a daemon peer: proved again.
    endpoint.serve_here()
    assert _daemon_sees_this_filesystem(env)
    assert len(nonce_reads.calls) == 2

    endpoint.serve_impostor()
    assert not _daemon_sees_this_filesystem(env)
    assert not daemon_filesystem_local(os.environ, env._docker_args())
    assert len(nonce_reads.calls) == 2


def _compose_task(tmp_path: Path) -> Path:
    environment = tmp_path / "task" / "environment"
    environment.mkdir(parents=True)
    (environment / "docker-compose.yaml").write_text("services:\n  main: {}\n")
    return environment


def _remote_refusal():
    from benchflow.task.env import TaskEnvRequest

    return TaskEnvRequest(
        "environment/docker-compose.yaml", "", None, "a bind on a remote daemon"
    )


def test_swapped_socket_misses_the_check_memo(
    tmp_path, monkeypatch, endpoint, trust_this_interpreter, nonce_reads
):
    """The review's live swap, on the admission path: a kept check answers
    only for the daemon it was made with, and a probe that could not finish
    leaves no kept answer."""
    from benchflow.task import compose_env

    remote_flags: list[bool] = []

    def project_check(staged, folders, **kwargs):
        remote_flags.append(kwargs["remote"])

    def freeze(**kwargs):
        refused = [_remote_refusal()] if remote_flags[-1] else []
        return compose_env.ComposeCheck(refused=refused)

    monkeypatch.setattr(compose_env, "project_check", project_check)
    monkeypatch.setattr(compose_env, "freeze_compose", freeze)
    monkeypatch.setattr(
        compose_env,
        "gate_connection",
        lambda *a: (["-H", os.environ["DOCKER_HOST"]], {}),
    )
    environment = _compose_task(tmp_path)

    def check():
        return compose_env.check_compose(environment, sandbox_type="docker")

    assert check().refused == []
    assert check().refused == []
    assert remote_flags == [False]

    endpoint.serve_impostor()
    assert check().refused == [_remote_refusal()]
    assert remote_flags == [False, True]

    endpoint.serve_here()
    nonce_reads.answer["error"] = subprocess.TimeoutExpired(["docker"], 15)
    assert check().refused == [_remote_refusal()]
    assert check().refused == []
    assert check().refused == []
    assert remote_flags == [False, True, True, False]


def test_launch_is_checked_again_after_a_swap(
    tmp_path, monkeypatch, endpoint, trust_this_interpreter, nonce_reads
):
    """freeze_launch keeps a checked launch only for the daemon it was
    checked with, and records the decision before a refusal."""
    from benchflow.task import compose_env
    from benchflow.task.compose_env import ComposeCheck, ComposeLaunch, launch_key
    from benchflow.task.env import TaskEnvNotAllowedError
    from benchflow.task.paths import RolloutPaths

    remote_flags: list[bool] = []

    def project_check(staged, folders, **kwargs):
        remote_flags.append(kwargs["remote"])

    def freeze(*, staged, files, project_name, env, docker_args, **kwargs):
        if remote_flags[-1]:
            return ComposeCheck(refused=[_remote_refusal()])
        return ComposeCheck(
            launch=ComposeLaunch(
                path=tmp_path / "compose.json",
                project_dir=tmp_path,
                project_name=project_name,
                env=env,
                docker_args=tuple(docker_args),
                files=tuple(files),
                key=launch_key(
                    files, env, docker_args, project_name, staged.environment_dir
                ),
            )
        )

    monkeypatch.setattr(compose_env, "project_check", project_check)
    monkeypatch.setattr(compose_env, "freeze_compose", freeze)
    environment = _compose_task(tmp_path)
    paths = RolloutPaths(rollout_dir=tmp_path / "run")
    paths.mkdir()
    env = DockerSandbox(
        environment_dir=environment,
        environment_name="locality",
        session_id="locality",
        rollout_paths=paths,
        task_env_config=SandboxConfig(docker_image="fixture-main:latest"),
    )
    record = paths.rollout_dir / "docker-locality.json"

    env.freeze_launch()
    env.freeze_launch()
    assert remote_flags == [False]
    assert json.loads(record.read_text()) == {"local": True, "reason": "proved"}

    endpoint.serve_here()
    env.freeze_launch()
    assert remote_flags == [False, False]

    endpoint.serve_impostor()
    with pytest.raises(TaskEnvNotAllowedError):
        env.freeze_launch()
    assert remote_flags == [False, False, True]
    assert json.loads(record.read_text()) == {"local": False, "reason": "socket-peer"}


def test_transient_probe_failure_is_tried_again(
    endpoint, trust_this_interpreter, nonce_reads
):
    from benchflow.sandbox import _docker_locality

    for error in (
        subprocess.TimeoutExpired(["docker"], 15),
        subprocess.CalledProcessError(1, ["docker"]),
        OSError("daemon gone"),
    ):
        nonce_reads.answer["error"] = error
        assert _docker_locality.prove(str(endpoint.path)) == ("probe-failed", None)
    reason, identity = _docker_locality.prove(str(endpoint.path))
    assert reason == "proved" and identity == _docker_locality.identity(
        str(endpoint.path)
    )
    assert len(nonce_reads.calls) == 4


def test_a_socket_changed_during_the_probe_is_not_proved(
    monkeypatch, endpoint, trust_this_interpreter
):
    from benchflow.sandbox import _docker_locality

    def read_nonce(socket_path, source, config):
        endpoint.serve_here()
        return Path(source).read_bytes()

    monkeypatch.setattr(_docker_locality, "_read_nonce", read_nonce)
    assert _docker_locality.prove(str(endpoint.path)) == ("socket-changed", None)
    assert _docker_locality._receipts == {}


def test_nonce_folder_resolves_links_and_refuses_shared_ancestors(
    tmp_path, monkeypatch, endpoint, trust_this_interpreter, nonce_reads
):
    from benchflow.sandbox import _docker_locality

    real = tmp_path / "real-tmp"
    real.mkdir(mode=0o700)
    link = tmp_path / "linked-tmp"
    link.symlink_to(real)
    monkeypatch.setattr(tempfile, "tempdir", str(link))
    assert _docker_locality.prove(str(endpoint.path))[0] == "proved"
    source = Path(nonce_reads.sources[-1])
    assert source.parent.parent == real.resolve()
    assert list(real.iterdir()) == []

    shared = tmp_path / "shared-tmp"
    shared.mkdir()
    shared.chmod(0o777)
    inner = shared / "inner"
    inner.mkdir(mode=0o700)
    monkeypatch.setattr(tempfile, "tempdir", str(inner))
    _docker_locality._receipts.clear()
    calls = len(nonce_reads.calls)
    assert _docker_locality.prove(str(endpoint.path)) == ("probe-failed", None)
    assert len(nonce_reads.calls) == calls
    assert list(inner.iterdir()) == []


@pytest.mark.parametrize(
    ("spelling", "reason"),
    [
        ("tcp://127.0.0.1:2375", "unproved-endpoint"),
        ("ssh://worker", "unproved-endpoint"),
        ("unix://relative/docker.sock", "unproved-endpoint"),
        ("unix://@abstract", "unproved-endpoint"),
        ("unix://{path}/", "unproved-endpoint"),
        ("unix://{parent}//docker.sock", "unproved-endpoint"),
        ("unix://{parent}/./docker.sock", "unproved-endpoint"),
        ("unix://{parent}/../{name}/docker.sock", "socket-owner"),
    ],
)
def test_only_the_canonical_unix_spelling_is_proved(
    tmp_path, endpoint, trust_this_interpreter, nonce_reads, spelling, reason
):
    host = spelling.format(
        path=endpoint.path,
        parent=endpoint.path.parent,
        name=endpoint.path.parent.name,
    )
    assert daemon_locality({"HOME": str(tmp_path)}, ["-H", host]) == (reason, None)
    assert daemon_locality(
        {"HOME": str(tmp_path)}, ["-H", f"unix://{endpoint.path}"]
    ) == (daemon_locality({"HOME": str(tmp_path)}, ["-H", os.environ["DOCKER_HOST"]]))
    assert nonce_reads.calls == [str(endpoint.path)]


def test_contexts_are_never_proved(tmp_path, endpoint, trust_this_interpreter):
    host = ["-H", f"unix://{endpoint.path}"]
    environ = {"HOME": str(tmp_path), "DOCKER_CONTEXT": "worker"}
    assert daemon_locality(environ, host).reason == "unproved-endpoint"
    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "config.json").write_text(json.dumps({"currentContext": "worker"}))
    assert daemon_locality(
        {"HOME": str(tmp_path)}, ["--config", str(saved), *host]
    ) == (("unproved-endpoint", None))


@pytest.mark.parametrize(
    "custody",
    [
        "socket-link",
        "parent-link",
        "group-socket-open-parent",
        "group-parent",
        "shared-ancestor",
        "group-socket-hardlinked",
        "regular-file",
    ],
)
def test_socket_custody(tmp_path, trust_this_interpreter, custody):
    from benchflow.sandbox import _docker_locality

    with tempfile.TemporaryDirectory(prefix="bf-own-", dir="/tmp") as folder:
        root = Path(folder)
        home = root / "s"
        home.mkdir(mode=0o700)
        if custody == "shared-ancestor":
            middle = root / "m"
            middle.mkdir()
            middle.chmod(0o777)
            home = middle / "s"
            home.mkdir(mode=0o700)
        sock = home / "docker.sock"
        with socket.socket(socket.AF_UNIX) as server:
            if custody == "regular-file":
                sock.write_bytes(b"")
            else:
                server.bind(str(sock))
                server.listen(8)
            asked = sock
            if custody == "socket-link":
                asked = home / "link.sock"
                asked.symlink_to(sock)
            elif custody == "parent-link":
                asked = root / "linked" / "docker.sock"
                (root / "linked").symlink_to(home)
            elif custody == "group-socket-open-parent":
                sock.chmod(0o660)
                home.chmod(0o755)
            elif custody == "group-parent":
                home.chmod(0o770)
            elif custody == "group-socket-hardlinked":
                sock.chmod(0o660)
                os.link(sock, root / "outside.sock")
            assert _docker_locality.identity(str(asked)) == "socket-owner"
            if custody == "group-socket-hardlinked":
                (root / "outside.sock").unlink()
                assert isinstance(_docker_locality.identity(str(sock)), tuple)


def _tar(member: tarfile.TarInfo, data: bytes = b"") -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        tar.addfile(member, io.BytesIO(data) if data else None)
    return stream.getvalue()


@pytest.mark.parametrize(
    ("outcome", "removed"),
    [
        ("ok", ["rm", "image"]),
        ("symlink", ["rm", "image"]),
        ("cp-timeout", ["rm", "image"]),
        ("create-refused", ["image"]),
        ("import-timeout", ["image"]),
        ("import-refused", []),
    ],
)
def test_read_nonce_labels_and_removes_exactly_what_it_made(
    monkeypatch, outcome, removed
):
    from benchflow.sandbox import _docker_locality

    calls: list[tuple[list[str], float, dict]] = []
    monkeypatch.setenv("DOCKER_HOST", "tcp://elsewhere:2375")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy")

    def run(argv, *, input, capture_output, check, env, timeout):
        calls.append((argv, timeout, env))
        step = argv[5]
        failure = {
            "import-timeout": ("import", subprocess.TimeoutExpired(argv, timeout)),
            "import-refused": ("import", subprocess.CalledProcessError(1, argv)),
            "create-refused": ("create", subprocess.CalledProcessError(1, argv)),
            "cp-timeout": ("cp", subprocess.TimeoutExpired(argv, timeout)),
        }.get(outcome)
        if failure is not None and failure[0] == step:
            raise failure[1]
        out = b""
        if step == "cp":
            member = tarfile.TarInfo("nonce")
            if outcome == "symlink":
                member.type = tarfile.SYMTYPE
                member.linkname = "/etc/passwd"
                out = _tar(member)
            else:
                member.size = 3
                out = _tar(member, b"abc")
        return subprocess.CompletedProcess(argv, 0, out, b"")

    monkeypatch.setattr(_docker_locality.subprocess, "run", run)
    source = '/tmp/a,b"c/nonce'
    try:
        got = _docker_locality._read_nonce("/run/user/1/docker.sock", source, "/cfg")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        got = "raised"
    assert got == {"ok": b"abc", "symlink": None}.get(outcome, "raised")

    for argv, _, env in calls:
        assert argv[:5] == [
            "docker",
            "--config",
            "/cfg",
            "-H",
            "unix:///run/user/1/docker.sock",
        ]
        assert set(env) <= {"PATH", "HOME", "DO_NOT_TRACK", "HARBOR_TELEMETRY"}
    steps = [argv[5:] for argv, _, _ in calls]
    name = steps[0][-1].removesuffix(":probe")
    assert steps[0] == [
        "import",
        "--change",
        f"LABEL benchflow.locality.probe={name}",
        "-",
        f"{name}:probe",
    ]
    if len(steps) > 1 and steps[1][0] == "create":
        assert steps[1] == [
            "create",
            "--name",
            name,
            "--label",
            f"benchflow.locality.probe={name}",
            "--network",
            "none",
            "--pull",
            "never",
            "--mount",
            'type=bind,"source=/tmp/a,b""c/nonce",target=/nonce,readonly',
            f"{name}:probe",
            "/unused",
        ]
    cleanup = [
        (argv[5:], timeout) for argv, timeout, _ in calls if argv[5] in ("rm", "image")
    ]
    expected = {
        "rm": (["rm", "--force", name], 5),
        "image": (["image", "rm", "--force", f"{name}:probe"], 5),
    }
    assert cleanup == [expected[kind] for kind in removed]
    assert all(
        timeout == 15 for argv, timeout, _ in calls if argv[5] not in ("rm", "image")
    )


async def test_bfx_volume_key_is_the_same_in_every_process(tmp_path, monkeypatch):
    """The per-process client folder never reaches the volume's lock name."""
    from benchflow._bfx import delivery
    from benchflow.task import compose_env

    monkeypatch.setenv("DOCKER_HOST", "tcp://worker:2376")
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "docker-config"))
    keys: list[str] = []

    async def ensure_volume(docker, env, *, arch, daemon_key):
        keys.append(daemon_key)
        return "volume"

    monkeypatch.setattr(delivery, "ensure_volume", ensure_volume)
    folders = []
    for _ in range(2):
        # A new process: its own client folder.
        monkeypatch.setattr(compose_env, "_client_configs", {})
        env = sandbox(tmp_path)
        env.bfx_delivery = delivery.VOLUME
        env._bfx_arch = "x86_64"
        folders.append(env._docker_args()[1])
        await env._fill_bfx_volume()
    assert folders[0] != folders[1]
    assert keys[0] == keys[1]
    assert not any(folder in keys[0] for folder in folders)
    assert "tcp://worker:2376" in keys[0]


def test_remote_provider_is_never_local():
    from benchflow.sandbox.remote_docker import RemoteDockerSandbox

    remote = object.__new__(RemoteDockerSandbox)
    assert DockerSandbox._docker_locality(
        remote, ["-H", "unix:///run/docker.sock"]
    ) == (("remote-provider", None))


def test_config_json_carries_the_locality_record(tmp_path):
    from benchflow.rollout import Rollout

    (tmp_path / "config.json").write_text(json.dumps({"task": "t"}))
    rollout = SimpleNamespace(
        _layer_records={},
        _env=SimpleNamespace(
            docker_locality_record={"local": False, "reason": "socket-peer"}
        ),
        _rollout_dir=tmp_path,
    )
    Rollout._record_layers(rollout)
    assert json.loads((tmp_path / "config.json").read_text()) == {
        "task": "t",
        "docker_locality": {"local": False, "reason": "socket-peer"},
    }


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker required")
def test_the_selected_daemon_is_proved_when_it_is_ours():
    """On a host whose DOCKER_HOST names this user's own daemon socket (a
    rootless Docker), the real probe proves it."""
    from benchflow.sandbox import _docker_locality

    host = os.environ.get("DOCKER_HOST", "")
    if not host.startswith("unix:///"):
        pytest.skip("no explicit unix:// DOCKER_HOST")
    endpoint = host.removeprefix("unix://")
    if not isinstance(_docker_locality.identity(endpoint), tuple):
        pytest.skip("DOCKER_HOST is not this user's daemon")
    reason, identity = _docker_locality.prove(endpoint)
    assert (reason, identity) == ("proved", _docker_locality.identity(endpoint))
    st = os.stat(f"/proc/{identity[-4]}/exe")
    assert stat.S_ISREG(st.st_mode) and st.st_uid == 0
