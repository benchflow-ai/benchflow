"""Prove that an explicitly selected Linux Docker socket shares our files."""

from __future__ import annotations

import csv
import io
import os
import secrets
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from benchflow._bfx.delivery import _member_bytes

#: The label on the probe's image and container; its value is the probe's
#: own random name, so removal never reaches another object.
PROBE_LABEL = "benchflow.locality.probe"

#: Where an installed Docker keeps its daemon, besides beside the docker CLI.
_SYSTEM_BIN_DIRS = (
    "/usr/bin",
    "/usr/sbin",
    "/usr/local/bin",
    "/usr/local/sbin",
    "/bin",
    "/sbin",
)
_DAEMON_NAMES = ("dockerd", "rootlesskit")

#: A daemon's identity: the socket (device, inode, owner, mode, change
#: time, which tells a new socket from one that reused a freed inode) and
#: its folder (device, inode, owner, mode), then the listening peer (pid,
#: start time, executable device and inode). Any change is another daemon,
#: proved again.
Identity = tuple[int, ...]

# Receipts that hold for an identity: a proof, or a readback of other bytes.
# A probe that could not finish (a timeout, a refused step) is not kept and
# is tried again at the next use. The lock keeps concurrent trials from
# running duplicate container probes.
_receipts: dict[Identity, str] = {}
_probe_lock = threading.Lock()


def _replaceable(info: os.stat_result, uid: int) -> bool:
    """Whether a folder lets someone other than root and *uid* swap its entries."""
    return (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid not in (0, uid)
        or bool(info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX)
    )


def _safe_ancestors(path: Path, uid: int) -> bool:
    """Every folder above *path* is a real folder (not a link) whose entries
    only root or *uid* can replace."""
    return not any(_replaceable(folder.lstat(), uid) for folder in path.parents)


def _owned_socket(path: Path, uid: int) -> Identity | None:
    entry = path.lstat()
    parent = path.parent.lstat()
    if (
        not stat.S_ISSOCK(entry.st_mode)
        or entry.st_uid != uid
        or not stat.S_ISDIR(parent.st_mode)
        or parent.st_uid != uid
        or parent.st_mode & 0o022
        # Rootless Docker creates a group-writable socket. That mode is safe
        # inside a folder only the owner can traverse, and only when no other
        # name outside it links to the socket.
        or (entry.st_mode & 0o022 and (parent.st_mode & 0o077 or entry.st_nlink != 1))
        or path.resolve(strict=True) != path
        or not _safe_ancestors(path.parent, uid)
    ):
        return None
    return (
        entry.st_dev,
        entry.st_ino,
        entry.st_uid,
        entry.st_mode,
        entry.st_ctime_ns,
        parent.st_dev,
        parent.st_ino,
        parent.st_uid,
        parent.st_mode,
    )


def _root_owned(path: Path) -> bool:
    """A file only root can change, in folders only root can change."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
        return False
    for folder in path.parents:
        info = folder.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            return False
    return True


def _daemon_binaries() -> set[tuple[int, int]]:
    """The installed dockerd and rootlesskit (device, inode): root's files in
    root's folders, beside the docker CLI or in the system's binary folders."""
    folders = list(_SYSTEM_BIN_DIRS)
    if cli := shutil.which("docker"):
        folders.insert(0, os.path.dirname(os.path.realpath(cli)))
    found: set[tuple[int, int]] = set()
    for folder in dict.fromkeys(folders):
        for name in _DAEMON_NAMES:
            real = Path(os.path.realpath(os.path.join(folder, name)))
            with suppress(OSError):
                if _root_owned(real):
                    info = real.lstat()
                    found.add((info.st_dev, info.st_ino))
    return found


def _start_time(pid: int) -> int:
    """The process's start time in clock ticks (``/proc/<pid>/stat`` field 22)."""
    text = Path(f"/proc/{pid}/stat").read_text()
    return int(text[text.rindex(")") + 2 :].split()[19])


def _docker_peer(path: Path, uid: int) -> Identity | None:
    credentials = struct.Struct("iII")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(2)
        connection.connect(str(path))
        pid, peer_uid, _ = credentials.unpack(
            connection.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, credentials.size
            )
        )
    if peer_uid != uid or pid <= 0 or os.readlink("/proc/self") != str(os.getpid()):
        return None
    # The executable by identity, not by name: a copy of another program
    # named dockerd is another file. The start time read on both sides of
    # the stat ties that file to the same process, not a reused pid.
    started = _start_time(pid)
    exe = os.stat(f"/proc/{pid}/exe")
    if (exe.st_dev, exe.st_ino) not in _daemon_binaries():
        return None
    if _start_time(pid) != started:
        return None
    return (pid, started, exe.st_dev, exe.st_ino)


def identity(endpoint: str) -> Identity | str:
    """The socket at *endpoint* and its listening daemon as they are now, or
    the reason they cannot be proved. A stat and a connection, no container."""
    if sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"):
        return "unsupported-platform"
    path = Path(endpoint)
    # The endpoint Docker is given must be the path checked: no trailing
    # slash, no repeated or dot components.
    if not path.is_absolute() or str(path) != endpoint:
        return "unproved-endpoint"
    uid = os.geteuid()
    try:
        held = _owned_socket(path, uid)
    except (OSError, ValueError, RuntimeError):
        held = None
    if held is None:
        return "socket-owner"
    try:
        peer = _docker_peer(path, uid)
    except (OSError, ValueError):
        peer = None
    if peer is None:
        return "socket-peer"
    return (uid, *held, *peer)


@contextmanager
def _nonce_file(uid: int) -> Iterator[tuple[str, str, bytes]]:
    """A random 0600 ``nonce`` file and an empty client config folder, in a
    new 0700 folder whose every ancestor is a real folder that only root or
    *uid* can change. Yields the file's path, the config folder and the
    bytes; removes exactly what it made."""
    base = os.path.realpath(tempfile.gettempdir())
    folder = tempfile.mkdtemp(prefix="benchflow-locality-", dir=base)
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    made: list[str] = []
    try:
        held = os.fstat(descriptor)
        seen = os.lstat(folder)
        if (
            (held.st_dev, held.st_ino) != (seen.st_dev, seen.st_ino)
            or held.st_uid != uid
            or stat.S_IMODE(held.st_mode) != 0o700
            or not _safe_ancestors(Path(folder), uid)
        ):
            raise OSError(f"the probe folder under {base} is not private")
        nonce = secrets.token_bytes(32)
        fd = os.open(
            "nonce",
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=descriptor,
        )
        made.append("nonce")
        with os.fdopen(fd, "wb") as stream:
            stream.write(nonce)
        os.mkdir("config", 0o700, dir_fd=descriptor)
        made.append("config")
        yield f"{folder}/nonce", f"{folder}/config", nonce
    finally:
        with suppress(OSError):
            if "config" in made:
                os.rmdir("config", dir_fd=descriptor)
            if "nonce" in made:
                os.unlink("nonce", dir_fd=descriptor)
        os.close(descriptor)
        with suppress(OSError):
            os.rmdir(folder)


def _read_nonce(endpoint: str, source: str, config: str) -> bytes | None:
    """Read a bind through a never-started scratch container on network none."""
    name = f"benchflow-locality-{secrets.token_hex(16)}"
    image = f"{name}:probe"
    label = f"{PROBE_LABEL}={name}"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w"):
        pass
    mount = io.StringIO()
    csv.writer(mount, lineterminator="").writerow(
        ["type=bind", f"source={source}", "target=/nonce", "readonly"]
    )
    # Only the selected flags can choose a daemon. The empty config folder
    # cannot inject proxy values or select a context, and no image is pulled
    # or run.
    command = ["docker", "--config", config, "-H", f"unix://{endpoint}"]
    env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "DO_NOT_TRACK", "HARBOR_TELEMETRY")
        if key in os.environ
    }

    def run(*argv: str, data: bytes | None = None, timeout: float = 15) -> bytes:
        return subprocess.run(
            [*command, *argv],
            input=data,
            capture_output=True,
            check=True,
            env=env,
            timeout=timeout,
        ).stdout

    undo: list[list[str]] = []

    def make(removal: list[str], *argv: str, data: bytes | None = None) -> None:
        # A step that timed out may still have made its object: remove it by
        # its exact name. A step Docker refused made nothing.
        undo.append(removal)
        try:
            run(*argv, data=data)
        except subprocess.CalledProcessError:
            undo.pop()
            raise

    try:
        make(
            ["image", "rm", "--force", image],
            "import",
            "--change",
            f"LABEL {label}",
            "-",
            image,
            data=archive.getvalue(),
        )
        make(
            ["rm", "--force", name],
            "create",
            "--name",
            name,
            "--label",
            label,
            "--network",
            "none",
            "--pull",
            "never",
            "--mount",
            mount.getvalue(),
            image,
            "/unused",
        )
        return _member_bytes(run("cp", f"{name}:/nonce", "-"), "nonce")
    finally:
        for removal in reversed(undo):
            with suppress(OSError, subprocess.SubprocessError):
                run(*removal, timeout=5)


def prove(endpoint: str) -> tuple[str, Identity | None]:
    """A receipt for *endpoint*, and the identity it holds for, without
    disclosing the socket path or the probe bytes. The identity is checked
    again after the probe; a proof is kept only for an unchanged daemon."""
    with _probe_lock:
        before = identity(endpoint)
        if isinstance(before, str):
            return before, None
        kept = _receipts.get(before)
        if kept is not None:
            return kept, before
        try:
            with _nonce_file(os.geteuid()) as (source, config, nonce):
                read = _read_nonce(endpoint, source, config)
        except (OSError, subprocess.SubprocessError, tarfile.TarError, EOFError):
            return "probe-failed", None
        if identity(endpoint) != before:
            return "socket-changed", None
        _receipts[before] = "proved" if read == nonce else "bind-readback"
        return _receipts[before], before
