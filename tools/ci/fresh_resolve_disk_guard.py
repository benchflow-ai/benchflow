"""Stop a hosted fresh-resolve shard while the runner can still save its log."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

RESERVE_BYTES = 4 * 1024**3
POLL_SECONDS = 2


def _has_space(paths: list[Path]) -> bool:
    for path in paths:
        free = shutil.disk_usage(path).free
        if free < RESERVE_BYTES:
            print(
                f"fresh_resolve: {path} has {free // 1024**2} MiB free, below the "
                f"{RESERVE_BYTES // 1024**2} MiB reserve. Stopping the shard to "
                "preserve runner logs.",
                file=sys.stderr,
                flush=True,
            )
            return False
    return True


def _temp_roots() -> list[Path]:
    return list(
        dict.fromkeys(
            Path(path).resolve()
            for path in (os.getenv("TMPDIR"), "/tmp", os.getenv("RUNNER_TEMP"))
            if path and Path(path).is_dir()
        )
    )


def _report_usage(workers: Path) -> None:
    for worker in sorted(workers.glob("gw[0-9]*")):
        if worker.suffix:
            continue
        print(f"{worker.name}: {worker.read_text().strip() or 'idle'}", file=sys.stderr)
    for root in _temp_roots():
        print(f"Largest temporary directories under {root} (KiB):", file=sys.stderr)
        result = subprocess.run(
            ["du", "-xk", "--max-depth=4", "--", str(root)],
            stdout=subprocess.PIPE,
        )
        rows = []
        for row in result.stdout.splitlines():
            size, sep, name = row.partition(b"\t")
            if sep and size.isdigit():
                rows.append((int(size), os.fsdecode(name)))
        for size_kib, name in sorted(rows, reverse=True)[:25]:
            print(f"{size_kib}\t{name}", file=sys.stderr)


def run(command: list[str], paths: list[Path]) -> int:
    with tempfile.TemporaryDirectory(prefix="fresh-resolve-workers-") as directory:
        workers = Path(directory)
        if not _has_space(paths):
            _report_usage(workers)
            return 2
        return _monitor(command, paths, workers)


def _monitor(command: list[str], paths: list[Path], workers: Path) -> int:
    shard = subprocess.Popen(
        command,
        start_new_session=True,
        env={**os.environ, "BENCHFLOW_TEST_WORKERS": str(workers)},
    )
    try:
        while True:
            try:
                return shard.wait(timeout=POLL_SECONDS)
            except subprocess.TimeoutExpired:
                if not _has_space(paths):
                    # Stop writers before walking directories or reading worker state.
                    with suppress(ProcessLookupError):
                        os.killpg(shard.pid, signal.SIGSTOP)
                    _report_usage(workers)
                    return 2
    finally:
        if shard.poll() is None:
            # Stop pytest, its workers and the foreground command as one group.
            with suppress(ProcessLookupError):
                os.killpg(shard.pid, signal.SIGKILL)
            shard.wait()


if __name__ == "__main__":
    # The job writes the wheel and venv under RUNNER_TEMP, Docker layers on
    # the root disk, test scratch in TMPDIR and package caches in HOME.
    if not os.environ.get("RUNNER_TEMP"):
        sys.exit("fresh_resolve: set RUNNER_TEMP to the shard work directory")
    paths = [
        Path("/"),
        Path(os.environ["RUNNER_TEMP"]),
        Path(tempfile.gettempdir()),
        Path.home(),
    ]
    docker = Path("/var/lib/docker")
    if docker.is_dir():
        paths.append(docker)
    sys.exit(run(sys.argv[1:], paths))
