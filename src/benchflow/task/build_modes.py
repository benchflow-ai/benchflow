"""File modes for a private copy of an image build context."""

from __future__ import annotations

import logging
import os
import stat
import subprocess
import threading
from pathlib import Path

_warned_git_failures: set[str] = set()
_warning_lock = threading.Lock()


def _log_git_fallback(reason: str) -> None:
    with _warning_lock:
        if reason in _warned_git_failures:
            return
        _warned_git_failures.add(reason)
    logging.getLogger(__name__).warning(
        "Cannot read recorded build modes (%s). Using local executable bits.", reason
    )


def _recorded_modes(source: Path, pathspec: str = ".") -> dict[str, int]:
    try:
        if not any((p / ".git").exists() for p in (source, *source.parents)):
            return {}
        # Read the index once, including staged additions and linked worktrees.
        # No monitor, optional index writes, ambient repository or lazy fetch.
        output = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "--literal-pathspecs",
                "-c",
                "core.fsmonitor=false",
                "ls-files",
                "--stage",
                "-z",
                "--",
                pathspec,
            ],
            cwd=source,
            env={
                **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
                "GIT_ALLOW_PROTOCOL": "",
                "GIT_NO_LAZY_FETCH": "1",
            },
            timeout=5,
            check=True,
            capture_output=True,
        ).stdout
        modes = {}
        for record in output.split(b"\0"):
            if record:
                metadata, name = record.split(b"\t", 1)
                mode, _, stage = metadata.split()
                if stage == b"0" and mode in (b"100644", b"100755"):
                    modes[os.fsdecode(name)] = int(mode, 8) & 0o777
        return modes
    except subprocess.TimeoutExpired:
        _log_git_fallback("git ls-files timed out")
    except subprocess.CalledProcessError as exc:
        reason = f"git ls-files exited with status {exc.returncode}"
        if b"dubious ownership" in (exc.stderr or b""):
            reason += ", dubious ownership"
        _log_git_fallback(reason)
    except (OSError, ValueError) as exc:
        _log_git_fallback(type(exc).__name__)
    return {}


def portable_file_mode(mode: int) -> int:
    """Mode used for regular files in portable task archives."""
    return 0o755 if mode & 0o111 else 0o644


def apply_build_modes(source: Path, copy: Path) -> None:
    """Set modes on the private copy only. Never chmod through a copied link.

    The registry digest hashes paths and bytes, not modes. For untracked
    files, use the Hub task archive rule: any execute bit selects 0755.
    """
    if copy.is_symlink():
        return
    if copy.is_file():
        recorded = _recorded_modes(source.parent, source.name)
        copy.chmod(recorded.get(source.name, portable_file_mode(copy.stat().st_mode)))
        return
    if not copy.is_dir():
        return
    recorded = _recorded_modes(source)
    for folder, _, names in copy.walk():
        folder.chmod(0o755)
        for name in names:
            path = folder / name
            mode = path.lstat().st_mode
            if stat.S_ISREG(mode):
                path.chmod(
                    recorded.get(
                        path.relative_to(copy).as_posix(),
                        portable_file_mode(mode),
                    )
                )
