"""The CLI's private credential source, inherited by asyncio tasks, not execs."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from benchflow._dotenv import parse_dotenv
from benchflow.errors import UserError

SECRETS_FILE_ENV = "BENCHFLOW_SECRETS_FILE"
_SOURCE: ContextVar[tuple[Path, dict[str, str]] | None] = ContextVar(
    "benchflow_secrets_file", default=None
)
_MODE_ERROR = (
    "--secrets-file needs a regular file you own with no group or other "
    "permissions, in a directory you own with mode 0700."
)


def _read_private(path: Path) -> dict[str, str]:
    # Verify the open file, avoiding a check/open race and a blocking FIFO open.
    # Opening relative to the checked directory also rejects symlink substitution.
    try:
        uid = os.getuid()
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(directory)
            if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700:
                raise UserError(_MODE_ERROR)
            fd = os.open(
                path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
            )
            try:
                info = os.fstat(fd)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != uid
                    or info.st_mode & 0o077
                ):
                    raise UserError(_MODE_ERROR)
                with open(fd, encoding="utf-8", closefd=False) as stream:
                    return parse_dotenv(stream.read())
            finally:
                os.close(fd)
        finally:
            os.close(directory)
    except (AttributeError, OSError, UnicodeError, ValueError):
        raise UserError(_MODE_ERROR) from None


@contextmanager
def secrets_file(path: Path) -> Iterator[None]:
    if (
        os.environ.get("BENCHFLOW_DAEMON", "").lower() in {"1", "on", "auto"}
        or os.environ.get("_BENCHFLOW_DAEMON_WORKER") == "1"
    ):
        raise UserError("--secrets-file cannot be used with BENCHFLOW_DAEMON.")
    path = path.expanduser().absolute()
    values = _read_private(path)
    if values.keys() & os.environ.keys():
        raise UserError(
            "--secrets-file entries must be absent from the exported environment. "
            "Unset those variables before starting BenchFlow."
        )
    if any(
        not re.fullmatch(r"[A-Za-z_][0-9A-Za-z_]*", name) or "\0" in value
        for name, value in values.items()
    ):
        raise UserError("--secrets-file contains an invalid environment entry.")
    from benchflow._utils import staged_secrets

    for name, value in values.items():
        staged_secrets.register_run(name, value)
    token = _SOURCE.set((path, values))
    # LiteLLM imports on the controller for model metadata. Keep its own
    # dotenv loader from exporting values when the private file is named .env.
    dotenv_disabled = os.environ.get("PYTHON_DOTENV_DISABLED")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    try:
        yield
    finally:
        _SOURCE.reset(token)
        if dotenv_disabled is None:
            os.environ.pop("PYTHON_DOTENV_DISABLED", None)
        else:
            os.environ["PYTHON_DOTENV_DISABLED"] = dotenv_disabled


def source_path() -> Path | None:
    source = _SOURCE.get()
    return source[0] if source is not None else None


def runtime_parent() -> Path | None:
    path = source_path()
    return path.parent if path is not None else None


def file_values() -> Mapping[str, str]:
    source = _SOURCE.get()
    return source[1] if source is not None else {}
