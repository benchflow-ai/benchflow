"""The script inside a command that names the shell that ran it."""

from __future__ import annotations

import shlex

_SHELLS = frozenset({"bash", "sh", "zsh", "dash"})


def unwrap_shell(command: str) -> str:
    """The script of ``/bin/bash -lc '<script>'``, the form Codex reports a
    model's shell command in; any other command unchanged."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return command
    if (
        len(parts) == 3
        and parts[0].rsplit("/", 1)[-1] in _SHELLS
        and parts[1] in ("-lc", "-c")
    ):
        return parts[2]
    return command
