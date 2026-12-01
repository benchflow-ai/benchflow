"""What root reads back from the sandbox during or after grading.

A receipt, the verifier's output folder: BenchFlow reads them as root, and a
process the agent left running is alive through grading in integrity off and
audit. :func:`read_back` admits such a read only when nothing on the path is
the agent's to change: every folder on it is owned by root (or the verifier's
own user) and not writable by group or others, and the entry itself is not a
link and is owned the same way. A path that does not exist passes (the read
finds nothing). It looks with bfx, component by component, following no link.

The output folder's names are read too, so for it (``names``) each name
directly in it must be owned the same way and not be a file with another hard
link, and a reward file must be a file its group and others can't write:
whoever may write it, or rename a file of their own over it, sets the reward.
"""

from __future__ import annotations

import base64
import stat
from typing import Any

from benchflow.task.verifier_outputs import REWARD_NAMES


class ReadBackRefused(RuntimeError):
    """A path root would read back is not BenchFlow's own to trust."""


def _raw_path(entry: dict[str, Any]) -> bytes | None:
    """The bytes of a bfx entry's ``path`` (or ``path_b64``)."""
    text = entry.get("path")
    if isinstance(text, str):
        return text.encode("utf-8", "surrogateescape")
    b64 = entry.get("path_b64")
    if isinstance(b64, str):
        try:
            return base64.b64decode(b64, validate=True)
        except ValueError:
            return None
    return None


async def read_back(
    env: Any,
    path: str,
    *,
    owners: tuple[int, ...] = (0,),
    service: str = "main",
    timeout_sec: int = 30,
    names: bool = False,
) -> None:
    """Admit root's read of *path*, or raise :class:`ReadBackRefused`.

    With *names*, *path* is a folder whose names are read as well: bfx lists
    them, never following a link, and each must pass :func:`_admit_names`."""
    if not path.startswith("/"):
        raise ReadBackRefused(f"{path!r} is not an absolute path")
    from benchflow.sandbox._verifier_links import walker_unavailable

    if service != "main" or walker_unavailable(env) is not None:
        # No bfx to look with (no route, or none delivered): a model agent's
        # sandbox without it is refused before its turn in off and audit
        # (Q4), so only the oracle, strict, and a verifier in another
        # service (a sidecar) read unchecked, a named gap.
        return
    if names:
        path = path.rstrip("/") or "/"
    raw = path.encode("utf-8", "surrogateescape")
    try:
        request: dict[str, Any] = {"paths": [raw.decode("utf-8")]}
        root: dict[str, Any] = {"root": raw.decode("utf-8")}
    except UnicodeDecodeError:
        request = {"paths_b64": [base64.b64encode(raw).decode("ascii")]}
        root = {"root_b64": base64.b64encode(raw).decode("ascii")}
    if names:
        request["walks"] = [{**root, "depth": 1}]
    request.update(acl=False, mounts=False)
    try:
        answer = await env.bfx_call("scan", request, timeout_sec=timeout_sec)
    except Exception as exc:
        raise ReadBackRefused(f"{path}: could not be looked at ({exc})") from exc
    entries = [e for e in answer.get("entries") or () if isinstance(e, dict)]
    inside: list[dict[str, Any]] = []
    if names:
        # The walk's entries (the folder's names) after the path's own.
        under = raw if raw.endswith(b"/") else raw + b"/"
        on_path: list[dict[str, Any]] = []
        for e in entries:
            at = _raw_path(e)
            beneath = at is not None and at != raw and at.startswith(under)
            (inside if beneath else on_path).append(e)
        entries = on_path
    for e in entries:
        if e.get("exists") is False:
            continue
        name = e.get("path") or e.get("path_b64")
        kind = e.get("type")
        uid = e.get("uid")
        mode = e.get("mode")
        if not isinstance(uid, int) or not isinstance(mode, int):
            raise ReadBackRefused(f"{path}: {name} gave no owner or mode")
        if uid not in owners:
            raise ReadBackRefused(f"{path}: {name} is owned by uid {uid}")
        if kind == "link":
            raise ReadBackRefused(f"{path}: {name} is a link")
        last = e is entries[-1]
        sticky_root = uid == 0 and mode & stat.S_ISVTX
        if (
            kind == "dir"
            and mode & (stat.S_IWGRP | stat.S_IWOTH)
            and (last or not sticky_root)
        ):
            # A sticky folder of root's (/run/runtime, /tmp) on the way is no
            # one else's to rename or remove a root-owned entry in.
            raise ReadBackRefused(
                f"{path}: {name} is writable by group or others ({mode & 0o7777:o})"
            )
    if names:
        _admit_names(path, raw, answer, entries, inside, owners)


def _admit_names(
    path: str,
    raw: bytes,
    answer: dict[str, Any],
    entries: list[dict[str, Any]],
    inside: list[dict[str, Any]],
    owners: tuple[int, ...],
) -> None:
    """Refuse the folder *path* unless bfx listed every name directly in it
    (*inside*; *entries* are the path's own) and none is another user's (a
    link included), a file with another hard link, or a reward file that is
    a link or that its group or others may write. Root's download follows a
    link, and the take on a mounted folder copies what the host can read,
    whoever made it. Root's own link that is no reward (test.sh's
    ``latest -> out.txt``) stays test.sh's output."""
    under = raw if raw.endswith(b"/") else raw + b"/"
    for error in answer.get("errors") or ():
        at = _raw_path(error) if isinstance(error, dict) else None
        if at is not None and (at == raw or at.startswith(under)):
            raise ReadBackRefused(
                f"{path}: {at.decode('utf-8', 'replace')} could not be looked "
                f"at ({error.get('op')}: {error.get('error')})"
            )
    folder = next((e for e in entries if _raw_path(e) == raw), None)
    if (
        folder is not None
        and folder.get("exists") is not False
        and folder.get("type") == "dir"
        and folder.get("listing") is not True
    ):
        raise ReadBackRefused(f"{path}: its names were not all listed")
    for e in inside:
        if e.get("exists") is False:
            continue
        name = e.get("path") or e.get("path_b64")
        kind = e.get("type")
        uid = e.get("uid")
        mode = e.get("mode")
        nlink = e.get("nlink")
        if not isinstance(uid, int) or not isinstance(mode, int):
            raise ReadBackRefused(f"{path}: {name} gave no owner or mode")
        base = (_raw_path(e) or b"").rsplit(b"/", 1)[-1]
        reward = base.decode("utf-8", "surrogateescape") in REWARD_NAMES
        if kind == "link" and (reward or uid not in owners):
            raise ReadBackRefused(f"{path}: {name} is a link")
        if uid not in owners:
            raise ReadBackRefused(f"{path}: {name} is owned by uid {uid}")
        if kind != "dir" and nlink != 1:
            # A hard link to a file someone else may write: the folder's
            # close removes these before test.sh too (read-back #5).
            said = (
                f"has {nlink} links" if isinstance(nlink, int) else "gave no link count"
            )
            raise ReadBackRefused(f"{path}: {name} {said}")
        if reward and mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise ReadBackRefused(
                f"{path}: {name} is writable by group or others ({mode & 0o7777:o})"
            )
