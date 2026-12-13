"""Task-directory discovery helpers shared by eval and artifact writers."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from benchflow.errors import UserError

# How far below the folder you name a nested search looks for tasks, and how
# many folders it may open. Terminal-Bench-Science keeps its tasks three levels
# down (``tasks/<domain>/<field>/<task>``); the limits stop a run pointed at a
# home folder or a whole disk from walking it.
NESTED_TASK_MAX_DEPTH = 6
NESTED_TASK_MAX_FOLDERS = 20_000


class NestedTaskDiscoveryError(ValueError, UserError):
    """A folder's nested tasks can't be listed as one flat set of tasks."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


def is_task_dir(path: Path) -> bool:
    """Return whether *path* is a BenchFlow task package directory."""

    return (path / "task.md").is_file() or (path / "task.toml").is_file()


def contains_immediate_task(path: Path) -> bool:
    """Return whether *path* directly contains one or more task directories."""

    if not path.is_dir():
        return False
    return any(child.is_dir() and is_task_dir(child) for child in path.iterdir())


def find_nested_task_dirs(
    root: Path,
    *,
    max_depth: int = NESTED_TASK_MAX_DEPTH,
    max_folders: int = NESTED_TASK_MAX_FOLDERS,
) -> list[Path]:
    """The task folders anywhere below *root*, in sorted path order.

    The search is deterministic and bounded: it reads folders in name order,
    stops at a task folder (a task's own subfolders are never searched), skips
    hidden folders (``.git``, caches) and folders reached through a link (no
    loops, nothing outside *root*), and looks at most *max_depth* levels below
    *root*. Opening more than *max_folders* folders raises
    :class:`NestedTaskDiscoveryError` instead of returning a partial list.
    """

    found: list[Path] = []
    opened = 0
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        folder, depth = stack.pop()
        opened += 1
        if opened > max_folders:
            raise NestedTaskDiscoveryError(
                f"{root} holds more than {max_folders} folders within "
                f"{max_depth} levels",
                hint="name the folder that holds the tasks",
            )
        try:
            children = sorted(folder.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        subfolders: list[Path] = []
        for child in children:
            if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
                continue
            if is_task_dir(child):
                found.append(child)
            elif depth + 1 < max_depth:
                subfolders.append(child)
        # Reversed so the stack pops them in name order.
        stack.extend((sub, depth + 1) for sub in reversed(subfolders))
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def _nested_task_view(root: Path, task_dirs: list[Path]) -> Path:
    """A flat folder of links, one per task in *task_dirs*, named as the task.

    ``bench run`` takes a tasks root whose entries are task folders or links to
    task folders of the same name, so the links run and resume like the tasks
    themselves. Two tasks with one name are refused, naming both. The view
    lives in the source cache under a name hashed from *root* and its task
    list, and is made once (a temporary folder renamed into place), so the
    same tree gives the same folder on every run and a resume finds it.

    A changed tree (a task added or removed) gets a new view, and the old one
    stays: ``bench run <folder>`` again resumes its job with the new view,
    while :meth:`Evaluation.resume` without ``tasks_dir`` reads the view the
    job recorded, so it resumes the task list the job started with.
    """

    from benchflow._utils import benchmark_repos

    by_name: dict[str, Path] = {}
    by_folded: dict[str, Path] = {}
    for task in task_dirs:
        # Names that differ only in case (or in Unicode form) are one entry
        # on a case-insensitive disk, macOS's default: refuse them on every
        # disk, so a tree runs the same everywhere.
        folded = unicodedata.normalize("NFC", task.name).casefold()
        if folded in by_folded:
            other = by_folded[folded]
            name = (
                repr(task.name)
                if other.name == task.name
                else f"{other.name!r} and {task.name!r}"
            )
            raise NestedTaskDiscoveryError(
                f"Two tasks below {root} are named {name}: "
                f"{other.relative_to(root)} and "
                f"{task.relative_to(root)}",
                hint="run a folder that holds only one of them",
            )
        by_name[task.name] = task
        by_folded[folded] = task
    real_root = root.resolve()
    listing = "\n".join(
        [str(real_root)] + [t.relative_to(root).as_posix() for t in task_dirs]
    )
    key = hashlib.sha256(listing.encode("utf-8")).hexdigest()[:24]
    view = benchmark_repos._cache_path(".task-views", key)
    if view.is_symlink():
        raise NestedTaskDiscoveryError(
            f"{view} is a symbolic link; remove it and run again"
        )
    if view.is_dir():
        return view
    view.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=view.parent))
    try:
        for name, task in sorted(by_name.items()):
            try:
                os.symlink(task.resolve(), staging / name, target_is_directory=True)
            except FileExistsError:
                # The disk folds two names the check above kept apart.
                other = "a task whose name this disk treats as the same"
                raise NestedTaskDiscoveryError(
                    f"Two tasks below {root} are named {name!r}: "
                    f"{task.relative_to(root)} and {other}",
                    hint="run a folder that holds only one of them",
                ) from None
        try:
            os.rename(staging, view)
        except OSError:
            if not view.is_dir():
                raise
            # Another run made the same view first: use it.
            shutil.rmtree(staging, ignore_errors=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return view


def resolve_task_collection_root(path: str | Path) -> Path:
    """Return the directory whose immediate children are task dirs.

    Besides the historical inputs (a single task dir or a parent containing task
    dirs), this accepts dataset snapshots that wrap tasks under ``tasks/``:

    ``snapshot_root/tasks/<task_id>/{instruction.md, task.toml, ...}``

    It looks no deeper, so it can tell a native task source from a foreign
    benchmark (whose own files may hold task-shaped folders far down);
    :func:`resolve_run_tasks_root` also finds tasks in subfolders.
    """

    root = Path(path)
    if is_task_dir(root) or contains_immediate_task(root):
        return root
    nested_tasks = root / "tasks"
    if contains_immediate_task(nested_tasks):
        return nested_tasks
    return root


@dataclass(frozen=True)
class RunTasksRoot:
    """What :func:`plan_run_tasks_root` found: the tasks root to run, and a
    line for the user when the run searched subfolders (or skipped a
    ``tasks`` link), so a surprise shows before any image builds."""

    path: Path
    note: str | None = None


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def plan_run_tasks_root(path: str | Path) -> RunTasksRoot:
    """The tasks root ``bench run`` runs: :func:`resolve_task_collection_root`,
    or, for a tree that sorts its tasks into subfolders (Terminal-Bench-
    Science's ``tasks/<domain>/<field>/<task>``), a flat folder of links to
    every task below *path*'s ``tasks/`` folder when that holds any, else
    below *path* (:func:`find_nested_task_dirs`), made in the source cache.
    Two tasks with one name raise :class:`NestedTaskDiscoveryError`.

    The note says how many tasks a nested search found and where it looked;
    that ``tasks/`` won over task folders elsewhere below *path*; and that a
    ``tasks`` folder which is a link was not searched.
    """

    root = Path(path)
    resolved = resolve_task_collection_root(root)
    if is_task_dir(resolved) or contains_immediate_task(resolved):
        return RunTasksRoot(resolved)
    tasks = root / "tasks"
    linked = ""
    if tasks.is_symlink():
        linked = (
            f"{tasks} is a link to {os.path.realpath(tasks)} and was not "
            f"searched (links are never followed); name that folder to run "
            f"its tasks"
        )
    # A ``tasks/`` folder is searched first, as for a flat snapshot: a
    # repository root also holds fixtures and archived tasks (Terminal-Bench-
    # Science keeps 81 test fixtures under ``ci_checks/``).
    if tasks.is_dir() and not tasks.is_symlink():
        task_dirs = find_nested_task_dirs(tasks)
        if task_dirs:
            note = (
                f"Found {_plural(len(task_dirs), 'task')} below {tasks} "
                f"(searched {tasks} only)"
            )
            try:
                elsewhere = [
                    t
                    for t in find_nested_task_dirs(root)
                    if not t.is_relative_to(tasks)
                ]
            except NestedTaskDiscoveryError:
                elsewhere = []
            if elsewhere:
                note += (
                    f"; {_plural(len(elsewhere), 'more task folder')} below "
                    f"{root} outside tasks/ (such as "
                    f"{elsewhere[0].relative_to(root)}) will not run: name "
                    f"their folder to run them"
                )
            return RunTasksRoot(_nested_task_view(tasks, task_dirs), note)
    if root.is_dir() and not root.is_symlink():
        task_dirs = find_nested_task_dirs(root)
        if task_dirs:
            if linked:
                why = linked
            elif tasks.is_dir():
                why = "its tasks/ folder holds no task"
            else:
                why = "it has no tasks/ folder"
            note = (
                f"Found {_plural(len(task_dirs), 'task')} below {root} "
                f"(searched all of {root}, as {why})"
            )
            return RunTasksRoot(_nested_task_view(root, task_dirs), note)
    return RunTasksRoot(resolved, linked or None)


def resolve_run_tasks_root(path: str | Path) -> Path:
    """The tasks root ``bench run`` runs (:func:`plan_run_tasks_root`)."""

    return plan_run_tasks_root(path).path
