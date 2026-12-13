"""Task trees that sort their tasks into subfolders run from the top folder.

Guards the recursive discovery from the pull request that added
``find_nested_task_dirs``: before it, ``bench run`` on a folder whose tasks sit
in subfolders (Terminal-Bench-Science's ``tasks/<domain>/<field>/<task>``)
found no task, and only a leaf field folder ran.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from benchflow._utils import benchmark_repos as br
from benchflow._utils.task_authoring import tasks_root_entry_refusal
from benchflow.evaluation import Evaluation, EvaluationConfig
from benchflow.task.discovery import (
    NestedTaskDiscoveryError,
    find_nested_task_dirs,
    plan_run_tasks_root,
    resolve_run_tasks_root,
    resolve_task_collection_root,
)


def _task(root: Path) -> Path:
    root.mkdir(parents=True)
    for folder in ("environment", "verifier", "oracle"):
        (root / folder).mkdir()
    (root / "task.toml").write_text('version = "1.0"\n')
    (root / "instruction.md").write_text("Write the answer.\n")
    (root / "environment" / "Dockerfile").write_text("FROM alpine:3.20\n")
    (root / "verifier" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    (root / "oracle" / "solve.sh").write_text("#!/bin/sh\nexit 0\n")
    return root


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(br, "_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setenv("BENCHFLOW_TASK_FORMAT_CACHE", str(tmp_path / "fmt-cache"))


@pytest.fixture
def tree(tmp_path) -> Path:
    """``tasks/<domain>/<field>/<task>``, as Terminal-Bench-Science lays it out."""
    root = tmp_path / "tbs" / "tasks"
    _task(root / "physical-sciences" / "physics" / "spin-glass")
    _task(root / "physical-sciences" / "astronomy" / "orbit-fit")
    _task(root / "life-sciences" / "biology" / "gene-panel")
    (root / "README.md").write_text("not a task\n")
    return root


def test_finds_every_task_below_in_path_order(tree):
    found = find_nested_task_dirs(tree)
    assert [p.relative_to(tree).as_posix() for p in found] == [
        "life-sciences/biology/gene-panel",
        "physical-sciences/astronomy/orbit-fit",
        "physical-sciences/physics/spin-glass",
    ]


def test_does_not_search_inside_a_task_hidden_folders_or_links(tree, tmp_path):
    inner = tree / "physical-sciences" / "physics" / "spin-glass" / "environment"
    _task(inner / "fixture-task")  # a task-shaped fixture inside a task
    _task(tree / ".git" / "hidden-task")
    outside = _task(tmp_path / "elsewhere" / "outside-task")
    (tree / "linked").symlink_to(outside.parent, target_is_directory=True)
    names = [p.name for p in find_nested_task_dirs(tree)]
    assert names == ["gene-panel", "orbit-fit", "spin-glass"]


def test_depth_and_folder_limits(tree):
    assert find_nested_task_dirs(tree, max_depth=2) == []
    assert len(find_nested_task_dirs(tree, max_depth=3)) == 3
    with pytest.raises(NestedTaskDiscoveryError, match="more than 2 folders"):
        find_nested_task_dirs(tree, max_folders=2)


def test_nested_tree_resolves_to_a_flat_folder_of_task_links(tree):
    view = resolve_run_tasks_root(tree)
    assert view != tree
    entries = sorted(os.listdir(view))
    assert entries == ["gene-panel", "orbit-fit", "spin-glass"]
    for name in entries:
        assert (view / name).is_symlink()
        assert (view / name).resolve() == next(
            p for p in find_nested_task_dirs(tree) if p.name == name
        )
        # bench run's own rule for a tasks root takes each link as its task.
        assert tasks_root_entry_refusal(view, name) is None
    # Deterministic: the same tree gives the same folder, so a resume finds it.
    assert resolve_run_tasks_root(tree) == view
    # The repository root above the tasks folder resolves to the same tasks:
    # its tasks/ folder is searched first, so fixtures elsewhere stay out.
    _task(tree.parent / "ci_checks" / "test-tasks" / "fixture")
    assert resolve_run_tasks_root(tree.parent) == view


def test_an_evaluation_selects_the_nested_tasks(tree, tmp_path):
    job = Evaluation(
        tasks_dir=resolve_run_tasks_root(tree),
        jobs_dir=tmp_path / "jobs",
        preflight=False,
        config=EvaluationConfig(agent="oracle"),
    )
    assert [p.name for p in job._get_task_dirs()] == [
        "gene-panel",
        "orbit-fit",
        "spin-glass",
    ]


def test_two_tasks_with_one_name_are_refused(tree):
    _task(tree / "earth-sciences" / "physics" / "spin-glass")
    with pytest.raises(NestedTaskDiscoveryError) as err:
        resolve_run_tasks_root(tree)
    message = str(err.value)
    assert "'spin-glass'" in message
    assert "earth-sciences/physics/spin-glass" in message
    assert "physical-sciences/physics/spin-glass" in message


def test_flat_inputs_resolve_as_before(tmp_path, tree):
    flat = tmp_path / "flat"
    _task(flat / "a")
    snapshot = tmp_path / "snapshot"
    _task(snapshot / "tasks" / "b")
    empty = tmp_path / "empty"
    empty.mkdir()
    for resolve in (resolve_task_collection_root, resolve_run_tasks_root):
        assert resolve(flat) == flat
        assert resolve(flat / "a") == flat / "a"
        assert resolve(snapshot) == snapshot / "tasks"
        assert resolve(empty) == empty
    assert not (tmp_path / "cache").exists()
    # The source detectors' check stays one level deep: a foreign benchmark
    # with task-shaped folders far down is still adapted, not run as is.
    assert resolve_task_collection_root(tree) == tree


def test_a_task_in_the_view_records_its_real_source_path(tree):
    """A repository source (``bench run org/repo/tasks``) names each task by
    its own path, and hashes the folder the link reaches."""
    view = resolve_run_tasks_root(tree)
    provenance = {"resolved_sha": "a" * 40, "path": "tasks", "local_path": str(tree)}
    got = br.task_source_provenance(provenance, view / "spin-glass")
    real = (tree / "physical-sciences" / "physics" / "spin-glass").resolve()
    assert got["path"] == "tasks/physical-sciences/physics/spin-glass"
    assert got["local_path"] == str(real)
    assert got["file_hashes"] == br.task_file_hashes(real)


def test_bench_run_dry_run_lists_the_nested_tasks(tree, tmp_path, monkeypatch):
    """``bench run tasks/`` on a nested tree plans every task below it."""
    from typer.testing import CliRunner

    from benchflow.cli.main import app

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app,
        ["run", str(tree), "--agent", "oracle", "--sandbox", "docker", "--dry-run"],
    )
    assert "Tasks:     3 from" in result.output, result.output
    # The run says what it found and where it looked before anything builds.
    assert f"Found 3 tasks below {tree} (searched all of {tree}" in result.output


def test_bench_run_names_both_tasks_that_share_a_name(tree, tmp_path, monkeypatch):
    """The refusal is a usage error with a next step, not a crash."""
    from typer.testing import CliRunner

    from benchflow.cli.main import app

    _task(tree / "earth-sciences" / "physics" / "spin-glass")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app,
        ["run", str(tree), "--agent", "oracle", "--sandbox", "docker", "--dry-run"],
    )
    # The entry point prints an expected error as one message and its next
    # step, with no traceback or crash log (cli/_errors.py).
    from benchflow.cli._errors import expected_error_parts, is_expected

    exc = result.exception
    assert isinstance(exc, NestedTaskDiscoveryError), result.output
    assert is_expected(exc)
    text, step = expected_error_parts(exc)
    assert "named 'spin-glass'" in text
    assert step == "run a folder that holds only one of them"


def test_names_that_differ_only_in_case_are_refused(tree):
    """Review S5 of PR #1276: on a case-insensitive disk (macOS's default)
    ``Spin-Glass`` and ``spin-glass`` are one folder entry, and making the view
    crashed with a raw FileExistsError. They are refused on every disk."""
    _task(tree / "earth-sciences" / "geology" / "Spin-Glass")
    with pytest.raises(NestedTaskDiscoveryError) as caught:
        resolve_run_tasks_root(tree)
    text = str(caught.value)
    assert "named 'Spin-Glass' and 'spin-glass'" in text
    assert "earth-sciences/geology/Spin-Glass" in text
    assert "physical-sciences/physics/spin-glass" in text


def test_a_link_clash_while_making_the_view_is_a_clean_error(tree, monkeypatch):
    """The backstop: the FileExistsError a case-insensitive disk raises for a
    clashing link becomes the same usage error, and no staging folder stays."""
    from benchflow.task import discovery

    real_symlink = os.symlink
    made = []

    def clashing_symlink(src, dst, target_is_directory=False):
        if made:
            raise FileExistsError(17, "File exists", str(dst))
        made.append(dst)
        real_symlink(src, dst, target_is_directory=target_is_directory)

    monkeypatch.setattr(discovery.os, "symlink", clashing_symlink)
    with pytest.raises(NestedTaskDiscoveryError, match=r"Two tasks below .* named"):
        resolve_run_tasks_root(tree)
    views = br._cache_path(".task-views")
    assert not views.exists() or list(views.iterdir()) == []


def test_a_repository_root_says_how_many_tasks_it_found_and_where(tmp_path):
    """Review S6 of PR #1276: ``bench run .`` at a repository root with no
    ``tasks/`` folder used to find no task; it now runs every task below, so
    the run names the count and the folder it searched."""
    repo = tmp_path / "repo"
    _task(repo / "docs" / "examples" / "primes")
    _task(repo / "benchmarks" / "demo" / "tasks" / "shipping")
    found = plan_run_tasks_root(repo)
    assert sorted(p.name for p in found.path.iterdir()) == ["primes", "shipping"]
    assert found.note == (
        f"Found 2 tasks below {repo} (searched all of {repo}, as it has no "
        f"tasks/ folder)"
    )


def test_tasks_folder_wins_and_names_the_tasks_left_out(tmp_path):
    """Review S7 of PR #1276: the ``tasks/``-first rule dropped tasks outside
    ``tasks/`` with no message."""
    repo = tmp_path / "repo"
    _task(repo / "tasks" / "dom" / "t1")
    _task(repo / "extra" / "dom" / "t2")
    found = plan_run_tasks_root(repo)
    assert [p.name for p in found.path.iterdir()] == ["t1"]
    assert found.note is not None
    assert found.note.startswith(
        f"Found 1 task below {repo / 'tasks'} (searched {repo / 'tasks'} only); "
        f"1 more task folder below {repo} outside tasks/ (such as extra/dom/t2)"
    )


def test_a_tasks_folder_that_is_a_link_is_named(tmp_path):
    """Review S7 of PR #1276: a ``tasks`` link was skipped silently, and the
    run then found no task with no reason given."""
    real = tmp_path / "real-tasks"
    _task(real / "dom" / "field" / "t1")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tasks").symlink_to(real, target_is_directory=True)
    found = plan_run_tasks_root(repo)
    assert found.path == repo
    assert found.note == (
        f"{repo / 'tasks'} is a link to {os.path.realpath(real)} and was not "
        f"searched (links are never followed); name that folder to run its tasks"
    )
    # Named directly, the folder runs.
    assert [p.name for p in resolve_run_tasks_root(real).iterdir()] == ["t1"]


def test_a_flat_folder_prints_no_note(tmp_path, tree):
    leaf = tree / "physical-sciences" / "physics"
    assert plan_run_tasks_root(leaf).note is None


def test_a_changed_tree_gets_a_new_view_and_the_old_one_stays(tree):
    """Review S8 of PR #1276: a view is never removed, so a job resumed from
    its record (``Evaluation.resume(job_dir)`` with no ``tasks_dir``) reads
    the task list it started with, while the same ``bench run <folder>``
    again builds a view of the tree as it is now."""
    first = resolve_run_tasks_root(tree)
    assert resolve_run_tasks_root(tree) == first
    _task(tree / "earth-sciences" / "geology" / "core-sample")
    second = resolve_run_tasks_root(tree)
    assert second != first
    assert sorted(p.name for p in first.iterdir()) == [
        "gene-panel",
        "orbit-fit",
        "spin-glass",
    ]
    assert sorted(p.name for p in second.iterdir()) == [
        "core-sample",
        "gene-panel",
        "orbit-fit",
        "spin-glass",
    ]
