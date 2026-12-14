"""Registry datasets whose tasks sit in more than one folder (PR #1274).

Terminal-Bench-Science sorts its tasks by domain and field
(``tasks/<domain>/<field>/<task>``). 0.10.5 refused such an entry with "only a
single tasks directory is supported". A fully pinned nested entry now resolves
to a flat folder of links to its tasks in the source cache, checked against the
pinned digests like a checkout.
"""

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchflow._utils import benchmark_repos
from benchflow._utils.dataset_registry import (
    DatasetDigestMismatchError,
    DatasetResolutionError,
    resolve_dataset,
)
from benchflow._utils.task_authoring import task_digest, tasks_root_entry_refusal

COMMIT = "a" * 40
LAYOUT = {
    "orbit-fit": "physical-sciences/astronomy",
    "phase-diagram": "physical-sciences/chemistry",
    "gene-count": "life-sciences/biology",
}


def _make_task(parent: Path, name: str) -> Path:
    task = parent / name
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text('version = "1.0"\n')
    (task / "instruction.md").write_text(f"Solve {name}.\n")
    (task / "tests" / "test.sh").write_text("exit 0\n")
    return task


@pytest.fixture
def nested(tmp_path, monkeypatch):
    """A checkout with tasks under tasks/<domain>/<field>/, and the cache."""
    checkout = tmp_path / "checkout"
    for name, field in LAYOUT.items():
        _make_task(checkout / "tasks" / field, name)
    calls = []

    def fake_resolve(repo, path=None, ref=None):
        calls.append({"repo": repo, "path": path, "ref": ref})
        return SimpleNamespace(
            path=checkout / path,
            provenance={
                "resolved_sha": COMMIT,
                "path": path,
                "local_path": str(checkout / path),
            },
        )

    monkeypatch.setattr(
        "benchflow._utils.benchmark_repos.resolve_source_with_metadata",
        fake_resolve,
    )
    cache = tmp_path / "cache"
    monkeypatch.setattr(benchmark_repos, "_cache_dir", lambda: cache)
    return SimpleNamespace(checkout=checkout, cache=cache, calls=calls)


def _registry(tmp_path: Path, checkout: Path, *, pin: bool = True) -> Path:
    tasks = []
    for name, field in sorted(LAYOUT.items()):
        task = {
            "name": name,
            "git_url": "https://github.com/acme/science.git",
            "git_commit_id": COMMIT,
            "path": f"tasks/{field}/{name}",
        }
        if pin:
            task["digest"] = task_digest(checkout / "tasks" / field / name)
        tasks.append(task)
    path = tmp_path / "registry.json"
    path.write_text(json.dumps([{"name": "science", "version": "0.1", "tasks": tasks}]))
    return path


def test_nested_dataset_resolves_to_a_flat_verified_folder(tmp_path, nested):
    """Guards PR #1274: a nested, fully pinned entry runs from one folder."""
    registry = _registry(tmp_path, nested.checkout)
    resolved = resolve_dataset("science@0.1", registry=str(registry))
    assert nested.calls == [{"repo": "acme/science", "path": "tasks", "ref": COMMIT}]
    assert resolved.tasks_dir.parent == nested.cache / ".flat" / "acme" / "science"
    assert resolved.tasks_dir.name.startswith(COMMIT + "-")
    assert sorted(p.name for p in resolved.tasks_dir.iterdir()) == sorted(LAYOUT)
    assert resolved.task_names == set(LAYOUT)
    for name, field in LAYOUT.items():
        entry = resolved.tasks_dir / name
        assert entry.is_symlink()
        assert not os.path.isabs(os.readlink(entry))
        assert entry.resolve() == (nested.checkout / "tasks" / field / name).resolve()
        # bench run's rule for a tasks root takes each link as its task.
        assert tasks_root_entry_refusal(resolved.tasks_dir, name) is None
        assert task_digest(entry) == resolved.task_digests[name]
    # The checkout itself is left as git wrote it.
    assert not any(p.name.startswith(".") for p in nested.checkout.iterdir())


def test_flat_folder_is_reused_and_still_verified(tmp_path, nested):
    """A second resolve reuses the folder; a changed task is refused, not run."""
    registry = _registry(tmp_path, nested.checkout)
    first = resolve_dataset("science@0.1", registry=str(registry))
    again = resolve_dataset("science@0.1", registry=str(registry))
    assert again.tasks_dir == first.tasks_dir
    (first.tasks_dir / "gene-count" / "instruction.md").write_text("tampered\n")
    with pytest.raises(DatasetDigestMismatchError, match="gene-count"):
        resolve_dataset("science@0.1", registry=str(registry))


def test_nested_dataset_without_every_digest_is_refused(tmp_path, nested):
    """The flat folder is outside git: only a digest vouches for a nested task."""
    registry = _registry(tmp_path, nested.checkout, pin=False)
    with pytest.raises(DatasetResolutionError, match="must pin a digest"):
        resolve_dataset("science@0.1", registry=str(registry))


def test_each_task_records_its_real_path_in_the_repository(tmp_path, nested):
    """Guards PR #1274: a trial of a nested task gets the task's own source.

    The first version copied the tasks out of the checkout, and every trial
    stopped with "Task path ... is outside source local_path ..." (seen on a
    Docker oracle run of terminal-bench-science@0.1)."""
    registry = _registry(tmp_path, nested.checkout)
    resolved = resolve_dataset("science@0.1", registry=str(registry))
    for name, field in LAYOUT.items():
        provenance = benchmark_repos.task_source_provenance(
            resolved.provenance, resolved.tasks_dir / name
        )
        real = (nested.checkout / "tasks" / field / name).resolve()
        assert provenance["path"] == f"tasks/{field}/{name}"
        assert provenance["resolved_sha"] == COMMIT
        assert provenance["local_path"] == str(real)
        assert provenance["file_hashes"] == benchmark_repos.task_file_hashes(real)


def test_a_link_out_of_the_source_is_still_refused(tmp_path, nested):
    """The resolved folder is used only when it is inside the source."""
    outside = _make_task(tmp_path / "elsewhere", "orbit-fit")
    store = tmp_path / "store"
    store.mkdir()
    (store / "orbit-fit").symlink_to(outside, target_is_directory=True)
    provenance = {
        "resolved_sha": COMMIT,
        "path": "tasks",
        "local_path": str(nested.checkout / "tasks"),
    }
    with pytest.raises(ValueError, match="outside source local_path"):
        benchmark_repos.task_source_provenance(provenance, store / "orbit-fit")


def test_nested_task_missing_from_checkout_is_reported(tmp_path, nested):
    registry = _registry(tmp_path, nested.checkout)
    data = json.loads(registry.read_text())
    data[0]["tasks"].append(
        {
            "name": "absent",
            "git_url": "https://github.com/acme/science.git",
            "git_commit_id": COMMIT,
            "path": "tasks/earth-sciences/geosciences/absent",
            "digest": "sha256:" + "0" * 64,
        }
    )
    registry.write_text(json.dumps(data))
    with pytest.raises(DatasetDigestMismatchError, match="absent: missing"):
        resolve_dataset("science@0.1", registry=str(registry))


def test_packaged_terminal_bench_science_entry_is_pinned():
    """Guards PR #1274: terminal-bench-science@0.1 is the v0.1.0 release."""
    registry = Path(benchmark_repos.__file__).with_name("dataset_registry.json")
    entry = next(
        e
        for e in json.loads(registry.read_text())
        if e["name"] == "terminal-bench-science" and e["version"] == "0.1"
    )
    assert entry["git_tag"] == "v0.1.0"
    tasks = entry["tasks"]
    assert len(tasks) == 70
    assert len({t["name"] for t in tasks}) == 70
    for task in tasks:
        assert (
            task["git_url"]
            == "https://github.com/harbor-framework/terminal-bench-science.git"
        )
        assert task["git_commit_id"] == "f81afac4f11048e77a15dfc8fb1dbfb897fea0ce"
        assert task["path"].startswith("tasks/")
        assert task["path"].endswith("/" + task["name"])
        assert task["digest"].startswith("sha256:") and len(task["digest"]) == 71


def _write_entry(path: Path, checkout: Path, names: list[str], **overrides) -> Path:
    tasks = []
    for name in names:
        field = LAYOUT[name]
        tasks.append(
            {
                "name": name,
                "git_url": "https://github.com/acme/science.git",
                "git_commit_id": COMMIT,
                "path": f"tasks/{field}/{name}",
                "digest": task_digest(checkout / "tasks" / field / name),
                **overrides.get(name, {}),
            }
        )
    path.write_text(json.dumps([{"name": "science", "version": "0.1", "tasks": tasks}]))
    return path


def test_a_smaller_task_list_at_the_same_commit_does_not_poison_the_full_one(
    tmp_path, nested
):
    """Review S1 of PR #1274: the flat folder was named by commit only.

    A registry naming 2 of the 3 tasks made ``.flat/<org>/<repo>/<sha>`` with
    two links, and the full entry at the same commit then failed with
    "phase-diagram: missing from snapshot" on every run until the folder was
    deleted by hand."""
    subset = _write_entry(
        tmp_path / "subset.json", nested.checkout, ["gene-count", "orbit-fit"]
    )
    full = _write_entry(tmp_path / "full.json", nested.checkout, sorted(LAYOUT))
    small = resolve_dataset("science@0.1", registry=str(subset))
    assert sorted(p.name for p in small.tasks_dir.iterdir()) == [
        "gene-count",
        "orbit-fit",
    ]
    whole = resolve_dataset("science@0.1", registry=str(full))
    assert whole.tasks_dir != small.tasks_dir
    assert sorted(p.name for p in whole.tasks_dir.iterdir()) == sorted(LAYOUT)
    # And back again: each list keeps its own folder.
    assert resolve_dataset("science@0.1", registry=str(subset)).tasks_dir == (
        small.tasks_dir
    )


def test_flat_folder_survives_moving_the_project_folder(tmp_path, monkeypatch):
    """Review S2 of PR #1274: absolute links broke when the project moved.

    The cache sits in the project (``<git root>/.cache/datasets-v2``) with the
    checkout inside it; after ``mv project project-moved`` every task reported
    "missing from snapshot" because the links still named the old path."""
    state = SimpleNamespace(root=tmp_path / "project")
    cache_rel = Path(".cache") / "datasets-v2"
    checkout_rel = cache_rel / "acme" / "science"
    for name, field in LAYOUT.items():
        _make_task(state.root / checkout_rel / "tasks" / field, name)

    def fake_resolve(repo, path=None, ref=None):
        checkout = state.root / checkout_rel
        return SimpleNamespace(
            path=checkout / path,
            provenance={
                "resolved_sha": COMMIT,
                "path": path,
                "local_path": str(checkout / path),
            },
        )

    monkeypatch.setattr(
        "benchflow._utils.benchmark_repos.resolve_source_with_metadata",
        fake_resolve,
    )
    monkeypatch.setattr(benchmark_repos, "_cache_dir", lambda: state.root / cache_rel)
    registry = _write_entry(
        tmp_path / "registry.json", state.root / checkout_rel, sorted(LAYOUT)
    )
    first = resolve_dataset("science@0.1", registry=str(registry))
    shutil.move(state.root, tmp_path / "project-moved")
    state.root = tmp_path / "project-moved"
    again = resolve_dataset("science@0.1", registry=str(registry))
    assert again.tasks_dir.name == first.tasks_dir.name
    assert again.tasks_dir.is_relative_to(state.root)
    for name, field in LAYOUT.items():
        assert (again.tasks_dir / name).resolve() == (
            state.root / checkout_rel / "tasks" / field / name
        ).resolve()


@pytest.mark.parametrize(
    "bad_path",
    [
        "/abs/physical-sciences/astronomy/orbit-fit",
        "tasks/x/../../../outside/orbit-fit",
        "../orbit-fit",
    ],
)
def test_a_task_path_outside_the_repository_is_refused(tmp_path, nested, bad_path):
    """Review S3 of PR #1274: an absolute path crashed in commonpath with a raw
    ValueError, and a ``..`` path linked outside the checkout."""
    registry = _write_entry(
        tmp_path / "registry.json",
        nested.checkout,
        sorted(LAYOUT),
        **{"orbit-fit": {"path": bad_path}},
    )
    with pytest.raises(DatasetResolutionError, match="not a relative path inside"):
        resolve_dataset("science@0.1", registry=str(registry))
    assert nested.calls == []


def test_a_task_that_resolves_outside_the_checkout_is_refused(tmp_path, nested):
    """A folder on the path that is a link out of the checkout is refused."""
    outside = tmp_path / "outside"
    _make_task(outside, "orbit-fit")
    field = nested.checkout / "tasks" / "physical-sciences" / "astronomy"
    shutil.rmtree(field)
    field.symlink_to(outside, target_is_directory=True)
    registry = _write_entry(
        tmp_path / "registry.json",
        nested.checkout,
        sorted(LAYOUT),
    )
    with pytest.raises(DatasetResolutionError, match="leaves the checkout"):
        resolve_dataset("science@0.1", registry=str(registry))


def test_task_names_that_differ_only_in_case_are_refused(tmp_path, nested):
    """Review S5 of PR #1274: ``Spin-Glass`` and ``spin-glass`` are one folder
    entry on a case-insensitive disk (macOS's default)."""
    checkout = nested.checkout
    _make_task(checkout / "tasks" / "physical-sciences" / "physics", "Spin-Glass")
    _make_task(checkout / "tasks" / "life-sciences" / "ecology", "spin-glass")
    tasks = [
        {
            "name": name,
            "git_url": "https://github.com/acme/science.git",
            "git_commit_id": COMMIT,
            "path": f"tasks/{field}/{name}",
            "digest": task_digest(checkout / "tasks" / field / name),
        }
        for name, field in [
            ("Spin-Glass", "physical-sciences/physics"),
            ("spin-glass", "life-sciences/ecology"),
        ]
    ]
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps([{"name": "science", "version": "0.1", "tasks": tasks}])
    )
    with pytest.raises(
        DatasetResolutionError,
        match="two tasks named 'Spin-Glass' and 'spin-glass'",
    ):
        resolve_dataset("science@0.1", registry=str(registry))


def test_a_link_clash_while_building_the_folder_is_a_clean_error(
    tmp_path, nested, monkeypatch
):
    """The backstop: a FileExistsError from os.symlink (what a case-insensitive
    disk raises for the second of two clashing names) becomes the same "two
    tasks named" error, and leaves no staging folder behind."""
    from benchflow._utils import dataset_registry

    registry = _write_entry(tmp_path / "registry.json", nested.checkout, sorted(LAYOUT))
    real_symlink = os.symlink
    made = []

    def clashing_symlink(src, dst, target_is_directory=False):
        if made:
            raise FileExistsError(17, "File exists", str(dst))
        made.append(dst)
        real_symlink(src, dst, target_is_directory=target_is_directory)

    monkeypatch.setattr(dataset_registry.os, "symlink", clashing_symlink)
    with pytest.raises(DatasetResolutionError, match="two tasks named"):
        resolve_dataset("science@0.1", registry=str(registry))
    flat_parent = nested.cache / ".flat" / "acme" / "science"
    assert list(flat_parent.iterdir()) == []
