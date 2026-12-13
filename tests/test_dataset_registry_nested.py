"""Registry datasets whose tasks sit in more than one folder (PR #1274).

Terminal-Bench-Science sorts its tasks by domain and field
(``tasks/<domain>/<field>/<task>``). 0.10.5 refused such an entry with "only a
single tasks directory is supported". A fully pinned nested entry now resolves
to a flat copy of its tasks in the source cache, checked against the pinned
digests like a checkout.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchflow._utils import benchmark_repos
from benchflow._utils.dataset_registry import (
    DatasetDigestMismatchError,
    DatasetResolutionError,
    resolve_dataset,
)
from benchflow._utils.task_authoring import task_digest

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
            provenance={"resolved_sha": COMMIT, "path": path},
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


def test_nested_dataset_resolves_to_a_flat_verified_copy(tmp_path, nested):
    """Guards PR #1274: a nested, fully pinned entry runs from one folder."""
    registry = _registry(tmp_path, nested.checkout)
    resolved = resolve_dataset("science@0.1", registry=str(registry))
    assert nested.calls == [{"repo": "acme/science", "path": "tasks", "ref": COMMIT}]
    assert resolved.tasks_dir == nested.cache / ".flat" / "acme" / "science" / COMMIT
    assert sorted(p.name for p in resolved.tasks_dir.iterdir()) == sorted(LAYOUT)
    assert resolved.task_names == set(LAYOUT)
    for name in LAYOUT:
        assert task_digest(resolved.tasks_dir / name) == resolved.task_digests[name]
    # The checkout itself is left as git wrote it.
    assert not any(p.name.startswith(".") for p in nested.checkout.iterdir())


def test_flat_copy_is_reused_and_still_verified(tmp_path, nested):
    """A second resolve reuses the copy; a changed copy is refused, not run."""
    registry = _registry(tmp_path, nested.checkout)
    first = resolve_dataset("science@0.1", registry=str(registry))
    again = resolve_dataset("science@0.1", registry=str(registry))
    assert again.tasks_dir == first.tasks_dir
    (first.tasks_dir / "gene-count" / "instruction.md").write_text("tampered\n")
    with pytest.raises(DatasetDigestMismatchError, match="gene-count"):
        resolve_dataset("science@0.1", registry=str(registry))


def test_nested_dataset_without_every_digest_is_refused(tmp_path, nested):
    """A copy is outside git: only a digest can vouch for a nested task."""
    registry = _registry(tmp_path, nested.checkout, pin=False)
    with pytest.raises(DatasetResolutionError, match="must pin a digest"):
        resolve_dataset("science@0.1", registry=str(registry))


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
