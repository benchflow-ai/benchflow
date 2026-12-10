"""Regression coverage for the unit shard worker losses on 0850059bb9."""

import os
import subprocess
import sys
from pathlib import Path


def test_workers_collect_only_their_shard_and_run_every_case_once(tmp_path):
    """Guard 0850059bb9: keep full files compact and split a parametrized file."""
    (tmp_path / "test_first.py").write_text("def test_first(): pass\n")
    (tmp_path / "test_middle.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('n', [1, 2, 3, 4])\n"
        "def test_case(n): pass\n"
    )
    (tmp_path / "test_zlast.py").write_text("def test_last(): pass\n")
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))

    def run(*args):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", *args],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    selected = []
    for group, whole, other in [
        (1, "test_first.py", "test_zlast.py"),
        (2, "test_zlast.py", "test_first.py"),
    ]:
        plan = tmp_path / f"group-{group}.txt"
        run(
            ".",
            "--collect-only",
            "-q",
            "-p",
            "tools.ci.unit_shard",
            "--write-shard-args",
            str(plan),
            "--splits",
            "2",
            "--group",
            str(group),
        )
        args = plan.read_text().splitlines()
        assert whole in args and other not in args
        assert "test_middle.py" not in args
        assert "3 passed" in run("-n", "1", f"@{plan}")
        selected.extend(args)
    assert sorted(selected) == sorted(
        ["test_first.py", "test_zlast.py"]
        + [f"test_middle.py::test_case[{n}]" for n in (1, 2, 3, 4)]
    )
