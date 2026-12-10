"""Scratch retention in the hosted unit and fresh-resolve shards."""

import os
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


@pytest.mark.parametrize("enabled", [False, True])
def test_passed_scratch_keeps_its_number_and_failed_evidence(
    pytester, monkeypatch, enabled
):
    """Guard the directory reuse seen after PR #468."""
    if enabled:
        monkeypatch.setenv("BENCHFLOW_TEST_RELEASE_SCRATCH", "1")
    else:
        monkeypatch.delenv("BENCHFLOW_TEST_RELEASE_SCRATCH", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            [str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")]
        ),
    )
    pytester.makepyfile(
        """
        import pytest
        from pathlib import Path

        @pytest.fixture
        def evidence(request, tmp_path):
            case = request.node.callspec.params["case"]
            Path(case).write_text(f"{tmp_path}\\n{tmp_path.stat().st_ino}")
            (tmp_path / ".result").write_text(case)
            if case == "setup_error":
                pytest.fail("setup")
            yield
            (tmp_path / "teardown").touch()
            if case == "pass":
                tmp_path.chmod(0o555)
            if case == "teardown_error":
                pytest.fail("teardown")

        @pytest.mark.parametrize("case", ["pass", "fail", "setup_error", "teardown_error"])
        def test_with_a_name_longer_than_the_numbered_directory_prefix(case, evidence, tmp_path):
            nested = tmp_path / "nested"
            nested.mkdir()
            (nested / "file").touch()
            nested.chmod(0o555)
            (tmp_path / "link").symlink_to(Path.cwd(), target_is_directory=True)
            if case == "fail":
                pytest.fail("call")
        """
    )
    result = pytester.runpytest_subprocess("-p", "tests.conftest", "-q")
    result.assert_outcomes(passed=2, failed=1, errors=2)
    cases = {}
    for name in ("pass", "fail", "setup_error", "teardown_error"):
        path, inode = (pytester.path / name).read_text().splitlines()
        directory = Path(path)
        assert directory.stat().st_ino == int(inode)
        cases[name] = directory
    assert len(set(cases.values())) == 4
    assert cases["pass"].name.endswith("0") and cases["fail"].name.endswith("1")
    for name, directory in cases.items():
        if enabled and name == "pass":
            assert list(directory.iterdir()) == []
        else:
            assert (directory / ".result").read_text() == name
            if name != "setup_error":
                assert (directory / "teardown").is_file()
                assert (directory / "nested/file").is_file()
