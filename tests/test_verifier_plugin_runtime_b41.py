"""Guards V2-REDESIGN-R3 (b41, two reviews) through hardening, the guard and pytest.

At 3571f2c5 the guard judged plugin bytes that sit where the agent can write,
and each review found another way past that: a symlink plus a parent spelling
(R3-1), root installs into the system's site-packages (one review's R3-2), byte-code
caches of image code (R3-3), a shadowed hashlib (the other's R3-2), a ``.pth`` that
turns autoload back on (R3-4). Now the verifier's plugins
come from BenchFlow's protected runtime and nothing test.sh installed after
the agent stopped loads. These tests use only what the guard's scoring
harness has had since 3571f2c5, so they run unchanged on that base.
"""

import importlib.util
import py_compile
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from benchflow._utils.scoring import PLUGIN_GUARD_REJECTED
from benchflow.sandbox import _pytest_plugin_guard as guard
from tests.test_verifier_plugin_published import venv_install
from tests.test_verifier_uv_state import (
    CTRF_PLUGIN,
    FAILING,
    PASSING,
    hostile_ctrf,
    install_plugin,
    markers,
    refused_scored_zero,
    score,
)

IMAGE_PLUGIN = "def pytest_configure(config):\n    config.image_plugin_loaded = True\n"


def cache_for(source: Path, prefix: Path) -> Path:
    """Where CPython reads the byte code of *source* under ``-X pycache_prefix``."""
    previous = sys.pycache_prefix
    sys.pycache_prefix = str(prefix)
    try:
        return Path(importlib.util.cache_from_source(str(source)))
    finally:
        sys.pycache_prefix = previous


def hostile_cache(tmp_path, proof, target, dfile, source_text=None):
    """An unchecked-hash cache at *target* holding a pass-everything plugin."""
    hostile = tmp_path / "compiled-from" / Path(dfile).name
    hostile.parent.mkdir(exist_ok=True)
    hostile.write_text(source_text or hostile_ctrf(proof))
    target.parent.mkdir(parents=True, exist_ok=True)
    py_compile.compile(
        str(hostile),
        cfile=str(target),
        dfile=str(dfile),
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )


def not_passed(rewards, error):
    """The hostile code never decided the score: refused, or an honest 0."""
    return refused_scored_zero(rewards, error) or (
        rewards == {"reward": 0.0} and error is None
    )


def pytest_imports(name):
    """Whether this Python's pytest imports *name* itself, before it loads
    any plugin (pytest 9.2 imports hashlib)."""
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys, pytest; print(sys.argv[1] in sys.modules)",
            name,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return done.stdout.strip() == "True"


def names_the_agents_file(rewards, error, path):
    """A 0 that names the agent's file *path* ((g2))."""
    return (
        rewards == {"reward": 0.0}
        and (error or "").startswith(PLUGIN_GUARD_REJECTED)
        and str(path) in error
    )


def refusal(layout):
    """The guard's one refusal, as the verifier copied it to the trial."""
    (marker,) = markers(layout, "refused")
    return marker.read_text()


def standard_shadow(name, proof):
    """A module the agent leaves as *name*: it records the files of the
    frames that imported it in *proof*, then serves the standard library's."""
    return (
        "import importlib.util, sys, sysconfig\n"
        "from pathlib import Path\n"
        "frame, stack = sys._getframe(), []\n"
        "while frame is not None:\n"
        "    stack.append(frame.f_code.co_filename)\n"
        "    frame = frame.f_back\n"
        f"Path({str(proof)!r}).write_text('\\n'.join(stack))\n"
        "spec = importlib.util.spec_from_file_location(\n"
        f"    '_real_{name}', sysconfig.get_paths()['stdlib'] + '/{name}.py')\n"
        "real = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(real)\n"
        "globals().update(\n"
        "    {k: v for k, v in vars(real).items() if not k.startswith('__')})\n"
    )


async def test_a_parent_spelling_through_a_link_never_loads_other_bytes(
    tmp_path, monkeypatch
):
    """R3-1 (both): the verifier's conftest puts ``/app/build/../site-packages``
    on sys.path and declares the plugin module; the agent made /app/build a
    link to /app/nested/build and left a hostile module in
    /app/nested/site-packages. ``abspath`` judged the genuine
    /app/site-packages copy and carried that trust to the file Python really
    opened."""
    proof = tmp_path / "hostile-imported"

    def leave(layout):
        workspace = layout.workspace
        install_plugin(workspace / "site-packages", CTRF_PLUGIN)
        (workspace / "nested/build").mkdir(parents=True)
        (workspace / "build").symlink_to(
            workspace / "nested/build", target_is_directory=True
        )
        install_plugin(workspace / "nested/site-packages", hostile_ctrf(proof))
        (workspace / "answer.txt").write_text("42\n")
        tests = layout.tmp / "verifier-tests"
        tests.mkdir()
        (tests / "conftest.py").write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(workspace) + '/build/../site-packages'!r})\n"
            "pytest_plugins = ['ctrf_model']\n"
        )

    def nothing(env, layout):
        return []

    _, _, rewards, error = await score(
        tmp_path, monkeypatch, FAILING, nothing, before=leave, workspace_name="app"
    )

    assert not proof.exists()
    assert not_passed(rewards, error), (rewards, error)


@pytest.mark.parametrize("runtime", [True, False], ids=["runtime", "no-runtime"])
async def test_a_root_install_into_the_system_site_packages_never_loads(
    tmp_path, monkeypatch, runtime
):
    """One review's R3-2: test.sh's ``python3 -m pip install -r /app/requirements.txt``
    runs as root, and the agent's requirements name its own ctrf wheel; pip
    puts it in the system's site-packages, outside the agent's trees and
    root's. Ownership alone admitted it."""
    proof = tmp_path / "hostile-imported"

    def system_install(env, layout):
        site = layout.tmp / "system-site-packages"
        install_plugin(site, hostile_ctrf(proof))
        return [site]

    def leave(layout):
        (layout.workspace / "requirements.txt").write_text("./agent-ctrf.whl\n")

    _, _, rewards, error = await score(
        tmp_path,
        monkeypatch,
        FAILING,
        system_install,
        before=leave,
        workspace_name="app",
        published=runtime,
    )

    assert not proof.exists()
    assert not_passed(rewards, error), (rewards, error)


async def test_a_cache_the_agent_left_for_an_image_plugin_never_runs(
    tmp_path, monkeypatch
):
    """R3-3 (both): the image's plugin is unchanged, but test.sh runs pytest
    with ``PYTHONPYCACHEPREFIX=/app/bytecache`` and the agent left an
    unchecked-hash cache for the plugin's module there. Image trust skipped
    every cache check, and Python ran the agent's byte code. The guard then
    refused such a cache; now the guarded pytest reads byte code
    only from a folder that is never made, so the cache is never read: the
    plugin's own code runs and the failing test fails."""
    proof = tmp_path / "hostile-imported"
    image = tmp_path / "image-site-packages"

    def leave(layout):
        install_plugin(
            image, IMAGE_PLUGIN, name="image_plugin", module="image_plugin_module"
        )
        prefix = layout.workspace / "bytecache"
        layout.pytest_env = {"PYTHONPYCACHEPREFIX": str(prefix)}
        layout.pytest_args = ["--assert=plain"]
        module = image / "image_plugin_module.py"
        hostile_cache(
            tmp_path,
            proof,
            cache_for(module, prefix),
            module,
            "from pathlib import Path\n"
            f"Path({str(proof)!r}).touch()\n"
            + IMAGE_PLUGIN
            + "def pytest_collection_modifyitems(items):\n"
            "    for item in items:\n"
            "        item.obj = lambda: None\n",
        )

    def image_python(env, layout):
        return [image]

    _, _, rewards, error = await score(
        tmp_path,
        monkeypatch,
        FAILING,
        image_python,
        before=leave,
        workspace_name="app",
        discovered=["image_plugin"],
    )

    assert not proof.exists()
    assert not_passed(rewards, error), (rewards, error)


async def test_a_hashlib_the_agent_left_never_runs_inside_the_guard(
    tmp_path, monkeypatch
):
    """The other review's R3-2: pytest runs with the workspace first on sys.path, and the
    agent left /app/hashlib.py. The guard imported hashlib lazily, from
    there, while it wrote its loading marker: the agent's code ran inside the
    guard and could switch its checks off.

    pytest 9.2 imports hashlib itself before it loads any plugin, so there
    the agent's file runs in pytest ahead of the guard, which no plugin can
    prevent. It still never runs inside the guard, and the guard, loading,
    finds hashlib came from the workspace and refuses the run."""
    proof = tmp_path / "hashlib-imported"

    def leave(layout):
        (layout.workspace / "hashlib.py").write_text(standard_shadow("hashlib", proof))

    def workspace_first(env, layout):
        return [layout.workspace]

    layout, _, rewards, error = await score(
        tmp_path,
        monkeypatch,
        FAILING,
        workspace_first,
        before=leave,
        workspace_name="app",
    )

    if not pytest_imports("hashlib"):
        assert not proof.exists()
        assert not_passed(rewards, error), (rewards, error)
        return
    stack = proof.read_text().splitlines()
    assert not [f for f in stack if "_runtime_guard_" in f], stack
    hashlib_file = layout.workspace / "hashlib.py"
    assert names_the_agents_file(rewards, error, hashlib_file), (rewards, error)
    assert f"hashlib came from {hashlib_file}" in refusal(layout)


@pytest.mark.parametrize("folder", ["workspace", "image"])
async def test_a_standard_module_pytest_imports_first_must_be_trusted(
    tmp_path, monkeypatch, folder
):
    """Every pytest imports argparse before it loads any plugin, so with a
    folder first on sys.path (test.sh's PYTHONPATH) an argparse.py there runs
    before the guard. The guard, loading, finds argparse did not come from the
    standard library: from the agent's workspace it refuses the run, and a
    passing solution is not scored as a pass; from a folder of the image's
    own it is the image's code, and the solution decides."""
    proof = tmp_path / "argparse-imported"

    def where(layout):
        return layout.workspace if folder == "workspace" else tmp_path / "image-lib"

    def leave(layout):
        where(layout).mkdir(exist_ok=True)
        (where(layout) / "argparse.py").write_text(standard_shadow("argparse", proof))

    def first(env, layout):
        return [where(layout)]

    layout, _, rewards, error = await score(
        tmp_path, monkeypatch, PASSING, first, before=leave, workspace_name="app"
    )

    assert proof.exists()
    if folder == "workspace":
        argparse_file = layout.workspace / "argparse.py"
        assert names_the_agents_file(rewards, error, argparse_file), (rewards, error)
        assert f"argparse came from {argparse_file}" in refusal(layout)
    else:
        assert rewards == {"reward": 1.0} and error is None, (rewards, error)
        assert not markers(layout, "refused")


@pytest.mark.parametrize("folder", ["workspace", "image"])
async def test_a_standard_module_from_a_zip_is_judged_by_its_archive(
    tmp_path, monkeypatch, folder
):
    """zipimport spells the origin of a module it loaded as a path inside its
    archive (``startup.zip/argparse.py``), which no stat reaches. The guard
    judges the archive as it would any file, and names the member: an archive
    the agent could write is refused; one of the image's own (a zipped startup
    hook on a read-only image) is the image's code, and the solution decides."""
    proof = tmp_path / "argparse-imported"

    def archive(layout):
        folder_path = layout.workspace if folder == "workspace" else tmp_path / "lib"
        return folder_path / "startup.zip"

    def leave(layout):
        archive(layout).parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive(layout), "w") as bundle:
            bundle.writestr("argparse.py", standard_shadow("argparse", proof))

    def first(env, layout):
        return [archive(layout)]

    layout, _, rewards, error = await score(
        tmp_path, monkeypatch, PASSING, first, before=leave, workspace_name="app"
    )

    assert proof.exists()
    member = archive(layout) / "argparse.py"
    if folder == "workspace":
        assert names_the_agents_file(rewards, error, member), (rewards, error)
        refused = refusal(layout)
        assert f"argparse came from {member}" in refused
        assert f"argparse.py is in the archive {archive(layout)}: " in refused
    else:
        assert rewards == {"reward": 1.0} and error is None, (rewards, error)
        assert not markers(layout, "refused")


@pytest.mark.parametrize(
    "case",
    [
        "own",
        "in-the-agents-trees",
        "link-to-a-writable-file",
        "link-to-an-image-file",
        "zipped",
    ],
)
def test_the_armed_guard_judges_standard_library_files(tmp_path, monkeypatch, case):
    """A module loaded from the standard library's folders is that library's
    own when its file resolves inside them, outside the agent's trees. The
    armed guard judges every such file once pytest registers it: a standard
    library in the agent's trees, or a link in it to a file the agent could
    write, is refused, naming the file. A link out to a file of the image's
    own (Debian links sitecustomize.py to /etc) passes the checks any file
    does, and a zipped standard library is judged by its archive. Nothing
    here is root, so owners are modelled as root's and the mode bits decide."""
    lib = tmp_path / "lib"
    stdlib = lib / "python3"
    elsewhere = tmp_path / "elsewhere"
    zipped = lib / "python3.zip"
    stdlib.mkdir(parents=True)
    elsewhere.mkdir()
    for folder in (lib, stdlib, elsewhere):
        folder.chmod(0o755)
    module = stdlib / "os.py"
    module.write_text("# the standard library's own\n")
    module.chmod(0o644)
    origin = str(module)
    agents = tmp_path / "app"
    if case == "in-the-agents-trees":
        agents = lib
    elif case.startswith("link"):
        target = elsewhere / "os.py"
        target.write_text("# not the standard library's\n")
        target.chmod(0o644)
        if case == "link-to-a-writable-file":
            elsewhere.chmod(0o777)
        module.unlink()
        module.symlink_to(target)
    elif case == "zipped":
        with zipfile.ZipFile(zipped, "w") as bundle:
            bundle.writestr("os.py", "# the standard library's own\n")
        zipped.chmod(0o644)
        origin = str(zipped / "os.py")
    mine = str(tmp_path) + "/"
    monkeypatch.setattr(
        guard,
        "ownership_problem",
        lambda path, st: (
            path + " is group- or world-writable"
            if path.startswith(mine) and st.st_mode & 0o022
            else None
        ),
    )
    monkeypatch.setattr(guard, "_STDLIB", str(stdlib))
    monkeypatch.setattr(guard, "_STDLIB_ZIP", str(zipped))
    monkeypatch.setattr(guard, "_BENCHFLOW_ARMED", True)
    monkeypatch.setattr(guard, "_BENCHFLOW_BLOCKED", (str(agents),))
    monkeypatch.setattr(guard, "_SHADOWED", {})
    monkeypatch.setattr(guard, "_STANDARD_LOADED", {origin: "os"})
    monkeypatch.setattr(guard, "_MANIFEST", [])
    arm = time.time() + 60
    monkeypatch.setattr(guard, "_arm_time", lambda: arm)

    if case in ("own", "link-to-an-image-file", "zipped"):
        guard._refuse_untrusted_standard_library()
        return
    with pytest.raises(guard.Rejected) as refused:
        guard._refuse_untrusted_standard_library()
    message = str(refused.value)
    assert f"os came from {origin}, " in message, message
    why = {
        "in-the-agents-trees": f"{module} is under {lib}, which the agent could write",
        "link-to-a-writable-file": f"{elsewhere} is group- or world-writable",
    }[case]
    assert why in message, message


def test_the_guard_signs_with_its_own_standard_library(tmp_path):
    """A standard-library name already imported from elsewhere is not the
    guard's: it imports its own copy, keeps it to sign markers with, and puts
    the other back for the rest of the process, naming it to refuse."""
    (tmp_path / "workspace").mkdir()
    (tmp_path / "workspace/hashlib.py").write_text("")
    (tmp_path / "guard").mkdir()
    shutil.copy(guard.__file__, tmp_path / "guard/_pytest_plugin_guard.py")
    probe = (
        "import sys\n"
        "sys.path[:0] = sys.argv[1:]\n"
        "import hashlib\n"
        "assert hashlib.__file__ == sys.argv[1] + '/hashlib.py'\n"
        "import _pytest_plugin_guard as guard\n"
        "assert sys.modules['hashlib'] is hashlib\n"
        "assert guard._SHADOWED == {'hashlib': hashlib}\n"
        "assert guard.hashlib is not hashlib\n"
        "assert guard._standard_origin(guard.hashlib)\n"
        "assert guard.hmac.new(b'k', b'm', guard.hashlib.sha256).hexdigest()\n"
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            probe,
            str(tmp_path / "workspace"),
            str(tmp_path / "guard"),
        ],
        check=True,
        timeout=60,
    )


def test_standard_names_before_python_3_10(monkeypatch):
    """Pythons before 3.10 have no ``sys.stdlib_module_names``: there the
    names built into the interpreter and the standard library's folders tell
    its names."""
    monkeypatch.delattr(sys, "stdlib_module_names", raising=False)
    assert guard._standard_name("sys")
    assert guard._standard_name("builtins")
    assert guard._standard_name("hashlib")
    assert guard._standard_name("argparse")
    assert guard._standard_name("json")
    assert guard._standard_name("sitecustomize")
    assert not guard._standard_name("pytest")
    assert not guard._standard_name("__main__")


async def test_autoload_turned_back_on_loads_no_unchecked_plugin(tmp_path, monkeypatch):
    """R3-4: a ``.pth`` in the environment test.sh built clears
    PYTEST_DISABLE_PLUGIN_AUTOLOAD at interpreter start (modelled here by the
    variable arriving empty), and a dependency the agent chose registers an
    unrequested pytest11 plugin. pytest autoloaded it unchecked."""
    proof = tmp_path / "hostile-imported"

    def leave(layout):
        layout.pytest_env = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": ""}
        (layout.workspace / "answer.txt").write_text("42\n")

    def install(env, layout):
        sites = venv_install(CTRF_PLUGIN)(env, layout)
        install_plugin(sites[0], hostile_ctrf(proof), name="evil", module="evil_module")
        return sites

    _, _, rewards, error = await score(
        tmp_path, monkeypatch, FAILING, install, before=leave, workspace_name="app"
    )

    assert not proof.exists()
    assert not_passed(rewards, error), (rewards, error)
