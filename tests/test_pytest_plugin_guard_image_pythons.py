"""The armed plugin guard on task images whose Python another user owns.

Some images install Python as a user other than root: Miniconda copied in
with a build user's uid, a CPython a build user downloaded with uv, a
standard-library file test.sh's own user owns. The agent's user could change
none of it, and the guard loads it: an earlier armed guard refused the run
before collection because the owner was not root.

Each case runs real pytest with the guard as hardening arms it, as test.sh's
user, in a container where the user that built the Python, the agent's user
and test.sh's user are three users. The kernel's own access check, run as
the agent's user, says what that user could write.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from benchflow.sandbox import lockdown
from tests.exec_diet_fakes import docker_available

BUILD, AGENT, VERIFIER = 12001, 12002, 12003
GUARD = lockdown.PYTEST_PLUGIN_GUARD_PREFIX + "imagepython"
WORKSPACE = "/work/agent"

# Runs as root in the container, the case's steps in place of {steps}.
# judge: test.sh's pytest with the armed guard, one line per case. writable:
# what the agent's user may write among the standard library's files,
# folders and byte-code caches and every folder above them.
SCRIPT = r"""
set -eu
export DO_NOT_TRACK=1 HARBOR_TELEMETRY=off PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
as() { who=$1; shift; setpriv --reuid "$who" --regid "$who" --clear-groups "$@"; }
stdlib() { python3 -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])'; }
judge() {
  rc=0
  out=$(cd /opt/tests && as {verifier} env PYTHONPATH=/opt/guard:/opt/deps \
    python3 -m pytest -p {guard} -p no:cacheprovider -q test_clean.py 2>&1) || rc=$?
  why=$(printf '%s\n' "$out" | grep -o 'Verifier plugin trust rejected: .*' | head -n 1)
  printf '%s rc=%s %s\n' "$1" "$rc" "${why:-$(printf '%s\n' "$out" | tail -n 1)}"
}
writable() {
  as {agent} python3 - "$1" "$(stdlib)" <<'PY'
import importlib.util, os, sys
from pathlib import Path
seen = set()
def add(path):
    for each in (Path(path), Path(path).resolve()):
        seen.update([each, *each.parents])
add(sys.argv[2])
for folder, names, files in os.walk(sys.argv[2]):
    names[:] = [n for n in names if n not in ("site-packages", "dist-packages")]
    for name in names + files:
        path = os.path.join(folder, name)
        add(path)
        for level in ("", 1, 2):
            if name.endswith(".py"):
                cache = importlib.util.cache_from_source(path, optimization=level)
                if os.path.lexists(cache):
                    add(cache)
hits = sorted(str(p) for p in seen if os.access(p, os.W_OK))
print(sys.argv[1] + "-writable", len(hits), " ".join(hits[:3]))
PY
}
{steps}
"""

# pytest for test.sh, the guard, test.sh's folder and the marker key, whose
# change time is when hardening armed the guard.
PREPARE = r"""
python3 -m pip install -q --disable-pip-version-check --no-cache-dir \
  --target /opt/deps pytest==8.4.2 >/dev/null 2>&1 || { echo "pip unavailable"; exit 0; }
mkdir -p /opt/guard /opt/tests /opt/markers {workspace}
cp /guard/{guard}.py /opt/guard/
chmod 0644 /opt/guard/{guard}.py
chown {agent}:{agent} {workspace}
chown {verifier}:{verifier} /opt/markers
echo 'def test_clean(): assert True' >/opt/tests/test_clean.py
head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' >/opt/key
chmod 0444 /opt/key
echo "stdlib $(stdlib)"
"""

# Each image as the review found it: the image and what sets it up.
IMAGES = {
    "miniconda": (
        "continuumio/miniconda3:24.7.1-0",
        "chown -R {build}:{build} /opt/conda",
    ),
    "uv-managed": (
        "ghcr.io/astral-sh/uv:python3.11-bookworm-slim",
        "mkdir -p /opt/managed /home/builduser\n"
        "chown {build}:{build} /opt/managed /home/builduser\n"
        "as {build} env HOME=/home/builduser UV_PYTHON_INSTALL_DIR=/opt/managed"
        " UV_NO_PROGRESS=1 sh -ec 'uv -q python install 3.12 &&"
        ' ln -s "$(dirname "$(uv python find --managed-python 3.12)")"'
        " /opt/managed/bin' || { echo 'uv unavailable'; exit 0; }\n"
        "export PATH=/opt/managed/bin:$PATH",
    ),
    "verifier-owned": (
        "python:3.12-slim",
        'chown {verifier}:{verifier} "$(stdlib)/shlex.py"',
    ),
}


def _armed_guard(tmp_path: Path) -> Path:
    """The guard as hardening arms it for a run whose sandbox user is
    ``agent`` (uid and group AGENT), test.sh running as VERIFIER."""
    folder = tmp_path / "guard"
    folder.mkdir()
    (folder / f"{GUARD}.py").write_text(
        lockdown._pytest_plugin_guard_source(
            GUARD,
            lockdown._blocked_verifier_path_prefixes("agent", WORKSPACE),
            [],
            "/opt/markers",
            tests_dir="/opt/tests",
            key_file="/opt/key",
            agent_gids=(AGENT,),
            workspace=WORKSPACE,
        )
    )
    return folder


def _filled(text: str) -> str:
    ids = {"build": BUILD, "agent": AGENT, "verifier": VERIFIER, "guard": GUARD}
    ids["workspace"] = WORKSPACE
    for key, value in ids.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def _run(tmp_path: Path, image: str, steps: str) -> dict[str, str]:
    """Run *steps* as root in a fresh container of *image*, after
    ``{prepare}`` where they say; each line printed, by its first word."""
    if not docker_available():
        pytest.skip("needs a Docker daemon")
    if subprocess.run(["docker", "pull", "-q", image], capture_output=True).returncode:
        pytest.skip(f"cannot pull {image}")
    script = _filled(SCRIPT).replace(
        "{steps}", _filled(steps).replace("{prepare}", _filled(PREPARE))
    )
    done = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{_armed_guard(tmp_path)}:/guard:ro",
            "--entrypoint",
            "sh",
            image,
            "-ec",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    for missing in ("pip unavailable", "uv unavailable"):
        if missing in done.stdout:
            pytest.skip(f"{missing} in {image}: no network?")
    return dict(line.split(" ", 1) for line in done.stdout.splitlines() if " " in line)


def _accepted(seen: dict[str, str], case: str) -> None:
    assert seen[case].startswith("rc=0 ") and "1 passed" in seen[case], seen


@pytest.mark.parametrize("kind", sorted(IMAGES))
def test_a_python_the_agent_cannot_write_loads_whoever_owns_it(tmp_path, kind):
    """The image as it is: the agent's user could write nothing in its
    standard library, and pytest runs under the armed guard."""
    image, setup = IMAGES[kind]
    seen = _run(tmp_path, image, f"{setup}\n{{prepare}}\nwritable image\njudge image\n")
    assert seen["image-writable"].split()[0] == "0", seen
    _accepted(seen, "image")
