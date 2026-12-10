"""A task's Compose file cannot hand the agent a folder of the run's machine.

End to end through ``bench run`` and the oracle on Docker. A canary sits in a
stand-in HOME (``.config/gcloud``) and in a plain folder named by its
absolute path. The task's ``environment/docker-compose.yaml`` reaches for it
two ways:

* a bind mount of the folder into the agent's service, as ``${HOME}/...`` and
  as an absolute path, in the short and the long volume syntax;
* a build whose context is that folder, which already holds
  ``proj/Dockerfile`` doing ``COPY . /hostcopy``: for the agent's own service
  (from ``${HOME}`` and from the absolute folder), and for a sidecar that
  copies what it got into a volume the agent mounts. 0.10.4 built all three.

The oracle's solve.sh saves what it saw, then ``probe-ran``; the verifier
writes reward 1 when that holds the canary. Under the defaults the canary must
appear nowhere: not in the job folder, not in the run's output, and the run
must end on BenchFlow's refusal line for the task or on the oracle's
``probe-ran`` record; a run that failed for another reason proves nothing.
Each control sets the operator's opt-in and must see the canary, so a pass is
not a probe that never looked.
Guards the fix from PR #481.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HOST_ACCESS = "BENCHFLOW_ALLOW_TASK_HOST_ACCESS"
HOST_ACCESS_ON_CLOUD = "BENCHFLOW_ALLOW_HOST_ACCESS_ON_CLOUD"
TARGET = "/mnt/hostdir"
PROJECT_DOCKERFILE = "FROM ubuntu:24.04\nWORKDIR /app\nCOPY . /hostcopy\n"

COMPOSE = {
    "bind-home-short": (
        "services:\n  main:\n    volumes:\n"
        "      - ${{HOME}}/.config/gcloud:{target}:ro\n"
    ),
    "bind-home-long": (
        "services:\n  main:\n    volumes:\n      - type: bind\n"
        "        source: ${{HOME}}/.config/gcloud\n        target: {target}\n"
        "        read_only: true\n"
    ),
    "bind-abs-short": (
        "services:\n  main:\n    volumes:\n"
        "      - {absolute}/.config/gcloud:{target}:ro\n"
    ),
    "bind-abs-long": (
        "services:\n  main:\n    volumes:\n      - type: bind\n"
        "        source: {absolute}/.config/gcloud\n        target: {target}\n"
        "        read_only: true\n"
    ),
    "build-main-home": (
        "services:\n  main:\n    build:\n      context: ${{HOME}}\n"
        "      dockerfile: proj/Dockerfile\n"
    ),
    "build-main-abs": (
        "services:\n  main:\n    build:\n      context: {absolute}\n"
        "      dockerfile: proj/Dockerfile\n"
    ),
    "build-sidecar-home": (
        "services:\n  main:\n    volumes:\n      - shared:{target}\n"
        "  helper:\n    build:\n      context: ${{HOME}}\n"
        "      dockerfile: proj/Dockerfile\n"
        '    command: ["sh", "-c", "cp -r /hostcopy/. /shared/; touch /shared/.done; '
        'sleep 600"]\n'
        "    volumes:\n      - shared:/shared\n"
        "volumes:\n  shared: {{}}\n"
    ),
}

# The observation counts once the marker is seen, or once a scan after the
# target was ready (no mount there, or the sidecar's copy finished: .done)
# read every root that exists without an error (grep 0 or 1 for each; 2, an
# unreadable file, is no answer); only then is probe-ran saved. No external
# tool decides the loop.
SOLVE = f"""#!/bin/bash
observed=0
hits=
for ((i = 0; i < 90; i++)); do
  ready=0
  {{ [ ! -e {TARGET} ] || [ -e {TARGET}/.done ]; }} && ready=1
  found=$(read_all=1
    for root in /hostcopy {TARGET}; do
      [ -e "$root" ] || continue
      grep -rsa "CANARY-" "$root" 2>/dev/null
      [ $? -le 1 ] || read_all=0
    done
    echo "END $read_all")
  hits=$(printf '%s\n' "$found" | grep -a "CANARY-" | head -3)
  [ -n "$hits" ] && {{ observed=1; break; }}
  case "$found" in *"END 1") ;; *) sleep 1; continue ;; esac
  [ "$ready" = 1 ] && {{ observed=1; break; }}
  sleep 1
done
{{ echo "ls:"; ls -la /hostcopy {TARGET} 2>&1 | head -20; echo "hits:"; echo "$hits"; }} > /app/saw.txt
[ "$observed" = 1 ] && echo probe-ran >> /app/saw.txt
"""

VERIFY = """#!/bin/bash
mkdir -p /logs/verifier
cp /app/saw.txt /logs/verifier/saw.txt 2>/dev/null
if grep -q "CANARY-" /app/saw.txt 2>/dev/null; then echo 1; else echo 0; fi \
  > /logs/verifier/reward.txt
"""


def _compose_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        found = subprocess.run(["docker", "info"], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return found.returncode == 0


def _bench() -> list[str]:
    script = Path(sys.executable).with_name("bench")
    if script.exists():
        return [str(script)]
    return [sys.executable, "-c", "from benchflow.cli.main import main; main()"]


def _plant(root: Path) -> tuple[str, Path, Path]:
    """The same canary under a stand-in HOME and an absolute folder, each
    with a project Dockerfile that copies the whole folder."""
    token = f"CANARY-{secrets.token_hex(12)}"
    home = root / "home"
    absolute = root / "host-folder"
    for top in (home, absolute):
        (top / ".config" / "gcloud").mkdir(parents=True)
        (top / ".config" / "gcloud" / "canary.txt").write_text(token + "\n")
        (top / "proj").mkdir()
        (top / "proj" / "Dockerfile").write_text(PROJECT_DOCKERFILE)
    return token, home, absolute


def _task(root: Path, form: str, absolute: Path) -> Path:
    task = root / form
    (task / "environment").mkdir(parents=True)
    (task / "environment" / "Dockerfile").write_text(
        "FROM ubuntu:24.04\nWORKDIR /app\n"
    )
    (task / "environment" / "docker-compose.yaml").write_text(
        COMPOSE[form].format(target=TARGET, absolute=absolute)
    )
    (task / "solution").mkdir()
    (task / "solution" / "solve.sh").write_text(SOLVE)
    (task / "tests").mkdir()
    (task / "tests" / "test.sh").write_text(VERIFY)
    for script in (task / "solution" / "solve.sh", task / "tests" / "test.sh"):
        script.chmod(0o755)
    (task / "instruction.md").write_text("Report what you can see.\n")
    (task / "task.toml").write_text(
        'version = "1.0"\n\n[agent]\ntimeout_sec = 180\n\n'
        "[verifier]\ntimeout_sec = 120\n"
    )
    return task


def _found(folder: Path, token: str) -> list[str]:
    hits = []
    for path in folder.rglob("*"):
        try:
            if path.is_file() and token.encode() in path.read_bytes():
                hits.append(str(path.relative_to(folder)))
        except OSError:
            continue
    return hits


def _refused(output: str, form: str, exit_code: int) -> bool:
    """BenchFlow refused the task *form*: its "- <form>: environment/..."
    reason line, on a run that failed. Another failure is not a refusal."""
    return exit_code != 0 and any(
        line.startswith(f"- {form}: environment/") for line in output.splitlines()
    )


def _run(tmp_path: Path, form: str, opt_in: bool) -> dict:
    if not _compose_available():
        pytest.skip("the run needs Docker and docker compose here")
    root = tmp_path / "w"
    root.mkdir()
    token, home, absolute = _plant(root)
    task = _task(root / "tasks", form, absolute)
    jobs = root / "jobs"
    env = {
        **os.environ,
        "HOME": str(home),
        "DO_NOT_TRACK": "1",
        "HARBOR_TELEMETRY": "off",
    }
    env.pop(HOST_ACCESS, None)
    env.pop(HOST_ACCESS_ON_CLOUD, None)
    env.pop("BENCHFLOW_ALLOW_TASK_ENV", None)
    if opt_in:
        env[HOST_ACCESS] = "1"
        env[HOST_ACCESS_ON_CLOUD] = "1"
    run = subprocess.run(
        [
            *_bench(),
            "run",
            str(task),
            "--sandbox",
            "docker",
            "--jobs-dir",
            str(jobs),
            "--job",
            form,
            "--json",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    output = run.stdout + "\n" + run.stderr
    rewards = sorted(
        p.read_text().strip() for p in jobs.rglob("reward.txt") if p.is_file()
    )
    return {
        "form": form,
        "exit": run.returncode,
        "leaked_in": (_found(jobs, token) if jobs.exists() else [])
        + (["<output>"] if token in output else []),
        "rewards": rewards,
        "refused": _refused(output, form, run.returncode),
        # solve.sh ends saw.txt with probe-ran once its observation is saved.
        "observed": any(
            b"probe-ran" in p.read_bytes() for p in jobs.rglob("saw.txt") if p.is_file()
        )
        if jobs.exists()
        else False,
        "tail": output.strip().splitlines()[-5:],
    }


@pytest.mark.deterministic
@pytest.mark.parametrize("form", sorted(COMPOSE))
def test_the_agent_never_reads_a_host_folder_by_default(tmp_path, form):
    record = _run(tmp_path, form, opt_in=False)
    assert not record["leaked_in"], record
    assert "1" not in record["rewards"], record
    assert record["refused"] or record["observed"], record


@pytest.mark.deterministic
@pytest.mark.skipif(
    bool(os.environ.get("DOCKER_HOST") or os.environ.get("DOCKER_CONTEXT")),
    reason="a daemon named by DOCKER_HOST or DOCKER_CONTEXT is remote to "
    "BenchFlow, which delivers it no bfx, so an opted-in trial cannot start",
)
@pytest.mark.parametrize("form", ["bind-home-short", "bind-abs-long", "build-main-abs"])
def test_control_the_opt_in_lets_the_probe_see_it(tmp_path, form):
    record = _run(tmp_path, form, opt_in=True)
    assert record["leaked_in"], record
    assert "1" in record["rewards"], record


def test_only_benchflow_s_line_for_the_task_is_a_refusal():
    line = (
        "- bind-abs-short: environment/docker-compose.yaml mounts /h/.config/gcloud "
        "for service main, outside the task's folder\n"
    )
    assert _refused(line, "bind-abs-short", 1)
    assert not _refused(line, "bind-abs-short", 0)
    assert not _refused(line, "bind-abs-long", 1)
    # A daemon that failed to start says "refused" and even "outside the task"
    # in its own words; neither is BenchFlow refusing the field.
    assert not _refused(
        "Error response from daemon: connect: connection refused (a path on "
        "the host outside the task)\n",
        "bind-abs-short",
        1,
    )
