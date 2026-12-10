"""A task's Compose build reads no folder of the run's machine outside the task.

Compose sends the whole build context to the daemon, so a context outside the
task's folder puts that folder in the image whatever Dockerfile builds from
it: one the folder already holds, the task's, an inline one. 0.10.4 let the
first through. Now any local context outside the task is refused, unless it
is at or below a folder the operator named (``--allow-task-env NAME`` with
an absolute path) or the operator allowed host access; remote contexts are
not folders and are left alone. The same holds in Daytona's VM for a context
outside the uploaded task.

A task's files also see stand-ins for HOME and PATH while Compose resolves
them, so ``${HOME}``, ``${PATH}`` or a bare ``environment: [HOME]`` hands a
container BenchFlow's private folders, never this machine's values.

Every gate test runs the real gate (``docker compose config``). Guards the
fix from PR #481 against the acceptance 0.10.4 shipped.
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchflow.task.compose_env import check_compose, check_compose_in_vm
from tests.test_compose_oracle import (
    _compose_available,
    _compose_task,
    _gate,
    _refused,
)

pytestmark = pytest.mark.skipif(
    not _compose_available(),
    reason="the gate runs `docker compose config`, which needs docker compose",
)

HOST_ACCESS = "BENCHFLOW_ALLOW_TASK_HOST_ACCESS"
HOST_ACCESS_ON_CLOUD = "BENCHFLOW_ALLOW_HOST_ACCESS_ON_CLOUD"
OUTSIDE = "a folder of this machine outside the task's folder"


def _realpath_answer(paths, resolve=lambda path: path):
    """The VM's realpath answer: one line per path, then its completion record."""
    return "".join(f"{resolve(p)}\n" for p in paths) + f"complete {len(paths)}\n"


@pytest.fixture(autouse=True)
def _operator(monkeypatch, tmp_path):
    monkeypatch.setenv("BENCHFLOW_ALLOW_TASK_ENV", "")
    monkeypatch.setenv("BENCHFLOW_DOTENV_PATH", str(tmp_path / "absent.env"))
    monkeypatch.delenv(HOST_ACCESS, raising=False)
    monkeypatch.delenv(HOST_ACCESS_ON_CLOUD, raising=False)


def _host_folder(root: Path) -> Path:
    """A folder of the machine with a canary and a Dockerfile that copies
    everything, as an operator's project folder could have."""
    (root / "proj").mkdir(parents=True)
    (root / "canary.txt").write_text("s1-dummy-host-file\n")
    (root / "proj" / "Dockerfile").write_text("FROM alpine\nCOPY . /hostcopy\n")
    return root


def _build(context: str, extra: str = "") -> str:
    return f"services:\n  main:\n    build:\n      context: {context}\n{extra}"


@pytest.mark.parametrize(
    ("form", "seen"),
    [
        ("absolute", "with the Dockerfile {host}/proj/Dockerfile"),
        ("home", "with the Dockerfile ${{HOME}}/proj/Dockerfile"),
        ("inline", "with an inline Dockerfile"),
        ("tasks-dockerfile", "/environment/Dockerfile"),
        ("elsewhere", "with the Dockerfile {other}/Dockerfile"),
    ],
)
def test_a_context_outside_the_task_is_refused_whatever_its_dockerfile(
    monkeypatch, tmp_path, form, seen
):
    """Each Dockerfile a context outside the task can build with, including
    the one the folder already holds (what 0.10.4 let through)."""
    host = _host_folder(tmp_path / "host")
    other = tmp_path / "other"
    other.mkdir()
    (other / "Dockerfile").write_text("FROM alpine\nCOPY . /hostcopy\n")
    monkeypatch.setenv("HOME", str(host))
    compose = {
        "absolute": _build(str(host), "      dockerfile: proj/Dockerfile\n"),
        "home": _build("${HOME}", "      dockerfile: proj/Dockerfile\n"),
        "inline": _build(
            str(host), "      dockerfile_inline: |\n        FROM alpine\n"
        ),
        "tasks-dockerfile": _build(
            str(host), "      dockerfile: {task}/environment/Dockerfile\n"
        ),
        "elsewhere": _build(str(host), f"      dockerfile: {other}/Dockerfile\n"),
    }[form]
    task_dir = tmp_path / "task"
    task = _compose_task(task_dir, compose.replace("{task}", str(task_dir)))
    message = _refused(task)
    assert OUTSIDE in message
    assert seen.format(host=host, other=other) in message
    assert "--allow-task-env NAME" in message
    assert "s1-dummy-host-file" not in message
    if form == "home":
        # The task saw BenchFlow's stand-in, never this machine's HOME.
        assert "builds service main from ${HOME}," in message
        assert str(host) not in message


def test_a_link_in_the_task_to_an_outside_context_is_refused(tmp_path):
    """The context is the task's own folder name, a link that lands outside:
    the copy of the task refuses it before Compose reads anything."""
    host = _host_folder(tmp_path / "host")
    task = _compose_task(
        tmp_path / "task", _build("hostlink", "      dockerfile: proj/Dockerfile\n")
    )
    (task / "environment" / "hostlink").symlink_to(host)
    message = _refused(task)
    assert "environment/hostlink is a link to" in message
    assert "outside the task's folder" in message


def test_a_context_outside_the_task_through_a_sidecar_is_refused(tmp_path):
    """A sidecar built from the folder could copy it into a volume the agent
    mounts: every service's build is held to the same rule."""
    host = _host_folder(tmp_path / "host")
    task = _compose_task(
        tmp_path / "task",
        "services:\n  main:\n    volumes: [shared:/mnt/hostdir]\n"
        f"  helper:\n    build: {{context: {host}, dockerfile: proj/Dockerfile}}\n"
        "    volumes: [shared:/shared]\nvolumes:\n  shared: {}\n",
    )
    message = _refused(task)
    assert f"builds service helper from {host}, {OUTSIDE}" in message


def test_a_context_inside_the_task_still_builds(tmp_path):
    task = _compose_task(
        tmp_path / "task",
        _build("..", "      dockerfile: environment/Dockerfile\n"),
    )
    _gate(task)


def test_a_dockerfile_outside_the_task_is_still_refused(tmp_path):
    host = _host_folder(tmp_path / "host")
    task = _compose_task(
        tmp_path / "task", _build(".", f"      dockerfile: {host}/proj/Dockerfile\n")
    )
    message = _refused(task)
    assert f"with the Dockerfile {host}/proj/Dockerfile, outside the task's" in message


@pytest.mark.parametrize("spelling", ["literal", "variable"])
def test_a_folder_the_operator_named_may_be_a_context(monkeypatch, tmp_path, spelling):
    """The operator's choice by name: a variable holding the folder's path,
    named with --allow-task-env."""
    host = _host_folder(tmp_path / "host")
    monkeypatch.setenv("S1_HOST_PROJECT", str(host))
    context = str(host) if spelling == "literal" else "${S1_HOST_PROJECT}"
    task = _compose_task(
        tmp_path / "task", _build(context, "      dockerfile: proj/Dockerfile\n")
    )
    if spelling == "literal":
        assert OUTSIDE in _refused(task)
    # Unnamed, the variable is not in Compose's environment at all.
    monkeypatch.setenv("BENCHFLOW_ALLOW_TASK_ENV", "S1_HOST_PROJECT")
    _gate(task)


def test_the_host_access_opt_in_allows_it(monkeypatch, tmp_path):
    host = _host_folder(tmp_path / "host")
    task = _compose_task(
        tmp_path / "task", _build(str(host), "      dockerfile: proj/Dockerfile\n")
    )
    monkeypatch.setenv(HOST_ACCESS, "1")
    monkeypatch.setenv(HOST_ACCESS_ON_CLOUD, "1")
    _gate(task)


def test_a_remote_context_is_not_a_folder(tmp_path):
    task = _compose_task(
        tmp_path / "task",
        _build("https://github.com/docker-library/hello-world.git"),
    )
    _gate(task)


def test_daytona_refuses_a_context_outside_the_uploaded_task(tmp_path):
    """Daytona's check before the sandbox: the context lands in the VM
    outside the uploaded task."""
    task = _compose_task(
        tmp_path / "task", _build("/root", "      dockerfile: proj/Dockerfile\n")
    )
    message = _refused(task, "daytona")
    assert "builds service main from /root, a folder of the sandbox's VM" in message
    assert "uploaded task folder" in message


@pytest.mark.parametrize(
    "setting",
    [
        "    gpus: all\n",
        "    deploy:\n      resources:\n        reservations:\n          devices:\n"
        "            - {driver: nvidia, count: all, capabilities: [gpu]}\n",
    ],
    ids=["gpus", "deploy-devices"],
)
def test_a_gpu_request_is_refused(monkeypatch, tmp_path, setting):
    """Docker runs no GPU task, so a Compose file cannot hand the agent the
    machine's GPUs either."""
    task = _compose_task(tmp_path / "task", "services:\n  main:\n" + setting)
    assert "gives service main the machine's" in _refused(task)
    monkeypatch.setenv(HOST_ACCESS, "1")
    monkeypatch.setenv(HOST_ACCESS_ON_CLOUD, "1")
    _gate(task)


def _vm_run(project: dict):
    async def run(command):
        argv = shlex.split(command)
        if "config" in argv:
            return SimpleNamespace(return_code=0, stdout=json.dumps(project))
        if argv[:2] == ["sh", "-c"] and "stat" in argv[2]:
            return SimpleNamespace(
                return_code=0, stdout="\n".join("1:1" for _ in argv[4:])
            )
        if argv[:2] == ["sh", "-c"] and argv[3] == "realpath":
            return SimpleNamespace(return_code=0, stdout=_realpath_answer(argv[4:]))
        if argv[:2] == ["sh", "-c"]:
            return SimpleNamespace(return_code=0, stdout="\n".join(argv[4:]))
        return SimpleNamespace(return_code=0, stdout="x$$y")

    return run


@pytest.mark.asyncio
@pytest.mark.parametrize("dockerfile", ["/root/proj/Dockerfile", None])
async def test_the_vm_check_refuses_a_context_outside_the_task(dockerfile):
    """In the VM, after Compose resolved the project: a VM folder holding its
    own Dockerfile (or an inline one) is refused like any other."""
    build: dict = {"context": "/root"}
    if dockerfile is None:
        build["dockerfile_inline"] = "FROM alpine\nCOPY . /x\n"
    else:
        build["dockerfile"] = dockerfile
    project = {"services": {"main": {"build": build}}}
    refused = await check_compose_in_vm(
        _vm_run(project), ["docker", "compose"], "/tmp/task", ["/tmp/task"]
    )
    lines = [r.describe() for r in refused]
    assert any(
        "builds service main from /root, a folder of the sandbox's VM outside "
        "the task's folder" in line
        for line in lines
    ), lines
    assert any("uploaded task folder" in (r.remedy or "") for r in refused)


@pytest.mark.asyncio
async def test_the_vm_check_keeps_a_context_inside_the_task():
    project = {
        "services": {
            "main": {
                "build": {"context": "/tmp/task", "dockerfile": "/tmp/task/Dockerfile"}
            }
        }
    }
    assert not await check_compose_in_vm(
        _vm_run(project), ["docker", "compose"], "/tmp/task", ["/tmp/task"]
    )


def _resolved_text(task: Path) -> str:
    checked = check_compose(task / "environment")
    assert not checked.refused, [r.describe() for r in checked.refused]
    return json.dumps(checked.project)


def test_home_and_path_never_reach_a_service(monkeypatch, tmp_path):
    """Interpolation, a bare environment entry, a build argument, a label and
    an env file's value: each gets BenchFlow's stand-in."""
    home = tmp_path / "s1-operator-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = f"{tmp_path}/s1-operator-bin:{os.environ['PATH']}"
    monkeypatch.setenv("PATH", path)
    task = _compose_task(
        tmp_path / "task",
        "services:\n  main:\n"
        "    environment: [HOME, PATH, 'A=${HOME}', 'B=${PATH}']\n"
        "    labels: {c: '${HOME}'}\n"
        "    env_file: values.env\n"
        "    build:\n      context: .\n      args: [HOME, 'D=${PATH}']\n",
        files={"values.env": "E=${HOME}\nF=${PATH:-none}\n"},
    )
    text = _resolved_text(task)
    assert "s1-operator-home" not in text
    assert "s1-operator-bin" not in text
    assert "compose-home" in text and "compose-path" in text


@pytest.mark.parametrize("top", ["secrets", "configs"])
def test_an_environment_backed_secret_or_config_gets_the_stand_in(
    monkeypatch, tmp_path, top
):
    """A secret or config read from HOME or PATH carries the stand-in into the
    launch, which hands it to the container as a file."""
    from benchflow.runtime import Environment

    home = tmp_path / "s1-operator-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{tmp_path}/s1-operator-bin:{os.environ['PATH']}")
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    task = _compose_task(
        tmp_path / "task",
        f"services:\n  main:\n    {top}: [h, p]\n"
        f"{top}:\n  h: {{environment: HOME}}\n  p: {{environment: PATH}}\n",
    )
    sandbox = Environment.from_task(task, sandbox="docker").inner
    if getattr(sandbox, "_launch", None) is None:
        sandbox.freeze_launch()
    launch = sandbox._launch
    text = json.dumps(launch.env) + launch.path.read_text()
    sources = [v for k, v in launch.env.items() if k.startswith("BENCHFLOW_COMPOSE_")]
    assert len(sources) == 2
    assert all("compose-home" in v or "compose-path" in v for v in sources)
    assert "s1-operator-home" not in json.dumps(sources)
    assert "s1-operator-bin" not in json.dumps(sources)
    assert "compose-" in text


def test_docker_buildkit_never_reaches_a_service(monkeypatch, tmp_path):
    """Read through ${...} it is empty; copied by a bare entry, the launch
    would fill it again, so the frozen project does not read back and the
    run is refused."""
    from benchflow.runtime import Environment
    from benchflow.task.env import TaskEnvNotAllowedError

    monkeypatch.setenv("DOCKER_BUILDKIT", "1")
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    read = _compose_task(
        tmp_path / "read",
        "services:\n  main:\n    environment: ['B=${DOCKER_BUILDKIT:-unset}']\n",
    )
    assert '"B": "unset"' in _resolved_text(read)
    copied = _compose_task(
        tmp_path / "copied", "services:\n  main:\n    environment: [DOCKER_BUILDKIT]\n"
    )
    with pytest.raises(TaskEnvNotAllowedError) as raised:
        Environment.from_task(copied, sandbox="docker").inner.freeze_launch()
    assert "back differently, at services.main.environment.DOCKER_BUILDKIT" in str(
        raised.value
    )


def test_a_named_home_keeps_its_value(monkeypatch, tmp_path):
    home = tmp_path / "s1-operator-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BENCHFLOW_ALLOW_TASK_ENV", "HOME")
    task = _compose_task(
        tmp_path / "task", "services:\n  main:\n    environment: ['A=${HOME}']\n"
    )
    assert "s1-operator-home" in _resolved_text(task)


def test_the_resolution_env_keeps_compose_working(tmp_path):
    """Docker is called by the path PATH gives it; nothing else changes, and
    a named variable keeps its value."""
    from benchflow.task.compose_env import _resolution_env

    staged = SimpleNamespace(
        private_folder=lambda name: (
            (tmp_path / name).mkdir(exist_ok=True) or tmp_path / name
        )
    )
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "docker").write_text("#!/bin/sh\n")
    (bindir / "docker").chmod(0o755)
    env = {"PATH": f"{tmp_path}/absent:{bindir}", "HOME": "/s1/home", "CPUS": "2"}
    resolve_env, stand_ins, docker = _resolution_env(env, staged, frozenset())
    assert docker == str(bindir / "docker")
    assert resolve_env == {
        "PATH": str(tmp_path / "compose-path"),
        "HOME": str(tmp_path / "compose-home"),
        "CPUS": "2",
    }
    assert stand_ins == {
        str(tmp_path / "compose-home"): "${HOME}",
        str(tmp_path / "compose-path"): "${PATH}",
    }
    assert _resolution_env(env, staged, frozenset({"HOME", "PATH"})) == (
        env,
        {},
        "docker",
    )


def test_the_compose_probe_gets_the_reduced_environment(monkeypatch):
    """Daytona's preflight asks whether docker compose is here: the plugin
    gets the environment every Compose call of a task gets, not the run's."""
    import subprocess

    from benchflow.task import compose_env

    seen: list[dict] = []
    monkeypatch.setenv("S1_PROVIDER_KEY", "s1-dummy-provider-key")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: seen.append(k.get("env")) or SimpleNamespace(returncode=0),
    )
    assert compose_env._compose_cli_available()
    assert seen and seen[0] is not None
    assert "S1_PROVIDER_KEY" not in seen[0]
    assert seen[0]["PATH"] == os.environ["PATH"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["failed", "short", "cut", "unrecorded"])
async def test_the_vm_check_refuses_what_the_vm_did_not_resolve(answer):
    """An ordinary build inside the task, but the VM's realpath batch failed
    (or answered for fewer paths): nothing shows where the paths land, so the
    check refuses instead of judging them as written."""
    project = {
        "services": {"main": {"build": {"context": "/tmp/task/src"}}},
    }
    inner = _vm_run(project)

    async def run(command):
        argv = shlex.split(command)
        if argv[:2] == ["sh", "-c"] and argv[3] == "realpath":
            if answer == "failed":
                return SimpleNamespace(return_code=1, stdout="", stderr="gone")
            if answer == "cut":
                # The whole answer, its last three bytes lost on the way.
                return SimpleNamespace(
                    return_code=0, stdout=_realpath_answer(argv[4:])[:-3]
                )
            if answer == "unrecorded":
                # Every line, with the count right, but a last line cut short
                # and no completion record.
                lines = "".join(f"{p}\n" for p in argv[4:])
                return SimpleNamespace(return_code=0, stdout=lines[:-4] + "\n")
            return SimpleNamespace(return_code=0, stdout=argv[4] + "\n")
        return await inner(command)

    refused = await check_compose_in_vm(
        run, ["docker", "compose"], "/tmp/task", ["/tmp/task"]
    )
    lines = [r.describe() for r in refused]
    assert len(lines) == 1, lines
    assert "could not verify that they are inside the task's folder" in lines[0]
    assert "/tmp/task/src" in lines[0]


def test_the_runner_platform_never_reaches_a_task_file(monkeypatch, tmp_path):
    """DOCKER_DEFAULT_PLATFORM is left out while a task's files resolve: read
    through ${...} it gets the default (and is reported as defaulted). The
    launch still has it, so Compose applies the operator's platform when it
    builds and creates the services, from the frozen file, which reads back
    unchanged."""
    from benchflow.runtime import Environment

    monkeypatch.setenv("DOCKER_DEFAULT_PLATFORM", "linux/s1-operator-platform")
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    task = _compose_task(
        tmp_path / "task",
        "services:\n  main:\n"
        "    environment: ['P=${DOCKER_DEFAULT_PLATFORM:-none}']\n"
        "    labels: {p: '${DOCKER_DEFAULT_PLATFORM}'}\n",
    )
    checked = check_compose(task / "environment")
    assert not checked.refused, [r.describe() for r in checked.refused]
    text = json.dumps(checked.project)
    assert "s1-operator-platform" not in text
    assert '"P": "none"' in text
    assert "DOCKER_DEFAULT_PLATFORM" in {r.variable for r in checked.defaulted}
    sandbox = Environment.from_task(task, sandbox="docker").inner
    if getattr(sandbox, "_launch", None) is None:
        sandbox.freeze_launch()
    launch = sandbox._launch
    assert "s1-operator-platform" not in launch.path.read_text()
    assert launch.env["DOCKER_DEFAULT_PLATFORM"] == "linux/s1-operator-platform"


def test_a_bare_platform_entry_is_refused(monkeypatch, tmp_path):
    """Copied by a bare entry, the launch would fill it again: the frozen
    project does not read back and the run is refused."""
    from benchflow.runtime import Environment
    from benchflow.task.env import TaskEnvNotAllowedError

    monkeypatch.setenv("DOCKER_DEFAULT_PLATFORM", "linux/s1-operator-platform")
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    task = _compose_task(
        tmp_path / "task",
        "services:\n  main:\n    environment: [DOCKER_DEFAULT_PLATFORM]\n",
    )
    with pytest.raises(TaskEnvNotAllowedError) as raised:
        Environment.from_task(task, sandbox="docker").inner.freeze_launch()
    assert (
        "back differently, at services.main.environment.DOCKER_DEFAULT_PLATFORM"
        in str(raised.value)
    )
    assert "s1-operator-platform" not in str(raised.value)


def test_the_resolution_env_leaves_out_the_platform(tmp_path):
    from benchflow.task.compose_env import _resolution_env, compose_process_env

    staged = SimpleNamespace(private_folder=lambda name: tmp_path / name)
    env = compose_process_env(
        environ={"DOCKER_DEFAULT_PLATFORM": "linux/arm64"},
        allowed=(),
        host_access=False,
    )
    assert env["DOCKER_DEFAULT_PLATFORM"] == "linux/arm64"
    resolved, _, _ = _resolution_env(env, staged, frozenset())
    assert "DOCKER_DEFAULT_PLATFORM" not in resolved
    named, _, _ = _resolution_env(env, staged, frozenset({"DOCKER_DEFAULT_PLATFORM"}))
    assert named["DOCKER_DEFAULT_PLATFORM"] == "linux/arm64"


def test_the_compose_probe_passes_the_docker_config_as_a_flag(monkeypatch, tmp_path):
    """A Compose plugin installed only under the operator's DOCKER_CONFIG is
    found: the probe gets the client configuration as --config, as every
    Compose call of a task does, and that configuration looks for plugins in
    DOCKER_CONFIG's cli-plugins."""
    import subprocess

    from benchflow.task import compose_env

    config = tmp_path / "s1-docker-config"
    (config / "cli-plugins").mkdir(parents=True)
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    seen: list[list[str]] = []

    def run(args, **kwargs):
        seen.append(list(args))
        assert "DOCKER_CONFIG" not in kwargs["env"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    assert compose_env._compose_cli_available()
    argv = seen[0]
    assert argv[-2:] == ["compose", "version"]
    folder = Path(argv[argv.index("--config") + 1])
    client = json.loads((folder / "config.json").read_text())
    assert str(config / "cli-plugins") in client["cliPluginsExtraDirs"]


@pytest.mark.parametrize("named", [False, True])
def test_a_task_reading_home_is_warned_once(monkeypatch, tmp_path, caplog, named):
    """${HOME} unescaped (working_dir: ${HOME}/x) gets the stand-in: one
    warning per task names the field and the remedy. A named HOME keeps its
    value and is not warned about."""
    from benchflow.task import compose_env

    monkeypatch.setattr(compose_env, "_STAND_INS_WARNED", set())
    monkeypatch.setattr(compose_env, "_CHECK_MEMO", {})
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "s1-operator-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    if named:
        monkeypatch.setenv("BENCHFLOW_ALLOW_TASK_ENV", "HOME")
    task = _compose_task(
        tmp_path / "s1-task",
        "services:\n  main:\n    working_dir: ${HOME}/x\n"
        "    environment: ['A=$${HOME}']\n",
    )
    caplog.set_level("WARNING", logger="benchflow.task.compose_env")
    for _ in range(2):
        compose_env._CHECK_MEMO.clear()
        checked = check_compose(task / "environment")
        assert not checked.refused, [r.describe() for r in checked.refused]
    warned = [
        r.getMessage() for r in caplog.records if "private folder" in r.getMessage()
    ]
    if named:
        assert not warned, warned
        return
    assert len(warned) == 1, warned
    assert (
        "the task s1-task's environment/docker-compose.yaml uses ${HOME}" in warned[0]
    )
    assert "services.main.working_dir" in warned[0]
    assert "services.main.environment" not in warned[0]
    assert "--allow-task-env HOME" in warned[0]
    assert "a path inside the container" in warned[0]


def test_the_home_warning_names_fields_not_values(monkeypatch, tmp_path, caplog):
    """A label written in list form whose key is a granted variable's value:
    the warning names services.main.labels, never the key."""
    from benchflow.task import compose_env

    monkeypatch.setattr(compose_env, "_STAND_INS_WARNED", set())
    monkeypatch.setattr(compose_env, "_CHECK_MEMO", {})
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("S1_GRANTED", "s1-granted-label-value")
    monkeypatch.setenv("BENCHFLOW_ALLOW_TASK_ENV", "S1_GRANTED")
    task = _compose_task(
        tmp_path / "s1-labels",
        "services:\n  main:\n    labels: ['${S1_GRANTED}=${HOME}/x']\n"
        "    x-s1-svc:\n      s1-ext-key: ${HOME}/y\n"
        "x-s1-top:\n  s1-top-key: ${HOME}/z\n",
    )
    caplog.set_level("WARNING", logger="benchflow.task.compose_env")
    checked = check_compose(task / "environment")
    assert not checked.refused, [r.describe() for r in checked.refused]
    warned = [
        r.getMessage() for r in caplog.records if "private folder" in r.getMessage()
    ]
    assert len(warned) == 1, warned
    assert "services.main.labels" in warned[0]
    assert "s1-granted-label-value" not in warned[0]
    for key in ("s1-ext-key", "s1-top-key", "x-s1-svc", "x-s1-top"):
        assert key not in warned[0], warned[0]
    # Compose keeps the top-level extension (a service-level one it drops).
    assert "(<extension>, services.main.labels)" in warned[0]


def test_a_task_not_reading_home_or_path_is_not_warned(monkeypatch, tmp_path, caplog):
    from benchflow.task import compose_env

    monkeypatch.setattr(compose_env, "_STAND_INS_WARNED", set())
    monkeypatch.setattr(compose_env, "_CHECK_MEMO", {})
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    task = _compose_task(
        tmp_path / "s1-plain",
        "services:\n  main:\n    working_dir: /app\n    build:\n      context: .\n",
    )
    caplog.set_level("WARNING", logger="benchflow.task.compose_env")
    checked = check_compose(task / "environment")
    assert not checked.refused, [r.describe() for r in checked.refused]
    assert not [r for r in caplog.records if "private folder" in r.getMessage()]
