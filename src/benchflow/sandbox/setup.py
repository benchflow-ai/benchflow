"""Sandbox setup utilities: Dockerfile preprocessing, DinD patching, sandbox creation."""

import base64
import contextlib
import json
import logging
import os
import re
import shlex
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

from benchflow._paths import ignore_symlinks, is_safe_regular_file
from benchflow._utils.modal_gpu import modal_gpu_request
from benchflow._utils.modal_lifetime import VERIFIER_SANDBOX_VIEW, modal_sandbox_timeout
from benchflow.agents.registry import AGENTS
from benchflow.sandbox._exec_output import exec_raw
from benchflow.sandbox.providers import (
    OPTIONAL_SANDBOX_EXTRAS,
    extra_install_hint,
    providers_phrase,
)
from benchflow.skill_policy import validate_container_mount_path
from benchflow.task import RolloutPaths, SandboxPaths, Task
from benchflow.task.build_modes import apply_build_modes

logger = logging.getLogger(__name__)

# Daytona's per-sandbox caps are 4 CPU / 16 GB RAM / 10 GB disk. Tasks declaring
# more fail at sandbox creation, so clamp here to degrade gracefully (slower
# build) instead of erroring out. Override via env if you have higher limits.
_DAYTONA_MAX_CPUS = int(os.environ.get("BENCHFLOW_DAYTONA_MAX_CPUS", "4"))
_DAYTONA_MAX_MEMORY_MB = int(os.environ.get("BENCHFLOW_DAYTONA_MAX_MEMORY_MB", "16384"))
_DAYTONA_MAX_STORAGE_MB = int(
    os.environ.get("BENCHFLOW_DAYTONA_MAX_STORAGE_MB", "10240")
)

# Directories to ignore when copying deps
_IGNORE_DIRS = {
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    ".git",
    ".mypy_cache",
    ".ruff_cache",
}


def _stage_ignore(directory: str, contents: list[str]) -> list[str]:
    """``shutil.copytree`` ignore callback: drop noise dirs *and* every symlink.

    Composes :func:`shutil.ignore_patterns` for ``_IGNORE_DIRS`` with
    :func:`benchflow._paths.ignore_symlinks` so a task-controlled symlink
    cannot smuggle host files into the Docker build context (#411).
    """
    pattern_skip = set(shutil.ignore_patterns(*_IGNORE_DIRS)(directory, contents))
    link_skip = set(ignore_symlinks(directory, contents))
    return sorted(pattern_skip | link_skip)


_HEREDOC_RE = re.compile(r"<<-?\s*['\"]?([A-Za-z0-9_.-]+)['\"]?")


def _raise_missing_optional_sandbox_dependency(
    sandbox_type: str,
    exc: ImportError,
) -> NoReturn:
    extra = OPTIONAL_SANDBOX_EXTRAS[sandbox_type]
    raise RuntimeError(
        f"Missing optional dependency for {sandbox_type!r} sandbox. "
        f"Install it with {extra_install_hint(extra)}."
    ) from exc


def _modal_dockerfile_uses_python_base(dockerfile_path: Path) -> bool:
    """Return True if any Dockerfile stage is based on a Python image."""
    try:
        lines = dockerfile_path.read_text().splitlines()
    except OSError:
        return False

    for line in lines:
        parts = line.strip().split()
        if not parts or parts[0].upper() != "FROM":
            continue
        image_parts = [part for part in parts[1:] if not part.startswith("--")]
        if not image_parts:
            continue
        image = image_parts[0].lower()
        if image.startswith("python:") or "/python:" in image:
            return True
    return False


def _modal_add_python_version(dockerfile_path: Path) -> str | None:
    """Python version Modal should add to Dockerfile images that lack Python."""
    configured = os.environ.get("BENCHFLOW_MODAL_ADD_PYTHON")
    if configured is None and _modal_dockerfile_uses_python_base(dockerfile_path):
        return None
    value = (configured if configured is not None else "3.12").strip()
    return value or None


def _modal_added_python_custody(version: str, lib: str = "/usr/local/lib") -> str:
    """The build step after Modal's ``add_python``: the shared libraries it
    puts in the system loader's folder, which Modal's build leaves
    group-writable (owner 0:0, mode 0775), made root's alone, so BenchFlow's
    loader check (``lockdown.LoaderCustodyError``) can pass a non-root start.
    Exactly those three files, never a link: no other file of the image is
    touched, and the check itself is unchanged."""
    names = (f"libpython{version}.so", f"libpython{version}.so.1.0", "libpython3.so")
    paths = " ".join(shlex.quote(f"{lib}/{name}") for name in names)
    return (
        f"for f in {paths}; do "
        'if [ -f "$f" ] && [ ! -L "$f" ]; then chmod go-w "$f" || exit 1; fi; '
        "done"
    )


def _modal_heredoc_decoder(body: str) -> str:
    encoded = base64.b64encode(body.encode()).decode()
    code = f"import base64,sys;sys.stdout.buffer.write(base64.b64decode({encoded!r}))"
    return f"python3 -c {shlex.quote(code)}"


def _modal_rewrite_heredoc_line(line: str, match: re.Match[str], body: str) -> str:
    before = line[: match.start()].rstrip()
    decoder = _modal_heredoc_decoder(body)

    cat_match = re.search(r"cat\s*>\s*(?P<target>\S+)\s*$", before)
    if cat_match:
        target = cat_match.group("target")
        return f"{before[: cat_match.start()]}{decoder} > {target}"

    stripped = before.strip()
    if stripped.upper() == "RUN":
        shell = "/bin/bash" if "pipefail" in body else "/bin/sh"
        return f"RUN {decoder} | {shell}"
    if stripped.upper().startswith("RUN "):
        command = stripped[3:].strip()
        if command.endswith("-"):
            command = command[:-1].rstrip()
        return f"RUN {decoder} | {command}"
    return line


def _modal_rewrite_dockerfile_heredocs(text: str) -> str:
    """Rewrite Dockerfile heredocs into syntax accepted by Modal's parser."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        match = _HEREDOC_RE.search(line)
        if not match:
            out.append(line)
            i += 1
            continue

        delimiter = match.group(1)
        body_lines: list[str] = []
        i += 1
        while i < len(lines) and lines[i].strip() != delimiter:
            body_lines.append(lines[i])
            i += 1

        if i == len(lines):
            out.append(line)
            out.extend(body_lines)
            break

        body = "\n".join(body_lines) + "\n"
        out.append(_modal_rewrite_heredoc_line(line, match, body))
        i += 1

    suffix = "\n" if text.endswith("\n") else ""
    return "\n".join(out) + suffix


def _modal_builder_dockerfile(
    dockerfile_path: Path,
) -> tuple[Path, Callable[[], None]]:
    text = dockerfile_path.read_text()
    rewritten = _modal_rewrite_dockerfile_heredocs(text)
    if rewritten == text:
        return dockerfile_path, lambda: None

    tmpdir = tempfile.TemporaryDirectory(prefix="benchflow-modal-dockerfile-")
    tmp_path = Path(tmpdir.name) / "Dockerfile"
    tmp_path.write_text(rewritten)
    return tmp_path, tmpdir.cleanup


def _create_benchflow_modal_environment_class():
    """Create a ModalSandbox subclass with BenchFlow's image-build defaults."""
    # Import the optional ``modal`` dependency eagerly so a missing
    # ``sandbox-modal`` extra surfaces here — where the caller wraps this in
    # ``except ModuleNotFoundError`` and raises the actionable extra hint —
    # rather than deep inside ``start()`` as a raw traceback.
    import modal  # noqa: F401

    from benchflow.sandbox.modal_impl import ModalSandbox

    class BenchFlowModalSandbox(ModalSandbox):
        async def start(self, force_build: bool) -> None:
            """Starts the Modal sandbox, adding Python for plain Linux images."""
            gpu_config = modal_gpu_request(
                self.task_env_config.gpus, self.task_env_config.gpu_types
            )
            from modal import App, Image, Secret, Volume

            def noop_cleanup_dockerfile() -> None:
                return None

            cleanup_dockerfile: Callable[[], None] = noop_cleanup_dockerfile
            docker_image = self.task_env_config.docker_image

            if docker_image:
                registry_secret = (
                    Secret.from_name(self._registry_secret)
                    if self._registry_secret
                    else None
                )
                if ".dkr.ecr." in docker_image:
                    self._image = Image.from_aws_ecr(
                        docker_image,
                        secret=registry_secret,
                    )
                else:
                    self._image = Image.from_registry(
                        docker_image,
                        secret=registry_secret,
                    )
            else:
                dockerfile_path = self._environment_definition_path
                modal_dockerfile_path, cleanup_dockerfile = _modal_builder_dockerfile(
                    dockerfile_path
                )
                add_python = _modal_add_python_version(dockerfile_path)
                self._image = Image.from_dockerfile(
                    modal_dockerfile_path,
                    force_build=force_build,
                    context_dir=self.environment_dir,
                    add_python=add_python,
                )
                if add_python:
                    # Modal's own Python, not the task's: root's alone.
                    self._image = self._image.run_commands(
                        _modal_added_python_custody(add_python)
                    )

            self._app = await App.lookup.aio(
                name="__benchflow__",
                create_if_missing=True,
            )

            secrets_config = [Secret.from_name(secret) for secret in self._secrets]
            volumes_config = {
                mount_path: Volume.from_name(volume_name)
                for mount_path, volume_name in self._volumes.items()
            }

            try:
                self._sandbox = await self._create_sandbox(
                    gpu_config=gpu_config,
                    secrets_config=secrets_config,
                    volumes_config=volumes_config,
                )
            finally:
                cleanup_dockerfile()
            # Before any shell: an image ENV with bash's start-up names is
            # refused (ModalSandbox._refuse_startup_names, startup_name).
            await self._refuse_startup_names()

            # Log directories (Sandbox.filesystem: Modal refuses the legacy
            # Sandbox.mkdir, see ModalSandbox._make_log_dirs).
            await self._make_log_dirs()

            # The agent's log folder is writable by every user; /logs/verifier
            # is root's 0755 from here on, checked (#1247).
            from benchflow.sandbox._verifier_dir import (
                check_verifier_dir,
                close_verifier_dir_cmd,
            )

            # BENCHFLOW_MODAL_RLIMITS (opt-in): every later exec runs with
            # its limits (ModalSandbox._hold_rlimits).
            await self._hold_rlimits()

            closed = await exec_raw(
                self.exec,
                f"chmod 777 {SandboxPaths.agent_dir}; {close_verifier_dir_cmd()}",
            )
            check_verifier_dir(getattr(closed, "stdout", "") or "")
            from benchflow.sandbox import egress_gateway

            # Last, as ModalSandbox.start: a denylist held at the gateway.
            await egress_gateway.start_hold(self)

    return BenchFlowModalSandbox


def _get_agent_skill_paths() -> list[str]:
    """Derive Dockerfile skill symlink targets from all agents' skill_paths.

    Returns deduplicated list of absolute paths (with $HOME resolved to /root).
    Only includes $HOME-based paths; $WORKSPACE paths are runtime-only.
    """
    paths: list[str] = []
    seen: set[str] = set()
    for cfg in AGENTS.values():
        for sp in cfg.skill_paths:
            if sp.startswith("$HOME/"):
                resolved = sp.replace("$HOME", "/root")
                if resolved not in seen:
                    seen.add(resolved)
                    paths.append(resolved)
    return paths


def _dep_local_name(src_path: str) -> str:
    """Compute a short unique local name for a dependency path.

    packages/environments/claw-gmail  -> claw-gmail
    tasks/email-foo/environment/skills -> skills
    tasks/email-foo/data              -> email-foo__data
    """
    parts = Path(src_path).parts
    if len(parts) == 1:
        return parts[0]
    basename = parts[-1]
    if basename in ("data", "config", "src", "lib", "skills", "environment"):
        return f"{parts[-2]}__{basename}"
    return basename


def stage_dockerfile_deps(
    task_path: Path,
    context_root: Path,
) -> None:
    """Copy Dockerfile COPY sources into environment/_deps/ and rewrite paths.

    When a Dockerfile references files relative to the repo root (e.g.
    `COPY packages/environments/claw-gmail /app`), the Docker build context
    (set to environment/) won't find them. This function:

    1. Scans the Dockerfile for COPY instructions
    2. Copies each source from context_root into environment/_deps/
    3. Rewrites the COPY instruction to use the local _deps/ path

    Args:
        task_path: Path to the task directory (contains environment/Dockerfile)
        context_root: Path to the repo root where COPY sources are relative to
    """
    env_dir = task_path / "environment"
    dockerfile_path = env_dir / "Dockerfile"
    if not dockerfile_path.exists():
        return

    content = dockerfile_path.read_text()
    lines = content.split("\n")
    new_lines = []

    for line in lines:
        rewritten = _rewrite_copy_line(line, env_dir, context_root)
        new_lines.append(rewritten if rewritten is not None else line)

    dockerfile_path.write_text("\n".join(new_lines))


def override_dockerfile_base_image(task_path: Path, base_image: str) -> int:
    """Rewrite Dockerfile ``FROM`` images for a copied task directory.

    This is a runtime reproduction hook for historical runs that used the same
    task definitions but a different base-image namespace. It should be applied
    only to a temporary task copy, never to the source task tree.
    """
    replacement = base_image.strip()
    if not replacement or any(char.isspace() for char in replacement):
        raise ValueError("--base-image-override must be a non-empty image reference")

    dockerfile_path = task_path / "environment" / "Dockerfile"
    if not dockerfile_path.exists():
        return 0

    from_line = re.compile(r"^(\s*FROM(?:\s+--[^\s]+)*\s+)(\S+)(.*)$", re.I)
    rewritten = 0
    new_lines: list[str] = []
    for line in dockerfile_path.read_text().splitlines():
        match = from_line.match(line)
        if match:
            new_lines.append(f"{match.group(1)}{replacement}{match.group(3)}")
            rewritten += 1
        else:
            new_lines.append(line)
    dockerfile_path.write_text("\n".join(new_lines) + "\n")
    return rewritten


def _stage_copy_source(src_path: str, env_dir: Path, context_root: Path) -> str:
    """Stage a single COPY source into ``_deps/`` and return its rewritten path.

    Returns the original ``src_path`` unchanged when it cannot or should not be
    staged (absolute path, build arg, ``.``, glob, or a source that does not
    exist under ``context_root``).

    Sources that resolve outside ``context_root`` (e.g. ``../outside-secret``)
    are rejected: with a permissive SDK ``context_root`` a malicious Dockerfile
    could otherwise stage arbitrary host files into ``environment/_deps/``
    where they then enter the build context (issue #363).
    """
    # Skip sources already relative to env dir, absolute, or using build args.
    if src_path.startswith("/") or src_path.startswith("$") or src_path == ".":
        return src_path
    # Globs can't be resolved to a single staged path — leave them alone.
    if any(ch in src_path for ch in "*?["):
        return src_path

    abs_src = context_root / src_path
    # Reject sources that escape ``context_root`` via ``..`` or symlinks.
    # ``resolve(strict=False)`` collapses ``..`` segments without requiring the
    # file to exist yet (Dockerfile lint can run before sources are present).
    try:
        resolved_src = abs_src.resolve(strict=False)
        resolved_root = context_root.resolve(strict=False)
    except (OSError, RuntimeError):
        # Unresolvable paths (e.g. symlink loops) — refuse to stage them.
        logger.warning(
            "stage_dockerfile_deps: refusing to stage COPY source %r "
            "(path could not be resolved)",
            src_path,
        )
        return src_path
    if not resolved_src.is_relative_to(resolved_root):
        logger.warning(
            "stage_dockerfile_deps: refusing to stage COPY source %r — "
            "resolves outside context_root %s",
            src_path,
            resolved_root,
        )
        return src_path
    if not abs_src.exists():
        return src_path

    # Reject symlinked sources outright (#411). Following a symlink here
    # would bake the link target into the Docker build context, which is an
    # exfiltration sink. ``abs_src.is_symlink()`` does *not* follow the
    # link, so this is checked before any read.
    if abs_src.is_symlink():
        logger.warning(
            "stage_dockerfile_deps: refusing to stage symlinked source %s",
            abs_src,
        )
        return src_path

    dep_name = _dep_local_name(src_path)
    local_dest = env_dir / "_deps" / dep_name

    if local_dest.parent.is_symlink() or local_dest.is_symlink():
        logger.warning(
            "stage_dockerfile_deps: refusing linked destination for %r", src_path
        )
        return src_path

    if abs_src.is_dir():
        if local_dest.exists():
            shutil.rmtree(local_dest)
        # ``symlinks=False`` is the default but we re-state it for
        # readability; the composed ignore drops both noise dirs and any
        # symlink found inside the tree.
        shutil.copytree(
            abs_src,
            local_dest,
            symlinks=False,
            ignore=_stage_ignore,
        )
    elif is_safe_regular_file(abs_src):
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(abs_src, local_dest)
    else:
        logger.warning("stage_dockerfile_deps: refusing non-regular source %s", abs_src)
        return src_path
    apply_build_modes(abs_src, local_dest)
    return f"_deps/{dep_name}"


def _rewrite_copy_line(line: str, env_dir: Path, context_root: Path) -> str | None:
    """Rewrite a single Dockerfile ``COPY`` line, staging its sources.

    Handles both the shell form (``COPY src... dst``, including multiple
    sources) and the JSON/exec form (``COPY ["src", "dst"]``). Every source
    argument is staged into ``_deps/``. Returns the rewritten line, or
    ``None`` if the line is not a ``COPY`` that needs staging.

    A ``COPY`` line that looks like it has sources but cannot be parsed
    emits a warning rather than being silently skipped.
    """
    # Shell form: COPY [--flags...] src... dst
    shell_match = re.match(r"^(\s*COPY\s+(?:--\S+\s+)*)(\S.*\S|\S)\s*$", line)
    if shell_match:
        prefix = shell_match.group(1)
        args_str = shell_match.group(2)

        # JSON/exec form: COPY ["src", ..., "dst"]
        if args_str.startswith("["):
            try:
                args = json.loads(args_str)
            except json.JSONDecodeError:
                logger.warning(
                    "stage_dockerfile_deps: could not parse JSON-form COPY, "
                    "leaving unchanged: %s",
                    line.strip(),
                )
                return None
            if not isinstance(args, list) or len(args) < 2:
                logger.warning(
                    "stage_dockerfile_deps: malformed JSON-form COPY, "
                    "leaving unchanged: %s",
                    line.strip(),
                )
                return None
            *sources, dst = [str(a) for a in args]
            new_sources = [
                _stage_copy_source(s, env_dir, context_root) for s in sources
            ]
            if new_sources == sources:
                return None  # nothing staged
            return f"{prefix}{json.dumps([*new_sources, dst])}"

        # Shell form: split into whitespace-separated args. The last arg is
        # the destination; everything before it is a source (>= 1 source).
        try:
            args = shlex.split(args_str)
        except ValueError:
            logger.warning(
                "stage_dockerfile_deps: could not parse COPY arguments, "
                "leaving unchanged: %s",
                line.strip(),
            )
            return None
        if len(args) < 2:
            logger.warning(
                "stage_dockerfile_deps: COPY has fewer than 2 arguments, "
                "leaving unchanged: %s",
                line.strip(),
            )
            return None
        *sources, dst = args
        new_sources = [_stage_copy_source(s, env_dir, context_root) for s in sources]
        if new_sources == sources:
            return None  # nothing staged
        return f"{prefix}{' '.join(new_sources)} {dst}"

    return None


def _docker_copy_dir(path: str) -> str:
    return path.rstrip("/") + "/"


def _inject_skills_into_dockerfile(
    task_path: Path, skills_dir: Path, *, sandbox_dir: str = "/skills"
) -> None:
    """Inject skills into the task's Dockerfile (baked into image).

    Copies skills_dir into environment/_deps/skills/ and appends COPY + symlink
    lines to the Dockerfile. This is more reliable than runtime upload since
    skills are part of the image.
    """
    env_dir = task_path / "environment"
    sandbox_dir = validate_container_mount_path(sandbox_dir)
    dockerfile_path = env_dir / "Dockerfile"
    if not dockerfile_path.exists() or not skills_dir.is_dir():
        return
    if not any(skills_dir.iterdir()):
        logger.info("Skills injection skipped: skills directory is empty")
        return

    dest = env_dir / "_deps" / "skills"
    if dest.exists():
        shutil.rmtree(dest)
    # Refuse to follow symlinks under skills_dir (#411). A symlink baked
    # into the image would otherwise serve attacker-chosen content to every
    # agent for the lifetime of the build.
    shutil.copytree(skills_dir, dest, symlinks=False, ignore=_stage_ignore)

    lines = [
        "",
        "# Skills directory (injected by benchflow --skills-dir)",
        f"COPY _deps/skills {_docker_copy_dir(sandbox_dir)}",
    ]
    for agent_path in _get_agent_skill_paths():
        parent = str(Path(agent_path).parent)
        lines.append(f"RUN mkdir -p {parent} && ln -sf {sandbox_dir} {agent_path}")

    content = dockerfile_path.read_text()
    dockerfile_path.write_text(content + "\n".join(lines) + "\n")
    logger.info(
        f"Skills injected into Dockerfile: {len(list(skills_dir.iterdir()))} items"
    )


def _decode_mountinfo_path(value: str) -> str:
    """Decode the octal escapes used by ``/proc/self/mountinfo``."""
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _mountinfo_path_mapping(cwd: str, mountinfo: str) -> tuple[str, str] | None:
    """Return host-source/container-destination for a containing bind mount."""
    current = Path(cwd)
    best: tuple[str, str] | None = None
    for line in mountinfo.splitlines():
        fields = line.split(" - ", 1)[0].split()
        if len(fields) < 5:
            continue
        root = _decode_mountinfo_path(fields[3])
        dest = _decode_mountinfo_path(fields[4])
        try:
            current.relative_to(dest)
        except ValueError:
            continue
        if root == "/" or dest == "/":
            continue
        if best is None or len(dest) > len(best[1]):
            best = (root, dest)
    return best


def _detect_dind_mount() -> tuple[str, str] | None:
    """Detect Docker-in-Docker host path translation.

    When running inside a devcontainer that shares the host Docker socket,
    bind mount paths must be translated from container paths to host paths.

    Returns (host_source, container_dest) tuple, or None if not in DinD.
    """
    import subprocess as _sp

    try:
        cwd = str(Path.cwd())
        if Path("/.dockerenv").exists():
            hostname = _sp.check_output(["hostname"], text=True).strip()
            result = _sp.run(
                ["docker", "inspect", hostname],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                data = json.loads(result.stdout)
                best = None
                for mount in data[0].get("Mounts", []):
                    if mount.get("Type") != "bind":
                        continue
                    dest = mount.get("Destination", "")
                    if cwd.startswith(dest) and (
                        best is None or len(dest) > len(best[1])
                    ):
                        best = (mount["Source"], dest)
                if best is not None:
                    return best
        mountinfo = Path("/proc/self/mountinfo").read_text(errors="replace")
        return _mountinfo_path_mapping(cwd, mountinfo)
    except Exception:
        logger.debug("DinD mount detection failed", exc_info=True)
        return None


_DIND_PATCH_APPLIED = False


def _patch_docker_dind() -> None:
    """Monkey-patch DockerSandboxEnvVars for DinD path translation.

    When running inside a devcontainer, HOST_*_PATH env vars need to use
    host filesystem paths, not container paths.

    Idempotent: safe to call repeatedly; only applies the wrapper once.
    Called from ``Rollout.__init__`` so importing ``benchflow.rollout`` has
    no side effects on sandbox/provider behavior — only constructing a
    rollout activates the DinD compatibility shim.
    """
    global _DIND_PATCH_APPLIED
    if _DIND_PATCH_APPLIED:
        return

    dind_mount = _detect_dind_mount()
    if not dind_mount:
        return

    host_source, container_dest = dind_mount
    logger.info(f"DinD detected: {container_dest} → {host_source}")

    from benchflow.sandbox.docker import DockerSandboxEnvVars

    _original = DockerSandboxEnvVars.to_env_dict

    def _patched(self, include_os_env=True):  # type: ignore[override]
        env = _original(self, include_os_env=include_os_env)
        for key in (
            "HOST_VERIFIER_LOGS_PATH",
            "HOST_AGENT_LOGS_PATH",
            "HOST_ARTIFACTS_PATH",
        ):
            val = env.get(key, "")
            if val.startswith(container_dest):
                env[key] = host_source + val[len(container_dest) :]
        return env

    DockerSandboxEnvVars.to_env_dict = _patched  # type: ignore[assignment, ty:invalid-assignment]
    _DIND_PATCH_APPLIED = True


def _create_sandbox_environment(
    sandbox_type: str,
    task: Task,
    task_path: Path,
    rollout_name: str,
    rollout_paths: RolloutPaths,
    preserve_agent_network: bool = False,
    environment_manifest: Any = None,
    block_cloud_metadata: bool = False,
    cloud_metadata_root_agent: bool = False,
    allow_cloud_metadata: bool = False,
) -> Any:
    """Create a sandbox environment (Docker, Daytona, or Modal).

    When ``environment_manifest`` is provided, its declared controls take
    effect at sandbox-construction time: the manifest's runnable ``image``
    overrides ``task.config.sandbox.docker_image`` (so the manifest —
    not the task's local Dockerfile — drives image selection), and the
    manifest's ``task_selection`` + ``forward_env`` are resolved into a
    persistent env overlay so the values reach the container's entrypoint
    via compose and every subsequent ``sandbox.exec`` call.

    A task that asks to lift the cloud metadata block (its own
    ``allow_cloud_metadata = true``) is refused here unless the caller passes
    the run's grant, *allow_cloud_metadata* (``--allow-cloud-metadata``):
    every sandbox BenchFlow makes for a task comes through here, so a task
    can't lift it by itself on any path.
    """
    from benchflow.sandbox.cloud_metadata import refuse_ungranted_opt_in
    from benchflow.sandbox.egress_denylist import agent_network_sandbox_config

    refuse_ungranted_opt_in(
        task.config,
        task_name=str(getattr(task, "name", None) or task_path.name),
        allow_cloud_metadata=allow_cloud_metadata,
    )
    # An [agent] allowlist override is enforced like a sandbox allowlist, so
    # the provider sees it (NET_ADMIN overlay, snapshot-restore guard).
    env_config = (
        task.config.sandbox
        if not preserve_agent_network
        and getattr(getattr(task.config, "agent", None), "network_mode", None)
        == "no-network"
        else agent_network_sandbox_config(task.config)
    )
    environment_dir = task_path / "environment"
    if not environment_dir.exists():
        environment_dir = task.paths.environment_dir
    _validate_task_runtime_for_launch(
        task,
        sandbox_type=sandbox_type,
        task_path=task_path,
        environment_dir=environment_dir,
        environment_manifest=environment_manifest,
        # Checked below, on the sandbox's own copy, as the sandbox runs it.
        check_compose=False,
    )
    # Under a network policy, no compose service holds a way around its
    # rules, whatever the cloud metadata opt-out says. A Docker
    # sandbox checks the project its run resolves, when it freezes the
    # launch (DockerSandbox.freeze_launch); a provider's Compose is not
    # resolved here, so its raw file is read.
    from benchflow.sandbox.service_cover import (
        ServiceCoverError,
        policy_power_refusal,
    )
    from benchflow.task.compose_env import COMPOSE_ON_HOST

    refusal = (
        None
        if sandbox_type in COMPOSE_ON_HOST
        else policy_power_refusal(task.config, environment_dir)
    )
    if refusal:
        raise ServiceCoverError(refusal)
    from benchflow.sandbox.cloud_metadata import task_compose_topology

    joined = task_compose_topology(environment_dir)
    if sandbox_type not in COMPOSE_ON_HOST and joined.main_chain_end == "host":
        # main would share the host's own namespace through another service:
        # no rule of the trial's may go there (the lead's 04:5xZ ruling).
        raise ServiceCoverError(
            "sandbox startup refused: main joins the network namespace of "
            f"service {joined.main_netns_owner!r} (network_mode: "
            f"{joined.main_network_mode}), which is the host's own network, where "
            "no rule of the trial's may go"
        )
    if sandbox_type in COMPOSE_ON_HOST:
        from benchflow._utils.trial_warnings import report_trial_warning
        from benchflow.sandbox._compose import (
            unread_compose_file,
            unread_compose_warning,
        )
        from benchflow.task.compose_env import host_access_allowed, pid_joins

        if host_access_allowed():
            from benchflow.sandbox.service_cover import _compose_services

            joins = pid_joins(_compose_services(environment_dir))
            if joins:
                # Granted by the operator's host access: named in the trial.
                warning = (
                    "services share a pid namespace ("
                    + ", ".join(f"{n} joins {t}" for n, t in joins)
                    + "), which BENCHFLOW_ALLOW_TASK_HOST_ACCESS grants: a process "
                    "in one can release the other's hold before its rules are in"
                )
                logger.warning(warning)
                report_trial_warning(warning)
        unread = unread_compose_file(environment_dir)
        if unread is not None:
            # 0.10.1 names it; reading the other names is a later release's
            # (the services would then start under the hold).
            warning = unread_compose_warning(unread)
            logger.warning(warning)
            report_trial_warning(warning)
    # Every backend builds and launches from a private, no-follow copy of
    # the environment folder, never the task's own files.
    if (
        sandbox_type == "daytona"
        and not env_config.docker_image
        and environment_manifest is None
    ):
        staged = _stage_environment(environment_dir, task_path.name, "daytona")
    else:
        staged = _stage_environment(environment_dir, task_path.name)
    try:
        sandbox = _make_sandbox(
            sandbox_type,
            task,
            task_path,
            rollout_name,
            rollout_paths,
            env_config,
            staged,
            preserve_agent_network=preserve_agent_network,
            environment_manifest=environment_manifest,
            block_cloud_metadata=block_cloud_metadata,
            cloud_metadata_root_agent=cloud_metadata_root_agent,
        )
    except BaseException:
        staged.remove()
        raise
    # Whatever the policy and the agent, main's processes, root's included,
    # never reach the cloud metadata endpoints; only the task opts out
    # A Docker sandbox adds the rule before main's own processes
    # start; other sandboxes keep their provider's policy. On the sandbox,
    # never a copy of the task's config (84a2f2ed).
    with contextlib.suppress(AttributeError):
        sandbox._main_metadata_rule = not getattr(
            task.config, "allows_cloud_metadata", False
        )
        # The network policy every service is held to ("" when open): the
        # launch's check reads it (DockerSandbox.freeze_launch).
        from benchflow.sandbox.service_cover import restricted_policy

        sandbox._network_policy = restricted_policy(task.config)
        # Every rule of main's namespace from BenchFlow's helper, and main
        # without NET_ADMIN and NET_RAW, whatever the policy and the opt-out
        # (a Docker sandbox decides at its start: DockerSandbox
        # ._decide_rules_by_helper).
        sandbox._wants_rules_by_helper = True
    import weakref

    # Never ``remove``: the collector can run this while the same thread
    # holds the staging lock (PY8-B23-STAGING-GC). ``release`` only queues.
    weakref.finalize(sandbox, staged.release)
    return sandbox


def _stage_environment(
    environment_dir: Path, task_name: str, sandbox_type: str | None = None
) -> Any:
    """The private copy of a task's environment folder (refused with the
    task's name for a link out of it or a special file)."""
    from benchflow.task.compose_env import host_access_allowed
    from benchflow.task.env import TaskEnvNotAllowedError
    from benchflow.task.staging import StagingRefused, stage_environment

    try:
        if sandbox_type == "daytona":
            from benchflow.sandbox.daytona_context_stage import (
                stage_daytona_environment,
            )

            return stage_daytona_environment(
                environment_dir, allow_outside=host_access_allowed()
            )
        return stage_environment(environment_dir, allow_outside=host_access_allowed())
    except StagingRefused as exc:
        raise TaskEnvNotAllowedError({task_name: exc.refused}) from None


def _make_sandbox(
    sandbox_type: str,
    task: Task,
    task_path: Path,
    rollout_name: str,
    rollout_paths: RolloutPaths,
    env_config: Any,
    staged: Any,
    *,
    preserve_agent_network: bool,
    environment_manifest: Any,
    block_cloud_metadata: bool = False,
    cloud_metadata_root_agent: bool = False,
) -> Any:
    from benchflow.sandbox.cloud_metadata import task_compose_topology
    from benchflow.task.config import NetworkMode

    environment_dir = staged.environment_dir
    from benchflow.sandbox.verifier_network import verifier_network_mode

    if (
        not preserve_agent_network
        and env_config.allow_internet is False
        and verifier_network_mode(task.config) != "no-network"
    ):
        # An oracle's run of an offline task whose verifier needs a network
        # (verifier.network_mode allowlist or public: ProgramBench's download):
        # main keeps its network for the verifier, and the oracle's turn is
        # offline by every-process rules installed before solve.sh, the marked
        # egress proxy alone exempt. Main gets NET_ADMIN for them
        # (compose_needs_net_admin: no-network kept open).
        env_config = env_config.model_copy(deep=True)
        env_config.allow_internet = True
        env_config._offline_by_rules = True
    elif preserve_agent_network and env_config.allow_internet is False:
        # LLM agents run inside the sandbox and need outbound network for model
        # APIs and first-run agent installation. BenchFlow enforces the task's
        # no-web policy at the agent layer instead of applying the container
        # network block for these runs.
        env_config = env_config.model_copy(deep=True)
        env_config.allow_internet = True
    elif (
        preserve_agent_network
        and env_config.network_mode == NetworkMode.PUBLIC
        and getattr(task.config.agent, "network_mode", None) == NetworkMode.NO_NETWORK
    ):
        # An [agent] no-network over an online sandbox: the agent's uid
        # firewall arms inside ``main`` as for an offline sandbox run by a
        # model agent, so the provider gets the same pair (no-network kept
        # open) and stacks the NET_ADMIN overlay iptables needs. Without it
        # the firewall failed and every agent trial of such a task errored.
        env_config = env_config.model_copy(deep=True)
        env_config.network_mode = NetworkMode.NO_NETWORK
        env_config.allow_internet = True
    if (
        block_cloud_metadata
        and env_config.network_mode == NetworkMode.PUBLIC
        and env_config.allow_internet
        and not getattr(task.config, "allows_cloud_metadata", False)
        and not task_compose_topology(environment_dir).main_shares_outside_network
    ):
        # The run refuses the cloud metadata endpoints inside main (see
        # lockdown.cloud_metadata_plan); the compose backends give main the
        # NET_ADMIN those rules need (compose_needs_net_admin). Never under
        # the task's opt-out, whatever the caller asked, and never when the
        # task's compose file puts main on the host's network (or another
        # container's): NET_ADMIN there is power over the host's firewall.
        # For a root agent the rules refuse root too.
        if env_config is task.config.sandbox:
            env_config = env_config.model_copy(deep=True)
        env_config.arm_cloud_metadata_block(root_agent=cloud_metadata_root_agent)
        if preserve_agent_network:
            # No-web at the agent layer: root's uid firewall in main needs
            # main's NET_ADMIN, whatever adds the metadata block's rules.
            env_config.need_agent_uid_firewall()

    manifest_env: dict[str, str] = {}
    if environment_manifest is not None:
        from benchflow.environment.manifest import (
            resolve_manifest_image,
            resolve_manifest_runtime_env,
        )

        manifest_image = resolve_manifest_image(environment_manifest)
        if manifest_image:
            # Image control point — manifest's run target wins over task.toml's
            # docker_image so a benchmark author can pin the runtime image
            # from the manifest without editing every task.toml.
            if env_config is task.config.sandbox:
                env_config = env_config.model_copy(deep=True)
            env_config.docker_image = manifest_image
        manifest_env = resolve_manifest_runtime_env(
            environment_manifest, task_id=task_path.name
        )

    # The Compose service the verifier runs in (Docker backends only).
    verifier_service = getattr(
        getattr(task.config, "verifier", None), "service", "main"
    )
    if sandbox_type == "docker":
        from benchflow.sandbox.docker import DockerSandbox

        sandbox = DockerSandbox(
            environment_dir=environment_dir,
            environment_name=task_path.name,
            session_id=rollout_name,
            rollout_paths=rollout_paths,
            task_env_config=env_config,
            persistent_env=manifest_env or None,
            staged_environment=staged,
            verifier_service=verifier_service,
            verifier_inputs_dir=getattr(
                getattr(task, "paths", None), "tests_dir", None
            ),
        )
        # Refused here, before the sandbox exists, with what it would run.
        _freeze(sandbox)
        return sandbox
    elif sandbox_type == "remote-docker":
        from benchflow.sandbox.remote_docker import RemoteDockerSandbox

        sandbox = RemoteDockerSandbox(
            environment_dir=environment_dir,
            environment_name=task_path.name,
            session_id=rollout_name,
            rollout_paths=rollout_paths,
            task_env_config=env_config,
            persistent_env=manifest_env or None,
            staged_environment=staged,
            verifier_service=verifier_service,
            verifier_inputs_dir=getattr(
                getattr(task, "paths", None), "tests_dir", None
            ),
        )
        _freeze(sandbox)
        return sandbox
    elif sandbox_type == "daytona":
        try:
            from benchflow.sandbox._sdk_ops import apply as _apply_daytona_patches
            from benchflow.sandbox.daytona import DaytonaSandbox, _load_daytona_sdk
            from benchflow.sandbox.daytona_reaper import AUTO_STOP_MIN

            # ``benchflow.sandbox.daytona`` is deliberately import-safe without the
            # optional Daytona SDK (#358), so the imports above succeed even on a
            # base install. Force the SDK to load here — at env selection — so a
            # missing ``[sandbox-daytona]`` extra fails fast with the same
            # actionable install hint as ``modal``, instead of leaking a raw
            # ``ImportError`` deep inside ``DaytonaSandbox.__init__`` after the
            # CPU/memory clamping below has already run (BF-1).
            _load_daytona_sdk()
        except ImportError as exc:
            _raise_missing_optional_sandbox_dependency("daytona", exc)

        _apply_daytona_patches()

        if env_config.cpus > _DAYTONA_MAX_CPUS:
            logger.warning(
                "Clamping cpus %d -> %d for Daytona (override with BENCHFLOW_DAYTONA_MAX_CPUS)",
                env_config.cpus,
                _DAYTONA_MAX_CPUS,
            )
            env_config.cpus = _DAYTONA_MAX_CPUS
        if env_config.memory_mb > _DAYTONA_MAX_MEMORY_MB:
            logger.warning(
                "Clamping memory_mb %d -> %d for Daytona (override with BENCHFLOW_DAYTONA_MAX_MEMORY_MB)",
                env_config.memory_mb,
                _DAYTONA_MAX_MEMORY_MB,
            )
            env_config.memory_mb = _DAYTONA_MAX_MEMORY_MB
        if env_config.storage_mb > _DAYTONA_MAX_STORAGE_MB:
            logger.warning(
                "Clamping storage_mb %d -> %d for Daytona (override with BENCHFLOW_DAYTONA_MAX_STORAGE_MB)",
                env_config.storage_mb,
                _DAYTONA_MAX_STORAGE_MB,
            )
            env_config.storage_mb = _DAYTONA_MAX_STORAGE_MB

        sandbox = DaytonaSandbox(
            environment_dir=environment_dir,
            environment_name=task_path.name,
            session_id=rollout_name,
            rollout_paths=rollout_paths,
            task_env_config=env_config,
            # Daytona stops a sandbox whose controller went quiet this long
            # (DAYTONA-START round 3); a stopped one is deleted a day later.
            auto_stop_interval_mins=AUTO_STOP_MIN,
            auto_delete_interval_mins=1440,
            persistent_env=manifest_env or None,
        )
        sandbox._daytona_contexts = getattr(staged, "daytona_contexts", None)
        # DinD: checked before the Daytona sandbox is created, on the copy
        # it uploads; the VM checks again before the hook.
        _preflight_daytona_compose(
            environment_dir,
            task_path.name,
            _task_values(task, environment_manifest, task_path.name),
            env_config,
        )
        return sandbox
    elif sandbox_type == "modal":
        try:
            modal_environment_class = _create_benchflow_modal_environment_class()
        except ModuleNotFoundError as exc:
            _raise_missing_optional_sandbox_dependency("modal", exc)
        modal_environment_class.preflight()

        return modal_environment_class(
            environment_dir=environment_dir,
            environment_name=task_path.name,
            session_id=rollout_name,
            rollout_paths=rollout_paths,
            task_env_config=env_config,
            persistent_env=manifest_env or None,
            # BENCHFLOW_MODAL_SANDBOX_TIMEOUT; a value out of range is
            # refused here, before any sandbox.
            sandbox_timeout_secs=modal_sandbox_timeout(),
        )
    elif sandbox_type == "agentcore":
        try:
            import bedrock_agentcore  # noqa: F401
        except ImportError as exc:
            _raise_missing_optional_sandbox_dependency("agentcore", exc)

        from benchflow.sandbox.agentcore import AgentCoreSandbox

        AgentCoreSandbox.preflight()
        return AgentCoreSandbox(
            environment_dir=environment_dir,
            environment_name=task_path.name,
            session_id=rollout_name,
            rollout_paths=rollout_paths,
            task_env_config=env_config,
            persistent_env=manifest_env or None,
        )
    elif sandbox_type == "apple-container":
        from benchflow.sandbox.apple_container import AppleContainerSandbox

        AppleContainerSandbox.preflight()
        return AppleContainerSandbox(
            environment_dir=environment_dir,
            environment_name=task_path.name,
            session_id=rollout_name,
            rollout_paths=rollout_paths,
            task_env_config=env_config,
            persistent_env=manifest_env or None,
        )
    else:
        raise ValueError(
            f"Unknown sandbox_type: {sandbox_type!r} (use {providers_phrase(quote=True)})"
        )


def _freeze(sandbox: Any) -> None:
    """Check and freeze a Docker sandbox's Compose project now, before it
    exists (``DockerSandbox.freeze_launch``); a stand-in sandbox class
    without one is left as it is."""
    if callable(getattr(type(sandbox), "freeze_launch", None)):
        sandbox.freeze_launch()


def _task_values(task: Task, environment_manifest: Any, task_id: str) -> dict:
    from benchflow.task.compose_env import task_compose_values

    return task_compose_values(
        task.config.sandbox.env, environment_manifest, task_id=task_id
    )


def _preflight_daytona_compose(
    environment_dir: Path, task_name: str, values: dict, env_config: Any
) -> None:
    from benchflow.task.compose_env import check_compose, compose_path
    from benchflow.task.env import TaskEnvNotAllowedError

    if not compose_path(environment_dir).exists():
        return
    refused = check_compose(
        environment_dir,
        values,
        sandbox_type="daytona",
        sandbox_config=env_config,
    ).refused
    if refused:
        raise TaskEnvNotAllowedError({task_name: refused})


def _validate_task_runtime_for_launch(
    task: Task,
    *,
    sandbox_type: str,
    task_path: Path,
    environment_dir: Path | None = None,
    environment_manifest: Any = None,
    check_compose: bool = True,
) -> None:
    """Fail closed before launch when a real parsed task has unsupported fields
    or reads a variable of the operator's environment nobody named."""

    from benchflow.sandbox.egress_denylist import agent_network_sandbox_config
    from benchflow.task.compose_env import (
        COMPOSE_CHECKED,
        refused_compose_env,
        task_compose_values,
    )
    from benchflow.task.config import TaskConfig
    from benchflow.task.document import TaskDocument
    from benchflow.task.env import TaskEnvNotAllowedError, check_task_env
    from benchflow.task.runtime_capabilities import raise_for_task_runtime_support
    from benchflow.task.runtime_view import TaskRuntimeView

    document = getattr(task, "document", None)
    config = getattr(task, "config", None)
    if isinstance(config, TaskConfig):
        # A ${VAR} the operator did not name is refused here, before the
        # sandbox exists, rather than when its table is filled after start.
        check_task_env(config, task=task_path.name)
        if check_compose and sandbox_type in COMPOSE_CHECKED:
            # Check the project Compose resolves, as the run would.
            refused = refused_compose_env(
                environment_dir or task.paths.environment_dir,
                task_compose_values(
                    config.sandbox.env, environment_manifest, task_id=task_path.name
                ),
                sandbox_type=sandbox_type,
                sandbox_config=agent_network_sandbox_config(config),
            )
            if refused:
                raise TaskEnvNotAllowedError({task_path.name: refused})
    if isinstance(document, TaskDocument):
        # Config overlays replace task.config without rewriting the author's
        # document. Keep document-only checks, but admit the resources/policies
        # that this run will actually use. Never mutate the source document.
        runtime_task: TaskDocument | TaskConfig = (
            replace(document, config=config)
            if isinstance(config, TaskConfig)
            else document
        )
    elif isinstance(config, TaskConfig):
        runtime_task = config
    else:
        return

    runtime_view = TaskRuntimeView.from_task(task, task_dir=task_path)
    raise_for_task_runtime_support(
        runtime_task,
        sandbox=sandbox_type,
        task_dir=runtime_view.task_dir,
        # A separate verifier's sandbox runs no agent (its lifetime check).
        verifier_sandbox=getattr(task, VERIFIER_SANDBOX_VIEW, False) is True,
    )


# Backward compatibility alias
_create_environment = _create_sandbox_environment
