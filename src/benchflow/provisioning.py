"""BenchFlow Fast mounted-task contract and workspace materialization."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PROVISIONING_BUILD = "build"
PROVISIONING_MOUNTED = "mounted"
PROVISIONING_MODES = frozenset({PROVISIONING_BUILD, PROVISIONING_MOUNTED})

SUPPORTED_MOUNTED_RUNTIMES = frozenset({"apple-container", "docker"})
DEFAULT_RUNTIME_IMAGE = "benchflow-fast-acp:dev"

_COMPOSE_FILES = (
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
)
_RESERVED_WORKSPACE_ROOTS = frozenset(
    {
        ".claude",
        ".codex",
        ".aws",
        ".azure",
        ".config",
        ".docker",
        ".ssh",
        "oracle",
        "solution",
        "skills",
        "tests",
        "verifier",
    }
)
_SENSITIVE_FILENAMES = frozenset(
    {
        "auth.json",
        "credentials.json",
        "credentials.toml",
        "id_ed25519",
        "id_rsa",
        ".netrc",
        ".npmrc",
        ".pypirc",
    }
)
_COLLECT_EXCLUDED_DIRS = frozenset({"node_modules", ".next", ".npm"})


class BFFTaskContractError(ValueError):
    """One or more fail-fast violations of the BFF mounted-task contract."""

    def __init__(self, issues: list[str]) -> None:
        self.issues = tuple(issues)
        details = "\n".join(f"- {issue}" for issue in issues)
        super().__init__(f"BFF task contract validation failed:\n{details}")


@dataclass(frozen=True)
class SetupScript:
    """Validated task setup script and its reproducibility digest."""

    path: Path
    setup_hash: str


@dataclass(frozen=True)
class BFFTaskContract:
    """Validated inputs shared by all BFF mounted runtimes."""

    task_path: Path
    workspace: Path
    workdir: str
    runtime: str
    runtime_image: str
    setup: SetupScript | None
    required_executables: tuple[str, ...]


@dataclass(frozen=True)
class WorkspaceMount:
    """A rollout-private host workspace bound to a container path."""

    source: Path
    target: str
    runtime_root: Path
    workspace_hash: str


def normalize_provisioning(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in PROVISIONING_MODES:
        choices = ", ".join(sorted(PROVISIONING_MODES))
        raise ValueError(f"provisioning must be one of: {choices}")
    return normalized


def validate_mounted_workdir(workdir: str | None) -> str:
    if not workdir:
        raise ValueError("sandbox.workdir is not configured")
    path = PurePosixPath(workdir)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise ValueError(
            "sandbox.workdir must be an absolute, non-root container path; "
            f"got {workdir!r}"
        )
    if path == PurePosixPath("/logs") or PurePosixPath("/logs") in path.parents:
        raise ValueError("sandbox.workdir overlaps the reserved /logs path")
    return str(path)


def _iter_safe_tree(source: Path, *, exclude_dirs: frozenset[str] = frozenset()):
    """Yield safe directories/files without following links."""

    for root, dirnames, filenames in os.walk(source, followlinks=False):
        root_path = Path(root)
        if exclude_dirs:
            dirnames[:] = [name for name in sorted(dirnames) if name not in exclude_dirs]
        else:
            dirnames.sort()
        for name in dirnames:
            path = root_path / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"contains symlink: {path.relative_to(source)}")
            if not stat.S_ISDIR(mode):
                raise ValueError(
                    f"contains unsupported entry: {path.relative_to(source)}"
                )
            yield path, True
        for name in sorted(filenames):
            path = root_path / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"contains symlink: {path.relative_to(source)}")
            if not stat.S_ISREG(mode):
                raise ValueError(
                    f"contains unsupported entry: {path.relative_to(source)}"
                )
            yield path, False


def _tree_issue(label: str, path: Path) -> str | None:
    if path.is_symlink():
        return f"{label} must not be a symlink"
    if not path.exists():
        return None
    if not path.is_dir():
        return f"{label} must be a directory"
    try:
        for _entry in _iter_safe_tree(path):
            pass
    except (OSError, ValueError) as exc:
        return f"{label} {exc}"
    return None


def _workspace_policy_issues(workspace: Path) -> list[str]:
    issues: list[str] = []
    for child in sorted(workspace.iterdir(), key=lambda item: item.name):
        if child.name.casefold() in _RESERVED_WORKSPACE_ROOTS:
            issues.append(
                f"environment/workspace contains reserved root {child.name!r}"
            )
    for path, is_dir in _iter_safe_tree(workspace):
        if not is_dir and path.name.casefold() in _SENSITIVE_FILENAMES:
            relative = path.relative_to(workspace).as_posix()
            issues.append(
                f"environment/workspace contains credential-like file {relative!r}"
            )
    return issues


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _digest_from_reference(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.rsplit("@", 1)[-1].strip()
    if candidate.startswith("sha256:") and len(candidate) == 71:
        return candidate
    return None


def resolve_runtime_image_digest(runtime: str, runtime_image: str) -> str:
    """Resolve the local content digest for a mounted runtime image.

    Apple Container exposes the OCI descriptor digest directly. Docker prefers
    an immutable repository digest and falls back to the local content-addressed
    image ID for images that have never been pushed.
    """

    if runtime == "apple-container":
        command = ["container", "image", "inspect", runtime_image]
    elif runtime == "docker":
        command = ["docker", "image", "inspect", runtime_image]
    else:
        raise ValueError(f"unsupported mounted runtime for image inspection: {runtime}")

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            f"unable to inspect runtime image {runtime_image!r}: {exc}"
        ) from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise RuntimeError(
            f"unable to inspect runtime image {runtime_image!r}: {detail}"
        )

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"runtime image inspection returned invalid JSON for {runtime_image!r}"
        ) from exc
    rows = payload if isinstance(payload, list) else [payload]

    for row in rows:
        if not isinstance(row, dict):
            continue
        if runtime == "apple-container":
            configuration = row.get("configuration")
            if isinstance(configuration, dict):
                descriptor = configuration.get("descriptor")
                if isinstance(descriptor, dict):
                    digest = _digest_from_reference(descriptor.get("digest"))
                    if digest is not None:
                        return digest
        else:
            repo_digests = row.get("RepoDigests")
            if isinstance(repo_digests, list):
                for reference in repo_digests:
                    digest = _digest_from_reference(reference)
                    if digest is not None:
                        return digest
            digest = _digest_from_reference(row.get("Id"))
            if digest is not None:
                return digest

    raise RuntimeError(
        f"runtime image inspection did not report a sha256 digest for {runtime_image!r}"
    )


def validate_bff_task_contract(
    task_path: Path,
    *,
    workdir: str | None,
    runtime: str,
    runtime_image: str | None,
    setup_commands: list[object] | None = None,
    required_executables: list[str] | None = None,
) -> BFFTaskContract:
    """Validate the complete host-side BFF contract and aggregate violations."""

    original_task_path = task_path
    task_path = task_path.resolve()
    environment = task_path / "environment"
    workspace = environment / "workspace"
    issues: list[str] = []

    if original_task_path.is_symlink():
        issues.append("task directory must not be a symlink")
    if environment.is_symlink() or not environment.is_dir():
        issues.append("environment must be a real directory")

    task_document = task_path / "task.md"
    if task_document.is_symlink() or not task_document.is_file():
        issues.append("task.md is missing or is not a real file")

    if runtime not in SUPPORTED_MOUNTED_RUNTIMES:
        choices = ", ".join(sorted(SUPPORTED_MOUNTED_RUNTIMES))
        issues.append(f"sandbox {runtime!r} is unsupported; choose {choices}")
    image = (runtime_image or "").strip()
    if not image or any(char.isspace() for char in image):
        issues.append("runtime image is missing or invalid")

    try:
        target = validate_mounted_workdir(workdir)
    except ValueError as exc:
        issues.append(str(exc))
        target = ""

    if workspace.is_symlink() or not workspace.is_dir():
        issues.append("environment/workspace is missing or is not a real directory")
    else:
        try:
            issues.extend(_workspace_policy_issues(workspace))
        except (OSError, ValueError) as exc:
            issues.append(f"environment/workspace {exc}")

    if setup_commands:
        issues.append(
            "environment.setup_commands is not part of the BFF contract; "
            "use environment/setup.sh"
        )

    setup_path = environment / "setup.sh"
    setup: SetupScript | None = None
    if setup_path.is_symlink():
        issues.append("environment/setup.sh must not be a symlink")
    elif setup_path.exists():
        try:
            mode = setup_path.lstat().st_mode
            if not stat.S_ISREG(mode):
                issues.append("environment/setup.sh must be a regular file")
            else:
                setup = SetupScript(setup_path, _sha256_file(setup_path))
        except OSError as exc:
            issues.append(f"environment/setup.sh cannot be read: {exc}")

    for name in _COMPOSE_FILES:
        if (environment / name).exists():
            issues.append(f"environment/{name} is unsupported by mounted-only BFF")
    if (environment / "benchflow-pre-compose.sh").exists():
        issues.append("environment/benchflow-pre-compose.sh is unsupported by BFF")

    for label, path in (
        ("environment/skills", environment / "skills"),
        ("oracle", task_path / "oracle"),
        ("solution", task_path / "solution"),
        ("verifier", task_path / "verifier"),
        ("tests", task_path / "tests"),
    ):
        issue = _tree_issue(label, path)
        if issue:
            issues.append(issue)

    verifier_dir = task_path / "verifier"
    legacy_tests_dir = task_path / "tests"
    if not verifier_dir.is_dir() and not legacy_tests_dir.is_dir():
        issues.append("verifier directory is missing")

    executables: list[str] = []
    for executable in required_executables or []:
        value = executable.strip()
        if not value or "/" in value or "\\" in value or any(
            char.isspace() for char in value
        ):
            issues.append(f"invalid required executable {executable!r}")
        elif value not in executables:
            executables.append(value)

    if issues:
        raise BFFTaskContractError(issues)
    return BFFTaskContract(
        task_path=task_path,
        workspace=workspace,
        workdir=target,
        runtime=runtime,
        runtime_image=image,
        setup=setup,
        required_executables=tuple(executables),
    )


def _workspace_digest(source: Path) -> str:
    digest = hashlib.sha256()
    for path, is_dir in _iter_safe_tree(source):
        relative = path.relative_to(source).as_posix()
        digest.update(("d\0" if is_dir else "f\0").encode())
        digest.update(relative.encode())
        digest.update(b"\0")
        if not is_dir:
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _runtime_parent() -> Path:
    configured = os.environ.get("BENCHFLOW_FAST_TMPDIR")
    if configured:
        parent = Path(configured).expanduser()
    elif Path("/private/tmp").is_dir():
        parent = Path("/private/tmp/benchflow-fast")
    else:
        parent = Path(tempfile.gettempdir()) / "benchflow-fast"
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def materialize_workspace(contract: BFFTaskContract) -> WorkspaceMount:
    """Copy a validated task workspace into a rollout-private directory."""

    workspace_hash = _workspace_digest(contract.workspace)
    runtime_root = Path(
        tempfile.mkdtemp(prefix=f"{contract.task_path.name}-", dir=_runtime_parent())
    )
    destination = runtime_root / "workspace"
    try:
        shutil.copytree(contract.workspace, destination, symlinks=False)
    except BaseException:
        shutil.rmtree(runtime_root, ignore_errors=True)
        raise
    return WorkspaceMount(destination, contract.workdir, runtime_root, workspace_hash)


def collect_workspace(mount: WorkspaceMount, rollout_dir: Path) -> Path:
    """Persist regular workspace files under ``jobs/.../artifacts/workspace``.

    Heavy regenerable JS dependency/build/cache directories (``node_modules``,
    ``.next``, ``.npm``) are pruned so rollouts do not bloat disk usage.
    """

    destination = rollout_dir / "artifacts" / "workspace"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for path, is_dir in _iter_safe_tree(
        mount.source, exclude_dirs=_COLLECT_EXCLUDED_DIRS
    ):
        relative = path.relative_to(mount.source)
        output = destination / relative
        if is_dir:
            output.mkdir(parents=True, exist_ok=True)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, output)
    return destination
