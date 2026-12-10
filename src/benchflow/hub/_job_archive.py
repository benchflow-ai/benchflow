"""Input selection shared by Hub job archives and their metadata."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from benchflow._utils.raw_evidence import is_raw_evidence

if TYPE_CHECKING:
    from benchflow.jobs import Job

# Credentials and the operator's own settings stay on this machine.
JOB_ARCHIVE_EXCLUDED_NAMES = frozenset(
    {".env", ".netrc", "auth.json", ".credentials.json"}
)


def is_link_inventory_record(path: Path) -> bool:
    """Whether *path* is a link inventory under an ``integrity/`` folder."""
    return (
        path.parent.name == "integrity"
        and path.name.startswith("links-")
        and path.name.endswith(".json")
    )


def keep_job_entry(path: Path) -> bool:
    """Whether to keep an entry whose parents have already been accepted."""
    if path.name in JOB_ARCHIVE_EXCLUDED_NAMES or path.is_symlink():
        return False
    if path.is_dir():
        return not is_raw_evidence(path.parent, path.name)
    return path.is_file()


def load_job_for_upload(path: Path) -> Job:
    """Read the SDK's kept attempts with the archive's path exclusions."""
    from benchflow.jobs import _load_job

    return _load_job(path, keep=keep_job_entry)
