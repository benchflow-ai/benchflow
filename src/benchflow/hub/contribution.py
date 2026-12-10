"""Manifest for a finished job's contribution to a pinned Hub version."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

from benchflow._utils.raw_evidence import refuse_raw_evidence
from benchflow._utils.scoring import extract_reward, finite_reward
from benchflow.agents.scripts import script_label
from benchflow.hub._job_archive import (
    is_link_inventory_record,
    keep_job_entry,
    load_job_for_upload,
)
from benchflow.publish.redact import redact_value_to_stability

_TARGET = re.compile(r"(?:[^/@\s]+/)?[^/@\s]+@[^/@\s]+")
_NETWORK_MODES = ("public", "no-network", "allowlist", "denylist")
_JOB_CAPS = ("max_cost_usd", "max_sandbox_seconds", "max_tokens", "max_rollouts")


def _object(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _record(path: Path) -> dict[str, Any]:
    if not keep_job_entry(path):
        return {}
    try:
        return _object(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def _text(*values: object) -> str | None:
    return next((v for v in values if isinstance(v, str) and v.strip()), None)


def _caps(value: object, keys: tuple[str, ...]) -> dict[str, int | float] | None:
    record = _object(value)
    return {
        key: record[key] for key in keys if finite_reward(record.get(key)) is not None
    } or None


def _build(
    card: dict[str, Any],
    summary: dict[str, Any],
    result: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    record = (
        _object(card.get("benchflow_build"))
        or _object(summary.get("benchflow_build"))
        or _object(result.get("benchflow_build"))
    )
    dirty = record.get("dirty")
    return {
        "version": _text(
            record.get("version"),
            card.get("benchflow_version"),
            config.get("benchflow_version"),
        ),
        "commit": _text(record.get("commit")),
        "dirty": dirty if isinstance(dirty, bool) else None,
    }


def _network_mode(
    config: dict[str, Any], result: dict[str, Any], card: dict[str, Any]
) -> str | None:
    counts = _object(card.get("network"))
    for mode in (
        result.get("network_mode"),
        config.get("network_mode"),
        next(iter(counts)) if len(counts) == 1 else None,
    ):
        if isinstance(mode, str) and mode in _NETWORK_MODES:
            return mode
    return None


def _file_digest_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _omitted_records(trial_dir: Path, folder: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for root, dirs, files in trial_dir.walk():
        dirs[:] = sorted(name for name in dirs if keep_job_entry(root / name))
        if root == trial_dir:
            continue
        for name in sorted(files):
            path = root / name
            if not (keep_job_entry(path) and is_link_inventory_record(path)):
                continue
            rel = path.relative_to(trial_dir).as_posix()
            _check_reference(rel, "omitted record path")
            try:
                sha256, size = _file_digest_and_size(path)
            except OSError as exc:
                raise ValueError(
                    f"could not read omitted record {rel} in {folder}: {exc}"
                ) from None
            records.append({"path": rel, "sha256": sha256, "size": size})
    records.sort(key=lambda item: item["path"])
    return records


def _trial(
    folder: str,
    digest: str,
    config: dict[str, Any],
    result: dict[str, Any],
    card: dict[str, Any],
    omitted_records: list[dict[str, Any]],
) -> dict[str, Any]:
    card_agent = _object(card.get("agent"))
    card_model = _object(card.get("model"))
    versions = _object(config.get("harness_versions")) or _object(
        result.get("harness_versions")
    )
    harness = _text(config.get("harness_mode"), card_agent.get("harness"))
    main_role = "cli" if harness == "native" else "adapter"
    name = _text(config.get("agent"), result.get("agent"), card_agent.get("name"))
    skip_install = config.get("skip_install")
    return {
        "folder": folder,
        "task_digest": digest,
        "reward": finite_reward(extract_reward(result)),
        "outcome": _text(_object(result.get("agent_outcome")).get("status")),
        "agent": {
            "name": script_label(name) if name else None,
            "version": _text(
                config.get("agent_version"),
                _object(versions.get(main_role)).get("version"),
                result.get("agent_version"),
            ),
        },
        "model": _text(config.get("model"), result.get("model"), card_model.get("id")),
        "settings": {
            "harness": harness,
            "effort": _text(config.get("reasoning_effort"), card_model.get("effort")),
            "sandbox": _text(
                config.get("environment"), _object(card.get("sandbox")).get("backend")
            ),
            "network_mode": _network_mode(config, result, card),
            "skip_install": skip_install if isinstance(skip_install, bool) else None,
            "timeout_sec": finite_reward(config.get("timeout_sec")),
            "budget": _caps(card.get("budget"), _JOB_CAPS),
            "trial_budget": _caps(
                _object(result.get("trial_budget")).get("budget"), ("tokens", "turns")
            ),
        },
        "omitted_records": omitted_records,
    }


def _dataset_pin(record: dict[str, Any]) -> str | None:
    name = _text(record.get("dataset_name"))
    version = _text(record.get("dataset_version"))
    return f"{name}@{version}" if name and version else None


def _check_dataset(recorded: str | None, target: str) -> None:
    if recorded and recorded != target:
        safe, _ = redact_value_to_stability(recorded)
        raise ValueError(f"the job recorded dataset {safe}, but --to names {target}")


def _check_reference(value: object, label: str) -> None:
    _, replacements = redact_value_to_stability(value)
    if replacements:
        raise ValueError(f"credential-like text in the contribution {label}")


def mask_contribution_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Mask manifest values with the archive's structural redactor."""
    _check_reference(manifest.get("dataset"), "target")
    for trial in manifest.get("trials", ()):
        _check_reference(trial.get("folder"), "trial folder")
        for record in trial.get("omitted_records", ()):
            _check_reference(record.get("path"), "omitted record path")
    masked, _ = redact_value_to_stability(manifest)
    return masked


def contribution_manifest(job_dir: Path, target: str) -> dict[str, Any]:
    """Read the archived records of the attempts kept by the SDK."""
    if not _TARGET.fullmatch(target):
        raise ValueError(
            "a contribution target must be name@version or owner/name@version"
        )
    _check_reference(target, "target")
    refuse_raw_evidence(job_dir)
    if not keep_job_entry(job_dir):
        raise ValueError("the contribution job folder is excluded from the archive")
    card = _record(job_dir / "run-card.json")
    summary = _record(job_dir / "summary.json")
    evaluation = _record(job_dir / "evaluation.json")
    for record in (summary, evaluation):
        _check_dataset(_dataset_pin(record), target)
    _check_dataset(_text(_object(card.get("tasks")).get("dataset")), target)

    try:
        job = load_job_for_upload(job_dir)
    except FileNotFoundError:
        raise ValueError(
            "the job contains no finished trials with result.json"
        ) from None
    build = _build(card, summary, {}, {})
    trials = []
    missing = []
    folders = sorted(
        set(job.unreadable)
        | {trial.path for trial in job.trials if trial.source == "result.json"}
    )
    for path in folders:
        folder = path.relative_to(job_dir).as_posix()
        _check_reference(folder, "trial folder")
        config = _record(path / "config.json")
        result = _record(path / "result.json")
        result_digest = _text(result.get("task_digest"))
        config_digest = _text(config.get("task_digest"))
        digest = result_digest or config_digest
        if digest is None:
            missing.append(folder)
            continue
        if result_digest and config_digest and result_digest != config_digest:
            raise ValueError(f"conflicting task_digest records in {folder}")
        if not result or path in job.unreadable:
            raise ValueError(f"no readable result.json in {folder}")
        for record in (result, config):
            _check_dataset(_dataset_pin(record), target)
        if build["version"] is None:
            build = _build(card, summary, result, config)
        trials.append(
            _trial(
                folder,
                digest,
                config,
                result,
                card,
                _omitted_records(path, folder),
            )
        )
    if missing:
        raise ValueError("missing task_digest in trials: " + ", ".join(missing))
    if not trials:
        raise ValueError("the job contains no finished trials with result.json")
    return mask_contribution_manifest(
        {
            "dataset": target,
            "benchflow_build": build,
            "counts": {"trials": len(trials), "digests_present": len(trials)},
            "trials": trials,
        }
    )
