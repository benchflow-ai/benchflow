"""Materialize the publisher's job-relative trial history for a hub archive."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from benchflow._utils.attempt_decision import DECISION_FILE, FINAL, RETRIED
from benchflow._utils.disk_space import write_text_atomic
from benchflow._utils.raw_evidence import is_raw_evidence

# Limits in the hub's read_ledger and LineageArchive schema.
MAX_ARCHIVE_BYTES = 1 << 20


class SlotMapError(ValueError):
    """The explicitly requested campaign cannot describe this job."""


def read_object(path: Path) -> dict:
    """An optional receipt. Links and unreadable receipts supply no evidence."""
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _label(value: object) -> str | None:
    return (
        value
        if isinstance(value, str)
        and value.strip()
        and value.isprintable()
        and len(value) <= 256
        else None
    )


def _timestamp(value: object) -> str | None:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is not None:
                return parsed.isoformat()
        except ValueError:
            pass
    return None


def _children(path: Path):
    if path.is_dir() and not path.is_symlink():
        for child in sorted(path.iterdir()):
            if (
                not child.is_symlink()
                and child.is_dir()
                and not is_raw_evidence(path, child.name)
            ):
                yield child


def _trials(job: Path):
    for folder in _children(job):
        if folder.name != ".set-aside":
            yield folder, None
    for batch in _children(job / ".set-aside"):
        receipt = read_object(batch / "set-aside.json")
        moved = receipt.get("moved")
        for folder in _children(batch):
            if isinstance(moved, list) and folder.name in moved:
                yield folder, receipt


def _job_rows(job: Path, rules: set[str]):
    rows = {}
    slots = {}
    groups = defaultdict(list)
    for folder, set_aside in _trials(job):
        result = read_object(folder / "result.json")
        if (
            not result
            or result.get("purpose") == "reviewer"
            or "n_total_trials" in result
        ):
            continue
        decision = read_object(folder / DECISION_FILE)
        task = (
            _label(result.get("task_name"))
            or _label(decision.get("task"))
            or _label(result.get("trial_name"))
        )
        if not task:
            continue
        slot = (
            task,
            *(_label(result.get(key)) for key in ("model", "agent", "harness")),
        )
        name = folder.relative_to(job).as_posix()
        if not name.isprintable() or len(name) > 1024:
            raise ValueError("A trial folder cannot be represented in hub lineage")
        slots[name] = slot
        ending = decision.get("decision")
        evidence = decision.get("lineage")
        evidence = evidence if isinstance(evidence, dict) else {}
        outcome = (
            _label(result.get("score_outcome"))
            or _label(result.get("outcome"))
            or _label(evidence.get("outcome"))
        )
        void = _label(set_aside.get("reason")) if set_aside is not None else None
        if ending == RETRIED and set_aside is None:
            void = _label(evidence.get("retry_rule")) or "retried"
        valid = None
        if set_aside is not None or ending == RETRIED:
            valid = False
        elif evidence and ending == FINAL and outcome in ("passed", "failed"):
            valid = True
        row = rows[name] = dict(
            id=name,
            attempt=None,
            parent=None,
            start_reason=None,
            valid=valid,
            void_reason=void,
            started_at=_timestamp(result.get("started_at")),
            outcome=outcome,
        )
        groups[slot].append((row, evidence, decision))

    for group in groups.values():
        _number_slot(group, rules)
    return rows, slots


def _number_slot(group: list, rules: set[str]) -> None:
    """Local ordinals follow recorded retry loops. Missing history stays unknown."""
    loops = defaultdict(dict)
    offset = 0
    for row, evidence, decision in group:
        started = _timestamp(evidence.get("loop_started_at"))
        loop_id = _label(evidence.get("loop"))
        attempt = decision.get("attempt")
        if (
            not started
            or not loop_id
            or type(attempt) is not int
            or not 1 <= attempt <= 1_000_000
        ):
            offset = None
            continue
        loops[started, loop_id][attempt] = (row, evidence, decision)
    last_kept = None
    previous = None
    for key in sorted(loops):
        attempts = loops[key]
        for i, (row, evidence, decision) in sorted(attempts.items()):
            row["attempt"] = offset + i if offset is not None else None
            if row["attempt"] == 1:
                row["start_reason"] = "first"
            elif i > 1 and _label(evidence.get("start_rule")) in rules:
                row["start_reason"] = evidence["start_rule"]
            batch = evidence.get("restart_batch")
            if (
                i == 1
                and batch
                and previous
                and previous["id"].startswith(f".set-aside/{batch}/")
            ):
                row["parent"] = previous["id"]
                if (
                    evidence.get("start_rule") == "restart_changed"
                    and "restart_changed" in rules
                ):
                    row["start_reason"] = "restart_changed"
            if i - 1 in attempts:
                row["parent"] = attempts[i - 1][0]["id"]
            elif i == 1 and offset and previous is not None:
                # Another recorded loop continued this same job-local slot.
                row["parent"] = previous["id"]
            if row["attempt"] and row["attempt"] > 1 and row["parent"] is None:
                # The earlier try left no receipt. The archive cannot attribute
                # a numbered continuation without its predecessor.
                row["attempt"] = None
            if decision.get("decision") == FINAL and row["valid"] is not False:
                if last_kept is not None:
                    last_kept.update(valid=False, void_reason="superseded")
                last_kept = row
            previous = row
        if offset is not None:
            offset += max(attempts)


Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")]


def _printable(value: str) -> str:
    if not value.isprintable():
        raise ValueError("expected printable text")
    return value


def _coordinate(value: str) -> str:
    from benchflow.publish.redact import REDACTED, redact_value_to_stability

    _, masked = redact_value_to_stability(value)
    if masked or REDACTED in value or "[REDACTED" in value:
        raise ValueError("a masked value cannot identify a submission or slot")
    return value


Label = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=256),
    AfterValidator(_printable),
]
Coordinate = Annotated[Label, AfterValidator(_coordinate)]
LongText = Annotated[
    str, Field(min_length=1, max_length=1024), AfterValidator(_printable)
]


class _MapRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class _ModelScope(_MapRecord):
    model: Label


class _Rule(_MapRecord):
    id: Identifier
    text: LongText | None = None
    scope: Literal["all"] | _ModelScope | None = None
    registered_at: AwareDatetime | None = None
    registered_by: Label | None = None


class _Grade(_MapRecord):
    id: LongText
    valid: bool | None = None
    void_reason: Label | None = None


class _Runner(_MapRecord):
    package_version: Label | None = None
    source_commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")] | None = None
    wheel_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None


class _Grading(_MapRecord):
    runner: _Runner | None = None
    scored_at: AwareDatetime | None = None
    rules: list[_Rule] = Field(default_factory=list, max_length=256)
    rows: list[_Grade] = Field(default_factory=list, max_length=10000)


class _Member(_MapRecord):
    job: LongText
    folder: LongText
    start_reason: Identifier | None = None


class _Campaign(_MapRecord):
    rules: list[_Rule] = Field(default_factory=list, max_length=256)
    submission_id: Coordinate
    slots: dict[Coordinate, Annotated[list[_Member], Field(max_length=1_000_000)]]


def _campaign_parent(previous: _Member | None, job: str, slot: str, attempt: int):
    if previous is None:
        return None
    if previous.job == job:
        return previous.folder
    return {"campaign_slot": slot, "attempt": attempt - 1}


def _apply_campaign(
    path: Path, folder: Path, doc: dict, rows: dict, slots: dict
) -> None:
    campaign = _Campaign.model_validate_json(path.read_bytes())
    jobs = {member.job for members in campaign.slots.values() for member in members}
    matching = [
        key
        for key in jobs
        if key == folder.name or (path.parent / key).resolve() == folder.resolve()
    ]
    if len(matching) != 1:
        raise ValueError(f"Campaign map must identify one upload for {folder}")
    job = matching[0]
    doc["submission_id"] = campaign.submission_id
    rules = {r["id"]: r for r in doc["rules"]}
    for rule in campaign.rules:
        value = rule.model_dump(mode="json")
        if rule.id == "first" or (
            rule.id in rules and _Rule.model_validate(rules[rule.id]) != rule
        ):
            raise ValueError(f"Campaign rule conflicts with registration: {rule.id}")
        rules[rule.id] = value
    doc["rules"] = list(rules.values())
    seen = set()
    for slot_key, members in campaign.slots.items():
        previous = None
        local_slot = None
        for i, member in enumerate(members, 1):
            key = (member.job, member.folder)
            if key in seen:
                raise ValueError(f"Duplicate campaign trial: {key}")
            seen.add(key)
            reason = member.start_reason or ("first" if i == 1 else None)
            if member.job == job:
                if member.folder not in rows:
                    raise ValueError(
                        f"Missing campaign trial in {job}: {member.folder}"
                    )
                if local_slot and slots[member.folder] != local_slot:
                    raise ValueError(
                        f"Campaign slot {slot_key} mixes tasks, models or agents"
                    )
                local_slot = slots[member.folder]
                row = rows[member.folder]
                parent = _campaign_parent(previous, job, slot_key, i)
                recorded_parent = row["parent"]
                recorded_reason = row["start_reason"]
                # "first" in a job can follow an earlier upload. A retry
                # with a recorded predecessor or rule always keeps that fact.
                local_first = recorded_reason == "first" and isinstance(parent, dict)
                if (recorded_parent is not None and parent != recorded_parent) or (
                    recorded_reason is not None
                    and not local_first
                    and (
                        (reason is not None and reason != recorded_reason)
                        or (recorded_reason == "first" and i != 1)
                    )
                ):
                    raise ValueError(
                        f"Trial {member.folder}: recorded parent {recorded_parent!r}, "
                        f"start reason {recorded_reason!r}. The slot map gives attempt {i}, "
                        f"parent {parent!r}, start reason {reason!r}"
                    )
                if reason is None and not local_first:
                    reason = recorded_reason
                row.update(
                    campaign_slot=slot_key,
                    attempt=i,
                    parent=parent,
                    start_reason=reason,
                )
            if (i == 1 and reason != "first") or (
                i > 1 and reason is not None and reason not in rules
            ):
                raise ValueError(f"Invalid campaign start_reason for {key}: {reason}")
            previous = member
    if not all((job, name) in seen for name in rows):
        raise ValueError(f"Campaign map is missing trials from {job}")


def _registered_rules(raw: list) -> dict:
    rules = {}
    for entry in raw:
        rule = _Rule.model_validate_json(json.dumps(entry), strict=True)
        if rule.id == "first" or rule.id in rules:
            raise ValueError(f"Invalid or duplicate registered rule: {rule.id}")
        rules[rule.id] = entry
    return rules


def _scoring_receipt(job: Path) -> _Grading | None:
    path = job / "lineage.json"
    if path.is_symlink() or not path.is_file():
        return None
    with path.open("rb") as stream:
        raw = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(raw) > MAX_ARCHIVE_BYTES:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) - _Grading.model_fields.keys():
        return None
    grades = value.get("rows")
    if not isinstance(grades, list) or any(
        not isinstance(grade, dict) or set(grade) - _Grade.model_fields.keys()
        for grade in grades
    ):
        return None
    if not any(value.get(k) for k in ("runner", "scored_at", "rules")) and not any(
        grade.get("valid") is not None or grade.get("void_reason") for grade in grades
    ):
        return None
    return _Grading.model_validate_json(raw, strict=True)


def build_lineage(job: Path, *, slot_map: Path | None = None) -> dict:
    """Read the current receipts. The job-end lineage.json is a snapshot."""
    source = read_object(job / "evaluation.json").get("lineage_rules") or []
    if not isinstance(source, list):
        raise ValueError("Expected an array of registered lineage rules")
    rules = _registered_rules(source)
    rows, slots = _job_rows(job, set(rules))
    doc: dict = {
        "submission_id": None,
        "rules": list(rules.values()),
        "scored_at": None,
        "rows": list(rows.values()),
    }

    # A publisher may have supplied a scoring receipt (only grading fields).
    # SDK snapshots always carry submission_id and trial-history fields. Never
    # use those snapshots as input, including ones made by a previous push.
    published = _scoring_receipt(job)
    if published is not None:
        declared = _registered_rules(
            [
                rule.model_dump(mode="json", exclude_unset=True)
                for rule in published.rules
            ]
        )
        for rule_id, entry in declared.items():
            if rule_id in rules and _Rule.model_validate(
                rules[rule_id]
            ) != _Rule.model_validate(entry):
                raise ValueError(
                    f"Publisher rule conflicts with registration: {rule_id}"
                )
            rules[rule_id] = entry
        doc["rules"] = list(rules.values())
        if published.runner is not None:
            doc["runner"] = published.runner.model_dump(exclude_unset=True)
        doc["scored_at"] = published.model_dump(mode="json")["scored_at"]
        for grade in published.rows:
            if grade.id not in rows:
                raise ValueError(f"Declared grade names a missing trial: {grade.id}")
            if rows[grade.id]["valid"] is False and grade.valid is True:
                raise ValueError(f"Declared grade counts a void trial: {grade.id}")
            row = rows[grade.id]
            row.update(grade.model_dump(exclude={"id"}, exclude_none=True))
            if row["valid"] is True and row["void_reason"] is not None:
                raise ValueError(f"Valid trial has a declared void reason: {grade.id}")

    if slot_map is not None:
        try:
            _apply_campaign(slot_map, job, doc, rows, slots)
        except (OSError, ValueError) as exc:
            raise SlotMapError(str(exc)) from exc
    if len(doc["rules"]) > 256 or len(rows) > 10000:
        raise ValueError("Hub lineage accepts at most 256 rules and 10,000 trials")
    return doc


def encode_lineage(doc: dict) -> bytes:
    def encode(value: dict) -> bytes:
        return (
            json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode()

    data = encode(doc)
    if len(data) <= MAX_ARCHIVE_BYTES:
        return data
    # For a large job, omit optional nulls. The reader supplies the same
    # None defaults, including for legacy trials whose only known fact is id.
    sparse = [{k: v for k, v in row.items() if v is not None} for row in doc["rows"]]
    data = encode({**doc, "rows": sparse})
    if len(data) > MAX_ARCHIVE_BYTES:
        raise ValueError(
            f"Lineage requires {len(data):,} bytes and the hub reader accepts 1 MiB"
        )
    return data


def write_lineage(job: Path) -> bytes:
    """Save the evaluation's job-end snapshot. Packing only reads the job."""
    path = job / "lineage.json"
    if job.is_symlink() or path.is_symlink():
        raise ValueError(f"Cannot write lineage through a symbolic link: {path}")
    # A hand-authored scoring receipt is itself a valid ledger. Keep the
    # input for future pushes; each archive joins it to the current trials.
    if _scoring_receipt(job) is not None:
        return path.read_bytes()
    data = encode_lineage(build_lineage(job))
    write_text_atomic(path, data.decode())
    return data
