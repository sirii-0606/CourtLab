"""Atomic persistence, SHA-256 checksums, and manifest I/O for PitchLab."""

from __future__ import annotations

from hashlib import file_digest
import json
from pathlib import Path
import tempfile
import time
from typing import Callable, Iterable, Sequence

from .schemas import ActionRecord, ReviewAudit


def digest_file(path: str | Path) -> str:
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def atomic_write(path: str | Path, write_fn: Callable[[Path], None]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as handle:
        pending = Path(handle.name)
    try:
        write_fn(pending)
        for attempt in range(6):
            try:
                pending.replace(target)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        pending.unlink(missing_ok=True)
    return target


def write_json(path: str | Path, payload: object) -> Path:
    return atomic_write(
        path,
        lambda temp: temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"),
    )


def read_json(path: str | Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> Path:
    lines = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    return atomic_write(path, lambda temp: temp.write_text(lines, encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict]:
    items = []
    text = Path(path).read_text(encoding="utf-8-sig")
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_no}: invalid JSON ({error})") from error
    return items


def read_actions(path: str | Path) -> list[ActionRecord]:
    path = Path(path)
    raw = read_jsonl(path)
    if not raw:
        raise ValueError(f"{path}: action manifest is empty")
    actions: list[ActionRecord] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(raw, 1):
        try:
            action = ActionRecord.model_validate(row)
        except Exception as error:
            raise ValueError(f"{path}:{index}: {error}") from error
        if action.action_id in seen_ids:
            raise ValueError(f"{path}:{index}: duplicate action_id {action.action_id!r}")
        seen_ids.add(action.action_id)
        actions.append(action)
    return actions


def write_actions(path: str | Path, actions: Sequence[ActionRecord]) -> Path:
    return write_jsonl(path, [action.model_dump(mode="json") for action in actions])


def append_review_audit(path: str | Path, entry: ReviewAudit) -> list[ReviewAudit]:
    target = Path(path)
    existing = read_review_audits(target) if target.is_file() else []
    existing.append(entry)
    write_jsonl(target, [item.model_dump(mode="json") for item in existing])
    return existing


def read_review_audits(path: str | Path) -> list[ReviewAudit]:
    target = Path(path)
    if not target.is_file():
        return []
    return [ReviewAudit.model_validate(row) for row in read_jsonl(target)]


def export_json_schemas(output_dir: str | Path) -> list[Path]:
    """Export versioned JSON Schemas for core Pydantic contracts."""
    from .schemas import ActionRecord, PredictionRecord, ReviewAudit

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for name, model in (
        ("action_record.schema.json", ActionRecord),
        ("prediction_record.schema.json", PredictionRecord),
        ("review_audit.schema.json", ReviewAudit),
    ):
        written.append(write_json(output / name, model.model_json_schema()))
    return written
