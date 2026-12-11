"""Manifest validation and atomic artifact writes."""

from dataclasses import dataclass, replace
from hashlib import file_digest
import json
from pathlib import Path
import tempfile


LABELS = ("not_good", "good")
SPLIT_FIELDS = ("clip_id", "group", "session_id", "stroke_id", "sha256")


@dataclass(frozen=True)
class Clip:
    clip_id: str
    path: Path
    group: str
    label: str | None = None
    session_id: str | None = None
    stroke_id: str | None = None
    athlete_id: str | None = None
    camera: str | None = None
    stroke_type: str | None = None
    source_outcome: str | None = None
    contact_frame: int | None = None
    hitter_side: str | None = None

    def reference(self, digest):
        return {
            "clip_id": self.clip_id,
            "path": str(self.path.resolve()),
            "group": self.group,
            "session_id": self.session_id,
            "stroke_id": self.stroke_id,
            "athlete_id": self.athlete_id,
            "camera": self.camera,
            "stroke_type": self.stroke_type,
            "label": self.label,
            "sha256": digest,
        }


def read_manifest(path):
    path = Path(path)
    clips = []
    ids = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            clip_id, media, group = (row[key] for key in ("clip_id", "path", "group"))
            if any(not isinstance(value, str) or not value.strip() for value in (clip_id, media, group)):
                raise ValueError("clip_id, path, and group must be nonempty strings")
            if clip_id in ids:
                raise ValueError(f"duplicate clip ID {clip_id!r}")
            label = row.get("label")
            if label not in (*LABELS, "skip", None):
                raise ValueError(f"invalid label {label!r}")
            metadata = {key: row.get(key) for key in (
                "session_id", "stroke_id", "athlete_id", "camera", "stroke_type", "source_outcome"
            )}
            if any(value is not None and (not isinstance(value, str) or not value.strip())
                   for value in metadata.values()):
                raise ValueError("optional metadata must be nonempty strings or null")
            contact = row.get("contact_frame")
            if contact is not None and (type(contact) is not int or contact < 0):
                raise ValueError("contact_frame must be a nonnegative integer or null")
            hitter_side = row.get("hitter_side")
            if hitter_side not in (None, "near", "far"):
                raise ValueError("hitter_side must be near, far, or null")
            clips.append(Clip(clip_id, path.parent / media, group, label, **metadata,
                              contact_frame=contact, hitter_side=hitter_side))
            ids.add(clip_id)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    if not clips:
        raise ValueError(f"{path}: manifest is empty")
    return clips


def digest_file(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read_reviews(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object keyed by clip ID")
    for clip_id, review in data.items():
        if not isinstance(review, dict) or review.get("label") not in (*LABELS, "skip"):
            raise ValueError(f"{path}: invalid review for {clip_id!r}")
    return data


def reviewed_manifest(path, reviews_path=None):
    clips = read_manifest(path)
    if reviews_path is None:
        return clips
    reviews = read_reviews(reviews_path)
    unknown = reviews.keys() - {clip.clip_id for clip in clips}
    if unknown:
        raise ValueError(f"{reviews_path}: review for {min(unknown)!r} is absent from {path}")
    return [replace(clip, label=reviews[clip.clip_id]["label"]) if clip.clip_id in reviews else clip
            for clip in clips]


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        pending = Path(handle.name)
    try:
        write(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_write(path, lambda temp: temp.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
