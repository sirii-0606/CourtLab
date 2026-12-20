"""Video slicing, cutlist & folder ingestion, and player-disjoint manifest splitting for PitchLab."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import re
from typing import Any, Literal

import cv2

from .ingest import ingest_action, probe_video
from .schemas import ActionRecord, CameraView, ReviewStatus, TemporalEvent, Visibility
from .splits import assert_player_disjoint_splits, assign_player_disjoint_splits
from .storage import atomic_write, read_actions, read_jsonl, write_actions


MIN_CLIP_FRAMES = 6
_VIEW_SUFFIX_RE = re.compile(r"^(?P<stem>.+?)_(?P<view>front|side)$", re.IGNORECASE)


def resolve_manifest_base_dir(manifest_path: str | Path, explicit: Path | None = None) -> Path:
    """Resolve the base directory against which relative camera paths in a manifest are interpreted."""
    if explicit is not None:
        return explicit.resolve()
    manifest = Path(manifest_path)
    if manifest.parent.name == "manifests":
        return manifest.parent.parent.resolve()
    return manifest.parent.resolve()


def _relative_video_path(video_path: Path, base_dir: Path) -> str:
    """Return a clean POSIX relative path from base_dir to video_path whenever possible."""
    resolved_video = video_path.resolve()
    resolved_base = base_dir.resolve()
    if resolved_video.is_relative_to(resolved_base):
        return resolved_video.relative_to(resolved_base).as_posix()
    try:
        return Path(os.path.relpath(resolved_video, resolved_base)).as_posix()
    except ValueError:
        return str(resolved_video)


def _rewrite_camera_paths_for_base(
    action: ActionRecord,
    *,
    src_base: Path,
    dst_base: Path,
) -> ActionRecord:
    """Adjust relative camera paths if a manifest is written under a different base directory."""
    if src_base.resolve() == dst_base.resolve():
        return action
    updated_cameras = {}
    for view, asset in action.cameras.items():
        candidate = Path(asset.path)
        if candidate.is_absolute():
            updated_cameras[view] = asset
            continue
        resolved = (src_base / candidate).resolve()
        if resolved.is_file():
            updated_cameras[view] = asset.model_copy(
                update={"path": _relative_video_path(resolved, dst_base)}
            )
        else:
            updated_cameras[view] = asset
    return action.model_copy(update={"cameras": updated_cameras})


def slice_video_clip(
    source_video: str | Path,
    output_video: str | Path,
    start_sec: float,
    end_sec: float,
) -> dict[str, Any]:
    """Cut a sub-clip from source_video using OpenCV + atomic_write, preserving FPS and dimensions."""
    source_path = Path(source_video)
    output_path = Path(output_video)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source video does not exist: {source_path}")

    start_val = float(start_sec)
    end_val = float(end_sec)
    if not (math.isfinite(start_val) and math.isfinite(end_val)):
        raise ValueError(f"start_sec ({start_sec!r}) and end_sec ({end_sec!r}) must be finite numbers")
    if start_val < 0.0:
        raise ValueError(f"start_sec must be >= 0 (got {start_val})")
    if start_val >= end_val:
        raise ValueError(f"start_sec ({start_val}) must be strictly less than end_sec ({end_val})")

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open source video: {source_path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"Source video {source_path} lacks valid FPS metadata ({fps!r})")

        start_frame = int(round(start_val * fps))
        end_frame = int(round(end_val * fps))
        if total_frames > 0:
            if start_frame >= total_frames:
                raise ValueError(
                    f"start_sec ({start_val}s, frame {start_frame}) exceeds source video length "
                    f"({total_frames} frames at {fps:g} fps)"
                )
            end_frame = min(end_frame, total_frames)

        target_frames = end_frame - start_frame
        if target_frames < MIN_CLIP_FRAMES:
            raise ValueError(
                f"Requested clip [{start_val}s, {end_val}s] yields {target_frames} frames; "
                f"at least {MIN_CLIP_FRAMES} frames are required"
            )

        if start_frame > 300:
            capture.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
        else:
            for _ in range(start_frame):
                if not capture.grab():
                    break

        frames: list[Any] = []
        for _ in range(target_frames):
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames.append(frame)

        if len(frames) < MIN_CLIP_FRAMES:
            raise ValueError(
                f"Decoded only {len(frames)} frames in [{start_val}s, {end_val}s] from {source_path}; "
                f"at least {MIN_CLIP_FRAMES} frames are required"
            )

        frame_h, frame_w = int(frames[0].shape[0]), int(frames[0].shape[1])
        out_w = width if width > 0 else frame_w
        out_h = height if height > 0 else frame_h

        def _write_mp4(temp_path: Path) -> None:
            writer = cv2.VideoWriter(
                str(temp_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (out_w, out_h),
            )
            if not writer.isOpened():
                raise OSError(f"OpenCV VideoWriter failed to open {temp_path}")
            try:
                for img in frames:
                    if img.shape[1] != out_w or img.shape[0] != out_h:
                        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    writer.write(img)
            finally:
                writer.release()

        atomic_write(output_path, _write_mp4)
    finally:
        capture.release()

    meta = probe_video(output_path)
    return {
        "source_video": str(source_path.resolve()),
        "output_video": str(output_path.resolve()),
        "start_sec": round(start_val, 3),
        "end_sec": round(end_val, 3),
        **meta,
    }


def _read_cutlist_rows(cutlist_path: Path) -> list[dict[str, Any]]:
    if not cutlist_path.is_file():
        raise FileNotFoundError(f"Cutlist file does not exist: {cutlist_path}")
    suffix = cutlist_path.suffix.lower()
    if suffix == ".csv":
        with cutlist_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"CSV cutlist {cutlist_path} has no header row")
            rows = [
                {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k is not None}
                for row in reader
                if any(str(v or "").strip() for v in row.values())
            ]
    elif suffix in (".jsonl", ".ndjson"):
        rows = read_jsonl(cutlist_path)
    else:
        raise ValueError(f"Unsupported cutlist format {suffix!r}; expected .csv or .jsonl")

    if not rows:
        raise ValueError(f"Cutlist {cutlist_path} contains no rows")
    return rows


def _optional_str(row: dict[str, Any], key: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _optional_float(row: dict[str, Any], key: str) -> float | None:
    text = _optional_str(row, key)
    if text is None:
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Field {key!r} must be a finite number (got {text!r})")
    return value


def _compute_contact_ms(contact_sec: float | None, start_sec: float, end_sec: float) -> float | None:
    """Convert a cutlist contact_sec (source-video timebase or clip-relative fallback) to clip ms."""
    if contact_sec is None:
        return None
    clip_duration = end_sec - start_sec
    if start_sec <= contact_sec <= end_sec:
        return round((contact_sec - start_sec) * 1000.0, 2)
    if 0.0 <= contact_sec <= clip_duration:
        return round(contact_sec * 1000.0, 2)
    raise ValueError(
        f"contact_sec ({contact_sec}) falls outside clip window [{start_sec}, {end_sec}] "
        f"(and clip duration 0..{clip_duration:.3f}s)"
    )


def _format_source_notes(source_url: str | None, license_note: str | None, existing: str = "") -> str:
    parts = [p.strip() for p in existing.split(";") if p.strip()]
    if source_url:
        token = f"source_url={source_url}"
        if token not in parts:
            parts.append(token)
    if license_note:
        token = f"license_note={license_note}"
        if token not in parts:
            parts.append(token)
    return "; ".join(parts)


def _resolve_source_video(raw_path: str, cutlist_dir: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    rel_to_cutlist = cutlist_dir / candidate
    if rel_to_cutlist.is_file():
        return rel_to_cutlist
    return candidate


def _load_existing_actions(manifest_path: Path) -> list[ActionRecord]:
    if not manifest_path.is_file():
        return []
    text = manifest_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    return read_actions(manifest_path)


def import_cutlist(
    cutlist_path: str | Path,
    output_dir: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Slice clips from a CSV/JSONL cutlist, merge front+side views per action_id, and update manifest."""
    cutlist = Path(cutlist_path)
    out_root = Path(output_dir).resolve()
    manifest = Path(manifest_path)
    manifest_base = resolve_manifest_base_dir(manifest)
    rows = _read_cutlist_rows(cutlist)

    required_fields = (
        "action_id",
        "player_id",
        "session_id",
        "camera_view",
        "source_video",
        "start_sec",
        "end_sec",
    )

    grouped: dict[str, dict[str, Any]] = {}
    action_order: list[str] = []

    for row_idx, row in enumerate(rows, 1):
        missing = [field for field in required_fields if _optional_str(row, field) is None]
        if missing:
            raise ValueError(f"{cutlist}:row {row_idx}: missing required field(s): {', '.join(missing)}")

        action_id = str(row["action_id"]).strip()
        player_id = str(row["player_id"]).strip()
        session_id = str(row["session_id"]).strip()
        view_raw = str(row["camera_view"]).strip().lower()
        if view_raw not in ("front", "side"):
            raise ValueError(f"{cutlist}:row {row_idx}: camera_view must be 'front' or 'side' (got {view_raw!r})")
        view: Literal["front", "side"] = view_raw  # type: ignore[assignment]

        source_raw = str(row["source_video"]).strip()
        source_path = _resolve_source_video(source_raw, cutlist.parent)
        start_sec = float(str(row["start_sec"]).strip())
        end_sec = float(str(row["end_sec"]).strip())
        contact_sec = _optional_float(row, "contact_sec")
        contact_ms = _compute_contact_ms(contact_sec, start_sec, end_sec)
        offset_ms = _optional_float(row, "offset_ms")
        shot_type = _optional_str(row, "shot_type")
        handedness = _optional_str(row, "handedness")
        skill_band = _optional_str(row, "skill_band")
        source_url = _optional_str(row, "source_url")
        license_note = _optional_str(row, "license_note")

        if action_id not in grouped:
            grouped[action_id] = {
                "action_id": action_id,
                "player_id": player_id,
                "session_id": session_id,
                "views": {},
                "contact_ms": None,
                "offset_ms": None,
                "shot_type": None,
                "handedness": None,
                "skill_band": None,
                "source_url": None,
                "license_note": None,
            }
            action_order.append(action_id)
        else:
            entry = grouped[action_id]
            if entry["player_id"] != player_id or entry["session_id"] != session_id:
                raise ValueError(
                    f"{cutlist}:row {row_idx}: conflicting player_id/session_id for action_id={action_id!r}"
                )
            if view in entry["views"]:
                raise ValueError(
                    f"{cutlist}:row {row_idx}: duplicate camera_view={view!r} for action_id={action_id!r}"
                )

        entry = grouped[action_id]
        entry["views"][view] = {
            "source_video": source_path,
            "start_sec": start_sec,
            "end_sec": end_sec,
        }
        if contact_ms is not None and entry["contact_ms"] is None:
            entry["contact_ms"] = contact_ms
        if offset_ms is not None:
            entry["offset_ms"] = offset_ms
        if shot_type is not None:
            entry["shot_type"] = shot_type
        if handedness is not None:
            entry["handedness"] = handedness
        if skill_band is not None:
            entry["skill_band"] = skill_band
        if source_url is not None:
            entry["source_url"] = source_url
        if license_note is not None:
            entry["license_note"] = license_note

    existing_actions = _load_existing_actions(manifest)
    by_id: dict[str, ActionRecord] = {a.action_id: a for a in existing_actions}
    ordered_ids: list[str] = [a.action_id for a in existing_actions]

    created_count = 0
    updated_count = 0
    imported_records: list[ActionRecord] = []

    for action_id in action_order:
        entry = grouped[action_id]
        player_id = entry["player_id"]
        session_id = entry["session_id"]
        clip_dir = out_root / "raw" / player_id / session_id / action_id

        sliced_paths: dict[str, Path] = {}
        for view, spec in entry["views"].items():
            dest_path = clip_dir / f"{view}.mp4"
            slice_video_clip(
                spec["source_video"],
                dest_path,
                spec["start_sec"],
                spec["end_sec"],
            )
            sliced_paths[view] = dest_path

        is_dual = "front" in sliced_paths and "side" in sliced_paths
        record = ingest_action(
            action_id=action_id,
            player_id=player_id,
            session_id=session_id,
            front_video=sliced_paths.get("front"),
            side_video=sliced_paths.get("side"),
            handedness=entry["handedness"] or "right",
            skill_band=entry["skill_band"] or "intermediate",
            offset_ms=entry["offset_ms"] if entry["offset_ms"] is not None else 0.0,
            uncertainty_ms=4.0,
            sync_method="cutlist" if is_dual else "single_view",
            shot_type=entry["shot_type"] or "other",
            contact_ms=entry["contact_ms"],
            base_dir=manifest_base,
        )

        # Ensure every camera path is stored as a relative POSIX path from manifest_base
        rel_cameras = {
            view: asset.model_copy(update={"path": _relative_video_path(sliced_paths[view], manifest_base)})
            for view, asset in record.cameras.items()
        }
        notes = _format_source_notes(entry["source_url"], entry["license_note"])
        record = record.model_copy(
            update={
                "cameras": rel_cameras,
                "review_status": ReviewStatus.PENDING,
                "notes": notes,
            }
        )

        if action_id in by_id:
            prev = by_id[action_id]
            merged_cameras = dict(prev.cameras)
            merged_cameras.update(record.cameras)
            merged_events = dict(prev.events)
            if "bat_ball_contact" in record.events:
                merged_events["bat_ball_contact"] = record.events["bat_ball_contact"]
            merged_sync = prev.synchronization
            if entry["offset_ms"] is not None:
                merged_sync = merged_sync.model_copy(update={"offset_ms": float(entry["offset_ms"])})
            if len(merged_cameras) == 2 and merged_sync.method == "single_view":
                merged_sync = merged_sync.model_copy(update={"method": "cutlist"})
            merged_labels = prev.labels
            if entry["shot_type"] is not None:
                merged_labels = merged_labels.model_copy(update={"shot_type": entry["shot_type"]})
            merged_player = prev.player.model_copy(
                update={
                    "handedness": record.player.handedness if entry["handedness"] else prev.player.handedness,
                    "skill_band": record.player.skill_band if entry["skill_band"] else prev.player.skill_band,
                }
            )
            merged_notes = _format_source_notes(entry["source_url"], entry["license_note"], prev.notes)
            merged_record = prev.model_copy(
                update={
                    "player": merged_player,
                    "cameras": merged_cameras,
                    "synchronization": merged_sync,
                    "events": merged_events,
                    "labels": merged_labels,
                    "notes": merged_notes,
                }
            )
            by_id[action_id] = merged_record
            imported_records.append(merged_record)
            updated_count += 1
        else:
            by_id[action_id] = record
            ordered_ids.append(action_id)
            imported_records.append(record)
            created_count += 1

    final_actions = [by_id[aid] for aid in ordered_ids]
    write_actions(manifest, final_actions)

    return {
        "cutlist": str(cutlist.resolve()),
        "output_dir": str(out_root),
        "manifest": str(manifest.resolve()),
        "imported_actions": len(imported_records),
        "created_actions": created_count,
        "updated_actions": updated_count,
        "total_actions": len(final_actions),
        "paired_actions": sum(1 for a in imported_records if "front" in a.cameras and "side" in a.cameras),
        "single_view_actions": sum(1 for a in imported_records if len(a.cameras) == 1),
        "action_ids": [a.action_id for a in imported_records],
    }


def _sanitize_action_id(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return cleaned or "ACTION"


def import_video_folder(
    folder: str | Path,
    output_manifest: str | Path,
    player_id: str,
    session_id: str,
    default_view: str = "side",
    *,
    handedness: str = "right",
    skill_band: str = "intermediate",
    shot_type: str = "other",
) -> dict[str, Any]:
    """Scan a directory of already-trimmed MP4 clips, pair *_front/*_side clips, and write a manifest."""
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Video folder does not exist: {folder_path}")

    view_default = default_view.strip().lower()
    if view_default not in ("front", "side"):
        raise ValueError(f"default_view must be 'front' or 'side' (got {default_view!r})")

    mp4_files = sorted(
        (p for p in folder_path.rglob("*") if p.is_file() and p.suffix.lower() == ".mp4"),
        key=lambda p: p.relative_to(folder_path).as_posix().lower(),
    )
    if not mp4_files:
        raise ValueError(f"No MP4 files found under {folder_path}")

    manifest = Path(output_manifest)
    manifest_base = resolve_manifest_base_dir(manifest)

    # Group paired *_front.mp4 + *_side.mp4 clips within the same relative subdirectory
    groups: dict[tuple[str, str, str], dict[str, Path]] = {}
    group_order: list[tuple[str, str, str]] = []

    for mp4 in mp4_files:
        rel_parent = mp4.parent.relative_to(folder_path).as_posix()
        match = _VIEW_SUFFIX_RE.match(mp4.stem)
        if match:
            base_stem = match.group("stem")
            view_name = match.group("view").lower()
            key = (rel_parent, base_stem, "paired")
        else:
            base_stem = mp4.stem
            view_name = view_default
            key = (rel_parent, base_stem, "standalone")

        if key not in groups:
            groups[key] = {}
            group_order.append(key)
        groups[key][view_name] = mp4

    used_ids: set[str] = set()
    actions: list[ActionRecord] = []

    for key in group_order:
        rel_parent, base_stem, _kind = key
        views = groups[key]
        raw_id = base_stem if rel_parent in ("", ".") else f"{rel_parent.replace('/', '_')}_{base_stem}"
        action_id = _sanitize_action_id(raw_id)
        if action_id in used_ids:
            suffix = 2
            while f"{action_id}_{suffix}" in used_ids:
                suffix += 1
            action_id = f"{action_id}_{suffix}"
        used_ids.add(action_id)

        is_dual = "front" in views and "side" in views
        record = ingest_action(
            action_id=action_id,
            player_id=player_id,
            session_id=session_id,
            front_video=views.get("front"),
            side_video=views.get("side"),
            handedness=handedness,
            skill_band=skill_band,
            offset_ms=0.0,
            uncertainty_ms=4.0,
            sync_method="folder_pair" if is_dual else "single_view",
            shot_type=shot_type,
            contact_ms=None,
            base_dir=manifest_base,
        )
        rel_cameras = {
            v_name: asset.model_copy(update={"path": _relative_video_path(views[v_name], manifest_base)})
            for v_name, asset in record.cameras.items()
        }
        actions.append(
            record.model_copy(
                update={
                    "cameras": rel_cameras,
                    "review_status": ReviewStatus.PENDING,
                }
            )
        )

    write_actions(manifest, actions)
    return {
        "folder": str(folder_path.resolve()),
        "manifest": str(manifest.resolve()),
        "total_actions": len(actions),
        "paired_actions": sum(1 for a in actions if "front" in a.cameras and "side" in a.cameras),
        "single_view_actions": sum(1 for a in actions if len(a.cameras) == 1),
        "action_ids": [a.action_id for a in actions],
    }


def split_reviewed_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Filter approved/usable actions and write player-disjoint train/validation/test JSONL manifests."""
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
        raise ValueError(
            f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}; "
            "each must be in (0, 1) and train_ratio + val_ratio < 1.0"
        )

    manifest = Path(manifest_path)
    out_dir = Path(output_dir).resolve()
    actions = read_actions(manifest)

    usable: list[ActionRecord] = []
    excluded_unreviewed = 0
    excluded_withdrawn = 0
    excluded_missing_contact = 0

    for action in actions:
        if action.review_status not in (ReviewStatus.APPROVED, ReviewStatus.ADJUDICATED):
            excluded_unreviewed += 1
            continue
        if action.player.consent_status == "withdrawn":
            excluded_withdrawn += 1
            continue
        if action.contact_time_ms() is None:
            excluded_missing_contact += 1
            continue
        usable.append(action)

    if not usable:
        raise ValueError(
            f"No approved/usable actions found in {manifest} "
            f"(excluded: unreviewed_or_rejected={excluded_unreviewed}, "
            f"withdrawn_consent={excluded_withdrawn}, missing_contact={excluded_missing_contact})"
        )

    train, val, test = assign_player_disjoint_splits(
        usable,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    split_stats = assert_player_disjoint_splits({"train": train, "validation": val, "test": test})

    src_base = resolve_manifest_base_dir(manifest)
    dst_base = out_dir.parent.resolve() if out_dir.name == "manifests" else out_dir

    train = [_rewrite_camera_paths_for_base(a, src_base=src_base, dst_base=dst_base) for a in train]
    val = [_rewrite_camera_paths_for_base(a, src_base=src_base, dst_base=dst_base) for a in val]
    test = [_rewrite_camera_paths_for_base(a, src_base=src_base, dst_base=dst_base) for a in test]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = write_actions(out_dir / "train.jsonl", train)
    val_path = write_actions(out_dir / "validation.jsonl", val)
    test_path = write_actions(out_dir / "test.jsonl", test)

    return {
        "manifest": str(manifest.resolve()),
        "output_dir": str(out_dir),
        "total_input": len(actions),
        "usable_actions": len(usable),
        "excluded": {
            "unreviewed_or_rejected": excluded_unreviewed,
            "withdrawn_consent": excluded_withdrawn,
            "missing_contact": excluded_missing_contact,
        },
        "split_stats": split_stats,
        "manifests": {
            "train": str(train_path),
            "validation": str(val_path),
            "test": str(test_path),
        },
    }
