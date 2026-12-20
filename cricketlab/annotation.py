"""Coach rubric loading, inter-rater kappa agreement, CVAT I/O, and versioned review audit."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import numpy as np
from sklearn.metrics import cohen_kappa_score
import yaml

from .schemas import (
    ActionLabels,
    ActionRecord,
    ContactLabel,
    DeliveryContext,
    EVENT_NAMES,
    OutcomeLabel,
    ReviewAudit,
    ReviewStatus,
    SyncRecord,
    TECHNIQUE_ATTRIBUTES,
    TechniqueAssessment,
    TemporalEvent,
    Visibility,
)
from .storage import (
    append_review_audit,
    read_actions,
    read_json,
    read_review_audits,
    write_actions,
    write_json,
)


DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parents[1] / "configs" / "rubric_v1.yaml"
CVAT_TRACK_LABELS = ("batter", "bat", "ball")
_TECHNIQUE_MAP: dict[str, int | str] = {
    "0": 0,
    "poor": 0,
    "1": 1,
    "acceptable": 1,
    "2": 2,
    "good": 2,
    "unknown": "unknown",
    "": "unknown",
}


def load_rubric(path: str | Path = DEFAULT_RUBRIC_PATH) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _normalize_technique_score(value: Any) -> int | str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        raise ValueError(f"Invalid technique score: {value!r}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in (0, 1, 2):
            return iv
        raise ValueError(f"Technique score must be 0, 1, 2, or 'unknown'; got {value!r}")
    key = str(value).strip().lower()
    if key in _TECHNIQUE_MAP:
        return _TECHNIQUE_MAP[key]
    raise ValueError(f"Technique score must be 0, 1, 2, or 'unknown'; got {value!r}")


def _extract_bbox_xyxy(item: dict[str, Any]) -> list[float] | None:
    if "bbox_xyxy" in item and isinstance(item["bbox_xyxy"], (list, tuple)) and len(item["bbox_xyxy"]) == 4:
        return [round(float(v), 2) for v in item["bbox_xyxy"]]
    if all(k in item for k in ("xtl", "ytl", "xbr", "ybr")):
        return [
            round(float(item["xtl"]), 2),
            round(float(item["ytl"]), 2),
            round(float(item["xbr"]), 2),
            round(float(item["ybr"]), 2),
        ]
    if "points" in item and isinstance(item["points"], (list, tuple)):
        pts = item["points"]
        if len(pts) == 4 and all(isinstance(v, (int, float)) for v in pts):
            return [round(float(v), 2) for v in pts]
        if len(pts) == 2 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in pts):
            return [round(float(pts[0][0]), 2), round(float(pts[0][1]), 2), round(float(pts[1][0]), 2), round(float(pts[1][1]), 2)]
    if "bbox" in item and isinstance(item["bbox"], (list, tuple)) and len(item["bbox"]) == 4:
        x, y, w, h = [float(v) for v in item["bbox"]]
        return [round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2)]
    return None


def inter_rater_agreement(
    reviewer_a: Sequence[int | str],
    reviewer_b: Sequence[int | str],
    *,
    ordinal: bool = True,
) -> dict[str, float | int | None]:
    """Compute weighted Cohen's kappa (ordinal technique) or unweighted kappa (categorical)."""
    if len(reviewer_a) != len(reviewer_b):
        raise ValueError("Reviewer label sequences must have equal length")
    paired = [
        (a, b)
        for a, b in zip(reviewer_a, reviewer_b, strict=True)
        if a != "unknown" and b != "unknown" and a is not None and b is not None
    ]
    if not paired:
        return {"pairs": 0, "exact_agreement": None, "kappa": None}
    xs = [pair[0] for pair in paired]
    ys = [pair[1] for pair in paired]
    exact = float(np.mean([a == b for a, b in paired]))
    if len(set(xs) | set(ys)) < 2:
        kappa = 1.0 if exact == 1.0 else 0.0
    else:
        kappa = float(cohen_kappa_score(xs, ys, weights="quadratic" if ordinal else None))
    return {"pairs": len(paired), "exact_agreement": round(exact, 4), "kappa": round(kappa, 4)}


def record_coach_review(
    audit_path: str | Path,
    *,
    action_id: str,
    reviewer_id: str,
    updated_labels: dict[str, Any],
    original_labels: dict[str, Any] | None = None,
    rationale: str = "",
    status: ReviewStatus = ReviewStatus.APPROVED,
    annotation_version: str = "1.0",
) -> ReviewAudit:
    """Persist a versioned coach correction or adjudication without auto-retraining models."""
    original = original_labels or {}
    disagreement = bool(original) and any(
        original.get(key) != updated_labels.get(key) for key in updated_labels
    )
    entry = ReviewAudit(
        audit_id=f"AUD_{uuid4().hex[:10].upper()}",
        action_id=action_id,
        reviewer_id=reviewer_id,
        status=ReviewStatus.ADJUDICATED if disagreement else status,
        annotation_version=annotation_version,
        original_labels=original,
        updated_labels=updated_labels,
        disagreement=disagreement,
        rationale=rationale,
    )
    append_review_audit(audit_path, entry)
    return entry


def export_cvat_tasks(actions: Sequence[ActionRecord], output_path: str | Path) -> Path:
    """Export action metadata and nullable event placeholders in CVAT-friendly JSON format."""
    tasks = []
    for action in actions:
        tasks.append(
            {
                "action_id": action.action_id,
                "player_id": action.player.player_id,
                "session_id": action.session_id,
                "rubric_version": action.rubric_version,
                "cameras": {
                    view: {
                        "video_id": asset.video_id,
                        "path": asset.path,
                        "fps": asset.fps,
                        "frame_count": asset.frame_count,
                    }
                    for view, asset in action.cameras.items()
                },
                "synchronization": action.synchronization.model_dump(mode="json"),
                "labels_schema": list(CVAT_TRACK_LABELS),
                "events": {k: v.model_dump(mode="json") for k, v in action.events.items()},
            }
        )
    return write_json(output_path, {"format": "cricketlab_cvat_v1", "tasks": tasks})


def import_cvat_annotations(cvat_json_path: str | Path) -> dict[str, dict[str, Any]]:
    """Parse exported/annotated CVAT JSON (batter/bat/ball tracks & event timestamps) per action."""
    raw = read_json(cvat_json_path)
    if isinstance(raw, list):
        task_items = raw
    elif isinstance(raw, dict):
        if isinstance(raw.get("tasks"), list):
            task_items = raw["tasks"]
        elif isinstance(raw.get("items"), list):
            task_items = raw["items"]
        elif "action_id" in raw:
            task_items = [raw]
        else:
            raise ValueError(f"{cvat_json_path}: expected 'tasks', 'items', or 'action_id' in CVAT JSON")
    else:
        raise ValueError(f"{cvat_json_path}: CVAT JSON root must be an object or list")

    parsed: dict[str, dict[str, Any]] = {}
    for idx, task in enumerate(task_items):
        if not isinstance(task, dict):
            raise ValueError(f"{cvat_json_path}: task entry #{idx} must be an object")
        action_id = str(task.get("action_id") or task.get("id") or "").strip()
        if not action_id:
            raise ValueError(f"{cvat_json_path}: task entry #{idx} missing 'action_id'")

        cameras = task.get("cameras") if isinstance(task.get("cameras"), dict) else {}
        default_fps = 30.0
        for preferred_view in ("side", "front"):
            cam_info = cameras.get(preferred_view)
            if isinstance(cam_info, dict) and cam_info.get("fps"):
                default_fps = float(cam_info["fps"])
                break

        tracks: dict[str, list[dict[str, Any]]] = {label: [] for label in CVAT_TRACK_LABELS}

        def _append_box(
            label_raw: Any,
            box_obj: dict[str, Any],
            *,
            track_id: Any = None,
            default_view: str | None = None,
        ) -> None:
            label = str(label_raw or "").strip().lower()
            if label not in tracks:
                return
            bbox = _extract_bbox_xyxy(box_obj)
            if bbox is None:
                return
            frame_val = box_obj.get("frame", box_obj.get("frame_index"))
            frame_idx = int(frame_val) if frame_val is not None else 0
            view = box_obj.get("view") or box_obj.get("camera_view") or default_view
            if view is not None:
                view = str(view).strip().lower()
            ts_raw = box_obj.get("timestamp_ms")
            ts_ms = round(float(ts_raw), 2) if ts_raw is not None else round((frame_idx / default_fps) * 1000.0, 2)
            tracks[label].append(
                {
                    "frame": frame_idx,
                    "timestamp_ms": ts_ms,
                    "view": view,
                    "track_id": box_obj.get("track_id", track_id),
                    "bbox_xyxy": bbox,
                    "occluded": bool(box_obj.get("occluded", False)),
                    "outside": bool(box_obj.get("outside", False)),
                }
            )

        # 1. Track lists: [{"id": 1, "label": "bat", "view": "side", "shapes": [...]}]
        for track in task.get("tracks") or []:
            if not isinstance(track, dict):
                continue
            t_label = track.get("label")
            t_id = track.get("id", track.get("track_id"))
            t_view = track.get("view") or track.get("camera_view")
            shapes = track.get("shapes") or track.get("boxes") or []
            if shapes:
                for shape in shapes:
                    if isinstance(shape, dict):
                        _append_box(shape.get("label", t_label), shape, track_id=t_id, default_view=t_view)
            else:
                _append_box(t_label, track, track_id=t_id, default_view=t_view)

        # 2. Flat shapes/boxes/annotations lists
        for container_key in ("shapes", "boxes", "annotations"):
            for box in task.get(container_key) or []:
                if isinstance(box, dict):
                    _append_box(box.get("label"), box, track_id=box.get("track_id"))

        # Sort detections per label chronologically by frame
        for label in tracks:
            tracks[label].sort(key=lambda row: (row["frame"], row.get("view") or ""))

        # 3. Nullable temporal event timestamps
        events: dict[str, dict[str, Any]] = {}
        raw_events = task.get("events")
        if isinstance(raw_events, dict):
            for event_name, ev_val in raw_events.items():
                if event_name not in EVENT_NAMES:
                    continue
                if ev_val is None:
                    events[event_name] = TemporalEvent(event_name=event_name, timestamp_ms=None, frame_index=None).model_dump(mode="json")
                elif isinstance(ev_val, (int, float)):
                    ts = float(ev_val)
                    frame_idx = int(round((ts / 1000.0) * default_fps))
                    events[event_name] = TemporalEvent(
                        event_name=event_name,
                        timestamp_ms=round(ts, 2),
                        frame_index=frame_idx,
                    ).model_dump(mode="json")
                elif isinstance(ev_val, dict):
                    ts_val = ev_val.get("timestamp_ms")
                    frame_val = ev_val.get("frame_index", ev_val.get("frame"))
                    if ts_val is None and frame_val is not None:
                        ts_val = round((int(frame_val) / default_fps) * 1000.0, 2)
                    if frame_val is None and ts_val is not None:
                        frame_val = int(round((float(ts_val) / 1000.0) * default_fps))
                    ev_model = TemporalEvent(
                        event_name=event_name,
                        timestamp_ms=round(float(ts_val), 2) if ts_val is not None else None,
                        frame_index=int(frame_val) if frame_val is not None else None,
                        uncertainty_ms=float(ev_val.get("uncertainty_ms", 8.0)),
                        visibility=Visibility(ev_val.get("visibility", Visibility.VISIBLE.value)),
                        annotator_id=str(ev_val.get("annotator_id") or "cvat_import"),
                        review_status=ReviewStatus(ev_val.get("review_status", ReviewStatus.PENDING.value)),
                    )
                    events[event_name] = ev_model.model_dump(mode="json")

        update: dict[str, Any] = {
            "action_id": action_id,
            "events": events,
            "tracks": tracks,
            "box_counts": {label: len(rows) for label, rows in tracks.items()},
        }
        if isinstance(task.get("labels"), dict):
            update["labels"] = dict(task["labels"])
        if isinstance(task.get("delivery"), dict):
            update["delivery"] = dict(task["delivery"])
        parsed[action_id] = update

    return parsed


def _action_label_snapshot(action: ActionRecord) -> dict[str, Any]:
    return {
        "technique_overall": action.labels.technique.overall,
        "technique_attributes": dict(action.labels.technique.attributes),
        "contact_class": action.labels.contact.contact_class,
        "shot_type": action.labels.shot_type,
        "outcome_class": action.labels.outcome.outcome_class,
        "contact_ms": action.contact_time_ms(),
        "earliest_contact_ms": action.earliest_contact_time_ms(),
        "contact_interval_ms": list(action.contact_interval_ms()) if action.contact_interval_ms() is not None else None,
        "delivery": {
            "line": action.delivery.line,
            "length": action.delivery.length,
            "pace_category": action.delivery.pace_category,
        },
        "review_status": action.review_status.value,
    }


def redact_action_for_blind_review(action: ActionRecord) -> dict[str, Any]:
    """Return an action payload stripped of prior grades, rationales, and match score/runs for blinded review."""
    data = action.model_dump(mode="json")
    data["labels"] = {
        "technique": {
            "overall": "unknown",
            "attributes": {k: "unknown" for k in TECHNIQUE_ATTRIBUTES},
            "rubric_version": action.rubric_version,
            "coach_id": "",
            "confidence": 0.85,
            "rationale": "",
        },
        "contact": {
            "contact_class": "unknown",
            "evidence_source": "dual_camera_video",
            "timestamp_interval_ms": None,
        },
        "outcome": {
            "outcome_class": "other_unknown",
            "runs": None,
            "wicket": None,
            "scorer_verified": False,
        },
        "shot_type": "other",
    }
    data["events"] = {}
    data["notes"] = ""
    return data


def _primary_fps(action: ActionRecord) -> float:
    for view in ("side", "front"):
        if view in action.cameras:
            return float(action.cameras[view].fps)
    return 30.0


def load_annotation_queue(manifest_path: str | Path) -> dict[str, Any]:
    """Load an ActionRecord manifest into an annotation queue with progress counts."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotation manifest not found: {path}")
    text = path.read_text(encoding="utf-8-sig").strip()
    actions = read_actions(path) if text else []

    items: list[dict[str, Any]] = []
    counts = {
        "total": len(actions),
        "approved": 0,
        "pending": 0,
        "unreviewed": 0,
        "adjudicated": 0,
        "rejected": 0,
    }
    for action in actions:
        status = action.review_status
        is_unreviewed = (
            action.labels.technique.overall == "unknown"
            and action.labels.contact.contact_class == "unknown"
        )
        if status == ReviewStatus.APPROVED:
            counts["approved"] += 1
        elif status == ReviewStatus.ADJUDICATED:
            counts["approved"] += 1
            counts["adjudicated"] += 1
        elif status == ReviewStatus.PENDING:
            counts["pending"] += 1
        elif status == ReviewStatus.REJECTED:
            counts["rejected"] += 1
        if is_unreviewed:
            counts["unreviewed"] += 1

        events_marked = sum(1 for ev in action.events.values() if ev.timestamp_ms is not None)
        items.append(
            {
                "action_id": action.action_id,
                "player_id": action.player.player_id,
                "session_id": action.session_id,
                "split": action.split,
                "handedness": action.player.handedness.value,
                "review_status": status.value,
                "unreviewed": is_unreviewed,
                "coach_id": action.labels.technique.coach_id,
                "has_front": "front" in action.cameras,
                "has_side": "side" in action.cameras,
                "cameras": {
                    "front": "front" in action.cameras,
                    "side": "side" in action.cameras,
                },
                "contact_ms": action.contact_time_ms(),
                "earliest_contact_ms": action.earliest_contact_time_ms(),
                "contact_interval_ms": list(action.contact_interval_ms()) if action.contact_interval_ms() is not None else None,
                "events_marked": events_marked,
                "labels": {
                    "technique_overall": action.labels.technique.overall,
                    "contact_class": action.labels.contact.contact_class,
                    "shot_type": action.labels.shot_type,
                    "outcome_class": action.labels.outcome.outcome_class,
                    "rationale": action.labels.technique.rationale,
                },
                "delivery": {
                    "line": action.delivery.line,
                    "length": action.delivery.length,
                    "pace_category": action.delivery.pace_category,
                },
            }
        )

    return {
        "manifest_path": str(path),
        "counts": counts,
        "items": items,
    }


def save_action_annotation(
    manifest_path: str | Path,
    audit_path: str | Path,
    action_id: str,
    payload: dict[str, Any],
    *,
    blind_mode: bool = False,
) -> tuple[ActionRecord, ReviewAudit]:
    """Update an ActionRecord's events, delivery, labels, and review_status atomically and log a ReviewAudit.

    When `blind_mode=True` (or `payload.get("blind_mode")` is truthy), the reviewer's independent
    assessment is validated and appended to `audit_path` WITHOUT overwriting the shared manifest,
    preserving blind independence across multiple reviewers.
    """
    is_blind = bool(blind_mode or payload.get("blind_mode"))
    path = Path(manifest_path)
    actions = read_actions(path)
    target_idx = next((idx for idx, act in enumerate(actions) if act.action_id == action_id), None)
    if target_idx is None:
        raise KeyError(f"Action {action_id!r} not found in manifest {path}")

    existing = actions[target_idx]
    original_snapshot = _action_label_snapshot(existing)
    reviewer_id = str(payload.get("reviewer_id") or existing.labels.technique.coach_id or "coach_01").strip() or "coach_01"

    raw_status = payload.get("review_status")
    target_status = ReviewStatus(raw_status) if raw_status is not None else ReviewStatus.APPROVED
    fps = _primary_fps(existing)

    # 1. Update nullable temporal events
    updated_events = dict(existing.events)
    incoming_events = payload.get("events")
    if isinstance(incoming_events, dict):
        for event_name, ev_val in incoming_events.items():
            if event_name not in EVENT_NAMES:
                raise ValueError(f"Unsupported event_name {event_name!r}; expected one of {EVENT_NAMES}")
            prev = existing.events.get(event_name)
            if ev_val is None or ev_val == "":
                updated_events[event_name] = TemporalEvent(
                    event_name=event_name,
                    timestamp_ms=None,
                    frame_index=None,
                    uncertainty_ms=prev.uncertainty_ms if prev else 8.0,
                    visibility=Visibility.NOT_APPLICABLE,
                    annotator_id=reviewer_id,
                    review_status=target_status,
                )
            elif isinstance(ev_val, (int, float)):
                ts = float(ev_val)
                if not math.isfinite(ts) or ts < 0.0:
                    raise ValueError(f"Event {event_name!r} timestamp_ms must be a finite number >= 0; got {ts}")
                updated_events[event_name] = TemporalEvent(
                    event_name=event_name,
                    timestamp_ms=round(ts, 2),
                    frame_index=int(round((ts / 1000.0) * fps)),
                    uncertainty_ms=prev.uncertainty_ms if prev else 8.0,
                    visibility=Visibility.VISIBLE,
                    annotator_id=reviewer_id,
                    review_status=target_status,
                )
            elif isinstance(ev_val, dict):
                ts_raw = ev_val.get("timestamp_ms")
                if ts_raw is None or ts_raw == "":
                    ts_num = None
                    frame_idx = None
                    vis = Visibility(ev_val.get("visibility", Visibility.NOT_APPLICABLE.value))
                else:
                    ts_float = float(ts_raw)
                    if not math.isfinite(ts_float) or ts_float < 0.0:
                        raise ValueError(f"Event {event_name!r} timestamp_ms must be a finite number >= 0; got {ts_float}")
                    ts_num = round(ts_float, 2)
                    frame_raw = ev_val.get("frame_index")
                    frame_idx = int(frame_raw) if frame_raw is not None else int(round((ts_num / 1000.0) * fps))
                    vis = Visibility(ev_val.get("visibility", Visibility.VISIBLE.value))
                updated_events[event_name] = TemporalEvent(
                    event_name=event_name,
                    timestamp_ms=ts_num,
                    frame_index=frame_idx,
                    uncertainty_ms=float(ev_val.get("uncertainty_ms", prev.uncertainty_ms if prev else 8.0)),
                    visibility=vis,
                    annotator_id=str(ev_val.get("annotator_id") or reviewer_id),
                    review_status=target_status,
                )
            else:
                raise ValueError(f"Invalid value for event {event_name!r}: {ev_val!r}")
    elif "contact_ms" in payload:
        c_raw = payload["contact_ms"]
        if c_raw is not None and c_raw != "":
            c_float = float(c_raw)
            if not math.isfinite(c_float) or c_float < 0.0:
                raise ValueError(f"contact_ms must be a finite number >= 0; got {c_raw!r}")
            ts_num = round(c_float, 2)
        else:
            ts_num = None
        updated_events["bat_ball_contact"] = TemporalEvent(
            event_name="bat_ball_contact",
            timestamp_ms=ts_num,
            frame_index=int(round((ts_num / 1000.0) * fps)) if ts_num is not None else None,
            visibility=Visibility.VISIBLE if ts_num is not None else Visibility.NOT_APPLICABLE,
            annotator_id=reviewer_id,
            review_status=target_status,
        )

    # 2. Update delivery context
    delivery_data = existing.delivery.model_dump()
    if isinstance(payload.get("delivery"), dict):
        for key in ("line", "length", "pace_category", "swing_or_spin", "confidence"):
            if key in payload["delivery"] and payload["delivery"][key] is not None:
                delivery_data[key] = payload["delivery"][key]
    updated_delivery = DeliveryContext.model_validate(delivery_data)

    # 3. Update multi-task labels (technique + 5 attributes + rationale, contact, shot_type, outcome)
    labels_in = payload.get("labels") if isinstance(payload.get("labels"), dict) else {}
    tech_in = labels_in.get("technique") if isinstance(labels_in.get("technique"), dict) else {}
    contact_in = labels_in.get("contact") if isinstance(labels_in.get("contact"), dict) else {}
    outcome_in = labels_in.get("outcome") if isinstance(labels_in.get("outcome"), dict) else {}

    tech_data = existing.labels.technique.model_dump()
    tech_data["coach_id"] = reviewer_id
    if "overall" in tech_in:
        tech_data["overall"] = _normalize_technique_score(tech_in["overall"])
    elif "technique_overall" in payload:
        tech_data["overall"] = _normalize_technique_score(payload["technique_overall"])

    attrs = dict(tech_data.get("attributes") or {})
    raw_attrs = tech_in.get("attributes") if isinstance(tech_in.get("attributes"), dict) else payload.get("technique_attributes")
    if isinstance(raw_attrs, dict):
        for attr_name, attr_val in raw_attrs.items():
            if attr_name not in TECHNIQUE_ATTRIBUTES:
                raise ValueError(f"Unknown technique attribute {attr_name!r}; expected one of {TECHNIQUE_ATTRIBUTES}")
            attrs[attr_name] = _normalize_technique_score(attr_val)
    tech_data["attributes"] = attrs

    if "rationale" in tech_in and tech_in["rationale"] is not None:
        tech_data["rationale"] = str(tech_in["rationale"])
    elif "rationale" in payload and payload["rationale"] is not None:
        tech_data["rationale"] = str(payload["rationale"])

    if "confidence" in tech_in and tech_in["confidence"] is not None:
        tech_data["confidence"] = float(tech_in["confidence"])

    updated_tech = TechniqueAssessment.model_validate(tech_data)

    contact_data = existing.labels.contact.model_dump()
    if "contact_class" in contact_in and contact_in["contact_class"] is not None:
        contact_data["contact_class"] = str(contact_in["contact_class"])
    elif "contact_class" in labels_in and labels_in["contact_class"] is not None:
        contact_data["contact_class"] = str(labels_in["contact_class"])
    elif "contact_class" in payload and payload["contact_class"] is not None:
        contact_data["contact_class"] = str(payload["contact_class"])

    raw_interval = contact_in.get("timestamp_interval_ms")
    if raw_interval is None and "contact_interval_ms" in payload:
        raw_interval = payload["contact_interval_ms"]
    if raw_interval is not None:
        if raw_interval == "" or raw_interval == []:
            contact_data["timestamp_interval_ms"] = None
        elif isinstance(raw_interval, (list, tuple)) and len(raw_interval) == 2:
            lo_f, hi_f = float(raw_interval[0]), float(raw_interval[1])
            if not (math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f >= 0.0 and hi_f >= lo_f):
                raise ValueError(f"contact_interval_ms must be two finite numbers 0 <= earliest <= latest; got {raw_interval!r}")
            contact_data["timestamp_interval_ms"] = (round(lo_f, 2), round(hi_f, 2))
            if "bat_ball_contact" not in updated_events or updated_events["bat_ball_contact"].timestamp_ms is None:
                updated_events["bat_ball_contact"] = TemporalEvent(
                    event_name="bat_ball_contact",
                    timestamp_ms=round(lo_f, 2),
                    frame_index=int(round((lo_f / 1000.0) * fps)),
                    uncertainty_ms=round(0.5 * (hi_f - lo_f), 2),
                    visibility=Visibility.VISIBLE,
                    annotator_id=reviewer_id,
                    review_status=target_status,
                )
        else:
            raise ValueError(f"contact_interval_ms must be a 2-element [earliest_ms, latest_ms] list; got {raw_interval!r}")
    updated_contact = ContactLabel.model_validate(contact_data)

    outcome_data = existing.labels.outcome.model_dump()
    if "outcome_class" in outcome_in and outcome_in["outcome_class"] is not None:
        outcome_data["outcome_class"] = str(outcome_in["outcome_class"])
    elif "outcome_class" in labels_in and labels_in["outcome_class"] is not None:
        outcome_data["outcome_class"] = str(labels_in["outcome_class"])
    elif "outcome_class" in payload and payload["outcome_class"] is not None:
        outcome_data["outcome_class"] = str(payload["outcome_class"])
    updated_outcome = OutcomeLabel.model_validate(outcome_data)

    shot_type = existing.labels.shot_type
    if "shot_type" in labels_in and labels_in["shot_type"] is not None:
        shot_type = str(labels_in["shot_type"])
    elif "shot_type" in payload and payload["shot_type"] is not None:
        shot_type = str(payload["shot_type"])

    updated_labels = ActionLabels(
        technique=updated_tech,
        contact=updated_contact,
        outcome=updated_outcome,
        shot_type=shot_type,
        switch_stance=existing.labels.switch_stance,
    )

    # 4. Optional synchronization offset & notes update
    sync_data = existing.synchronization.model_dump()
    if "offset_ms" in payload and payload["offset_ms"] is not None:
        offset_val = float(payload["offset_ms"])
        if not math.isfinite(offset_val):
            raise ValueError(f"offset_ms must be a finite number; got {payload['offset_ms']!r}")
        sync_data["offset_ms"] = offset_val
    updated_sync = SyncRecord.model_validate(sync_data)
    updated_notes = str(payload["notes"]) if "notes" in payload and payload["notes"] is not None else existing.notes

    updated_action = existing.model_copy(
        update={
            "events": updated_events,
            "delivery": updated_delivery,
            "labels": updated_labels,
            "synchronization": updated_sync,
            "review_status": target_status,
            "notes": updated_notes,
        }
    )
    # Re-validate full ActionRecord contract before atomic write
    updated_action = ActionRecord.model_validate(updated_action.model_dump(mode="python"))
    updated_snapshot = _action_label_snapshot(updated_action)
    if not is_blind:
        actions[target_idx] = updated_action
        write_actions(path, actions)
        audit_entry = record_coach_review(
            audit_path,
            action_id=action_id,
            reviewer_id=reviewer_id,
            updated_labels=updated_snapshot,
            original_labels=original_snapshot,
            rationale=updated_tech.rationale,
            status=target_status,
            annotation_version=updated_action.annotation_version,
        )
        return updated_action, audit_entry

    # Blinded independent review: log reviewer's labels without mutating the shared manifest
    updated_snapshot["blind_mode"] = True
    audit_entry = record_coach_review(
        audit_path,
        action_id=action_id,
        reviewer_id=reviewer_id,
        updated_labels=updated_snapshot,
        original_labels={},
        rationale=updated_tech.rationale,
        status=ReviewStatus.PENDING,
        annotation_version=updated_action.annotation_version,
    )
    return existing, audit_entry


def compute_dataset_agreement(audits_path: str | Path) -> dict[str, Any]:
    """Compute inter-rater agreement (weighted kappa for technique, unweighted for contact & shot_type)."""
    audits = read_review_audits(audits_path)
    by_action: dict[str, dict[str, ReviewAudit]] = defaultdict(dict)
    reviewers: set[str] = set()
    for entry in audits:
        reviewers.add(entry.reviewer_id)
        # Keep the latest review per (action_id, reviewer_id)
        by_action[entry.action_id][entry.reviewer_id] = entry

    overlap_actions = [aid for aid, rev_map in by_action.items() if len(rev_map) >= 2]

    pooled_tech_a: list[int] = []
    pooled_tech_b: list[int] = []
    pooled_contact_a: list[str] = []
    pooled_contact_b: list[str] = []
    pooled_shot_a: list[str] = []
    pooled_shot_b: list[str] = []

    pair_buckets: dict[tuple[str, str], dict[str, list[Any]]] = {}

    for action_id in sorted(overlap_actions):
        rev_map = by_action[action_id]
        for r1, r2 in combinations(sorted(rev_map), 2):
            a_lbl = rev_map[r1].updated_labels
            b_lbl = rev_map[r2].updated_labels
            bucket = pair_buckets.setdefault(
                (r1, r2),
                {"actions": [], "tech_a": [], "tech_b": [], "contact_a": [], "contact_b": [], "shot_a": [], "shot_b": []},
            )
            bucket["actions"].append(action_id)

            ta = a_lbl.get("technique_overall", "unknown")
            tb = b_lbl.get("technique_overall", "unknown")
            try:
                ta_norm = _normalize_technique_score(ta)
                tb_norm = _normalize_technique_score(tb)
            except ValueError:
                ta_norm, tb_norm = "unknown", "unknown"
            bucket["tech_a"].append(ta_norm)
            bucket["tech_b"].append(tb_norm)
            pooled_tech_a.append(ta_norm)
            pooled_tech_b.append(tb_norm)

            ca = a_lbl.get("contact_class", "unknown")
            cb = b_lbl.get("contact_class", "unknown")
            bucket["contact_a"].append(ca)
            bucket["contact_b"].append(cb)
            pooled_contact_a.append(ca)
            pooled_contact_b.append(cb)

            sa = a_lbl.get("shot_type", "unknown")
            sb = b_lbl.get("shot_type", "unknown")
            bucket["shot_a"].append(sa)
            bucket["shot_b"].append(sb)
            pooled_shot_a.append(sa)
            pooled_shot_b.append(sb)

    reviewer_pairs = []
    for (r1, r2), b in sorted(pair_buckets.items()):
        reviewer_pairs.append(
            {
                "reviewer_a": r1,
                "reviewer_b": r2,
                "shared_actions": len(b["actions"]),
                "technique": inter_rater_agreement(b["tech_a"], b["tech_b"], ordinal=True),
                "contact": inter_rater_agreement(b["contact_a"], b["contact_b"], ordinal=False),
                "shot_type": inter_rater_agreement(b["shot_a"], b["shot_b"], ordinal=False),
            }
        )

    return {
        "total_audits": len(audits),
        "unique_actions": len(by_action),
        "overlap_actions": len(overlap_actions),
        "reviewers": sorted(reviewers),
        "technique": inter_rater_agreement(pooled_tech_a, pooled_tech_b, ordinal=True),
        "contact": inter_rater_agreement(pooled_contact_a, pooled_contact_b, ordinal=False),
        "shot_type": inter_rater_agreement(pooled_shot_a, pooled_shot_b, ordinal=False),
        "reviewer_pairs": reviewer_pairs,
    }


def list_action_audits(audit_path: str | Path, action_id: str | None = None) -> list[ReviewAudit]:
    audits = read_review_audits(audit_path)
    if action_id is None:
        return audits
    return [entry for entry in audits if entry.action_id == action_id]


def _extract_contact_ref(labels: dict[str, Any]) -> tuple[float | None, tuple[float, float] | None]:
    interval = labels.get("contact_interval_ms")
    parsed_interval: tuple[float, float] | None = None
    if isinstance(interval, (list, tuple)) and len(interval) == 2:
        try:
            lo, hi = float(interval[0]), float(interval[1])
            if math.isfinite(lo) and math.isfinite(hi) and hi >= lo:
                parsed_interval = (lo, hi)
        except (TypeError, ValueError):
            parsed_interval = None
    point_raw = labels.get("earliest_contact_ms", labels.get("contact_ms"))
    point: float | None = None
    if point_raw is not None:
        try:
            pf = float(point_raw)
            if math.isfinite(pf):
                point = pf
        except (TypeError, ValueError):
            point = None
    if parsed_interval is not None:
        point = min(parsed_interval[0], point) if point is not None else parsed_interval[0]
    return point, parsed_interval


def compute_pilot_report(
    audits_path: str | Path,
    *,
    min_technique_kappa: float = 0.70,
    min_contact_kappa: float = 0.75,
    min_shot_kappa: float = 0.85,
    max_median_contact_delta_ms: float = 33.0,
    max_unknown_rate: float = 0.15,
) -> dict[str, Any]:
    """Generate Stage 1 pilot reliability metrics, contact timing deltas, disagreement table, and pass/fail gates."""
    agreement = compute_dataset_agreement(audits_path)
    audits = read_review_audits(audits_path)
    by_action: dict[str, dict[str, ReviewAudit]] = defaultdict(dict)
    for entry in audits:
        by_action[entry.action_id][entry.reviewer_id] = entry

    timing_deltas: list[float] = []
    interval_overlaps: list[bool] = []
    disagreement_table: list[dict[str, Any]] = []
    unknown_grades = 0
    total_grade_entries = 0

    for action_id in sorted(by_action):
        rev_map = by_action[action_id]
        for rev_entry in rev_map.values():
            total_grade_entries += 1
            raw_t = rev_entry.updated_labels.get("technique_overall", "unknown")
            try:
                norm_t = _normalize_technique_score(raw_t)
            except ValueError:
                norm_t = "unknown"
            if norm_t == "unknown":
                unknown_grades += 1

        if len(rev_map) < 2:
            continue
        for r1, r2 in combinations(sorted(rev_map), 2):
            e1, e2 = rev_map[r1], rev_map[r2]
            l1, l2 = e1.updated_labels, e2.updated_labels
            try:
                t1 = _normalize_technique_score(l1.get("technique_overall", "unknown"))
            except ValueError:
                t1 = "unknown"
            try:
                t2 = _normalize_technique_score(l2.get("technique_overall", "unknown"))
            except ValueError:
                t2 = "unknown"
            c1 = l1.get("contact_class", "unknown")
            c2 = l2.get("contact_class", "unknown")
            s1 = l1.get("shot_type", "unknown")
            s2 = l2.get("shot_type", "unknown")

            p1, iv1 = _extract_contact_ref(l1)
            p2, iv2 = _extract_contact_ref(l2)
            delta_ms: float | None = None
            if p1 is not None and p2 is not None:
                delta_ms = round(abs(p1 - p2), 2)
                timing_deltas.append(delta_ms)
            overlaps: bool | None = None
            if iv1 is not None and iv2 is not None:
                overlaps = max(iv1[0], iv2[0]) <= min(iv1[1], iv2[1])
                interval_overlaps.append(overlaps)

            tech_diff = t1 != t2
            contact_diff = c1 != c2
            shot_diff = s1 != s2
            timing_diff = delta_ms is not None and delta_ms > max_median_contact_delta_ms
            severe_tech = isinstance(t1, int) and isinstance(t2, int) and abs(t1 - t2) >= 2

            if tech_diff or contact_diff or shot_diff or timing_diff:
                disagreement_table.append(
                    {
                        "action_id": action_id,
                        "reviewer_a": r1,
                        "reviewer_b": r2,
                        "technique_a": t1,
                        "technique_b": t2,
                        "severe_technique_disagreement": severe_tech,
                        "contact_a": c1,
                        "contact_b": c2,
                        "shot_type_a": s1,
                        "shot_type_b": s2,
                        "contact_ref_a_ms": p1,
                        "contact_ref_b_ms": p2,
                        "contact_interval_a_ms": list(iv1) if iv1 else None,
                        "contact_interval_b_ms": list(iv2) if iv2 else None,
                        "contact_delta_ms": delta_ms,
                        "intervals_overlap": overlaps,
                        "rationale_a": e1.rationale,
                        "rationale_b": e2.rationale,
                        "disagreement_fields": [
                            f
                            for f, flag in (
                                ("technique", tech_diff),
                                ("contact", contact_diff),
                                ("shot_type", shot_diff),
                                ("contact_timing", timing_diff),
                            )
                            if flag
                        ],
                    }
                )

    median_delta = round(float(np.median(timing_deltas)), 2) if timing_deltas else None
    max_delta = round(float(np.max(timing_deltas)), 2) if timing_deltas else None
    overlap_rate = round(float(np.mean(interval_overlaps)), 4) if interval_overlaps else None
    unknown_rate = round(unknown_grades / max(total_grade_entries, 1), 4) if total_grade_entries else None

    tech_kappa = agreement["technique"].get("kappa")
    contact_kappa = agreement["contact"].get("kappa")
    shot_kappa = agreement["shot_type"].get("kappa")

    gates = {
        "technique_kappa": {
            "value": tech_kappa,
            "threshold": min_technique_kappa,
            "passed": tech_kappa is not None and tech_kappa >= min_technique_kappa,
        },
        "contact_kappa": {
            "value": contact_kappa,
            "threshold": min_contact_kappa,
            "passed": contact_kappa is not None and contact_kappa >= min_contact_kappa,
        },
        "shot_type_kappa": {
            "value": shot_kappa,
            "threshold": min_shot_kappa,
            "passed": shot_kappa is not None and shot_kappa >= min_shot_kappa,
        },
        "contact_timing_median_delta_ms": {
            "value": median_delta,
            "threshold": max_median_contact_delta_ms,
            "passed": median_delta is None or median_delta <= max_median_contact_delta_ms,
        },
        "unknown_grade_rate": {
            "value": unknown_rate,
            "threshold": max_unknown_rate,
            "passed": unknown_rate is not None and unknown_rate <= max_unknown_rate,
        },
    }
    pilot_passed = bool(
        agreement["overlap_actions"] > 0
        and gates["technique_kappa"]["passed"]
        and gates["contact_kappa"]["passed"]
        and gates["shot_type_kappa"]["passed"]
        and gates["contact_timing_median_delta_ms"]["passed"]
        and gates["unknown_grade_rate"]["passed"]
    )

    return {
        **agreement,
        "timing_agreement": {
            "pairs": len(timing_deltas),
            "median_abs_delta_ms": median_delta,
            "max_abs_delta_ms": max_delta,
            "interval_pairs": len(interval_overlaps),
            "interval_overlap_rate": overlap_rate,
        },
        "unknown_grade_rate": unknown_rate,
        "disagreement_count": len(disagreement_table),
        "severe_disagreement_count": sum(1 for row in disagreement_table if row["severe_technique_disagreement"]),
        "disagreement_table": disagreement_table,
        "gates": gates,
        "pilot_passed": pilot_passed,
    }


def estimate_sample_size_from_pilot(
    actions: Sequence[ActionRecord],
    *,
    target_mae_half_width: float = 0.10,
    min_actions_per_player: int = 8,
) -> dict[str, Any]:
    """Estimate Stage 2 sample size using pilot grade variance and between-batter ICC."""
    by_player: dict[str, list[float]] = defaultdict(list)
    for action in actions:
        grade = action.labels.technique.overall
        if grade in (0, 1, 2):
            by_player[action.player.player_id].append(float(grade))

    all_grades = [g for gs in by_player.values() for g in gs]
    n_total = len(all_grades)
    n_players = len(by_player)
    if n_total < 4 or n_players < 2:
        return {
            "usable_pilot_actions": n_total,
            "pilot_players": n_players,
            "status": "insufficient_pilot_data",
            "message": "Need at least 4 graded actions across at least 2 players to estimate ICC and sample size.",
        }

    overall_mean = float(np.mean(all_grades))
    total_var = float(np.var(all_grades, ddof=1)) if n_total > 1 else 0.0
    # One-way random-effects ANOVA estimate of between- vs within-batter variance
    k = n_players
    ns = np.array([len(v) for v in by_player.values()], dtype=np.float64)
    ss_between = sum(len(v) * (float(np.mean(v)) - overall_mean) ** 2 for v in by_player.values())
    ss_within = sum(sum((x - float(np.mean(v))) ** 2 for x in v) for v in by_player.values())
    df_between = max(k - 1, 1)
    df_within = max(n_total - k, 1)
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    n0 = (n_total - float(np.sum(ns**2)) / n_total) / df_between if df_between > 0 else 1.0
    var_between = max(0.0, (ms_between - ms_within) / max(n0, 1e-6))
    var_within = max(0.0, ms_within)
    icc = float(var_between / (var_between + var_within)) if (var_between + var_within) > 1e-9 else 0.0

    # Conservative MAE standard deviation bounded by grade SD (~<= 0.82 on 0..2 scale)
    sd_est = max(math.sqrt(max(total_var, 0.25)), 0.5)
    z = 1.96
    n_iid = math.ceil((z * sd_est / max(target_mae_half_width, 1e-3)) ** 2)
    deff = 1.0 + max(min_actions_per_player - 1, 0) * icc
    n_test_recommended = int(math.ceil(n_iid * deff))
    players_test_recommended = max(6, int(math.ceil(n_test_recommended / max(min_actions_per_player, 1))))

    counts = {str(level): int(sum(1 for g in all_grades if g == float(level))) for level in (0, 1, 2)}
    return {
        "status": "estimated",
        "usable_pilot_actions": n_total,
        "pilot_players": n_players,
        "grade_counts": counts,
        "grade_mean": round(overall_mean, 4),
        "grade_sd": round(math.sqrt(max(total_var, 0.0)), 4),
        "var_between_batters": round(var_between, 4),
        "var_within_batters": round(var_within, 4),
        "icc_batter": round(icc, 4),
        "assumed_actions_per_player": int(min_actions_per_player),
        "design_effect": round(deff, 3),
        "target_mae_half_width": float(target_mae_half_width),
        "recommended_heldout_actions": n_test_recommended,
        "recommended_heldout_players": players_test_recommended,
        "recommended_total_players_70_15_15": max(20, int(math.ceil(players_test_recommended / 0.15))),
    }
