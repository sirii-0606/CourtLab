"""AI-assisted offline auto-annotation using SAM 3D Body + causal motion/biomechanics cues.

Note: Auto-annotations are offline draft ground-truth labels derived from the full
clip (including contact and follow-through) and logged in `review_audit.jsonl`
with `reviewer_id="auto_sam3d_v1"`. Pre-contact model training and inference still
strictly exclude all frames at or after the annotated `bat_ball_contact`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .annotation import record_coach_review
from .features import CricketFeatureExtractor, ExtractionError
from .schemas import (
    ActionLabels,
    ActionRecord,
    ContactLabel,
    ReviewStatus,
    TECHNIQUE_ATTRIBUTES,
    TechniqueAssessment,
    TemporalEvent,
    Visibility,
)
from .storage import read_actions, write_actions, write_json


def _score_to_ordinal(val: float, good_thr: float, acc_thr: float, *, lower_is_better: bool = False) -> int:
    if lower_is_better:
        if val <= good_thr:
            return 2
        if val <= acc_thr:
            return 1
        return 0
    if val >= good_thr:
        return 2
    if val >= acc_thr:
        return 1
    return 0


def _estimate_contact_step(frames_tel: list[dict[str, Any]]) -> tuple[int, float]:
    """Locate the most likely bat-ball impact step from wrist speed, bat speed, and motion."""
    n = len(frames_tel)
    if n < 6:
        return max(0, n - 2), 0.0

    energies = np.zeros(n, dtype=np.float64)
    for i, f in enumerate(frames_tel):
        best_wrist = 0.0
        best_bat = 0.0
        for view in ("side", "front"):
            vd = f.get(view) or {}
            if not vd.get("present"):
                continue
            pose = vd.get("pose") or {}
            if pose.get("valid"):
                wl = float(pose.get("wrist_speed_l") or 0.0)
                wr = float(pose.get("wrist_speed_r") or 0.0)
                best_wrist = max(best_wrist, wl, wr)
            bat = vd.get("bat") or {}
            if bat.get("state") == "detected":
                best_bat = max(best_bat, abs(float(bat.get("angular_velocity_rad_s") or 0.0)))
        energies[i] = best_wrist + 0.35 * best_bat

    # Light smoothing for peak localization (offline annotation only)
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    smooth = np.convolve(np.pad(energies, 1, mode="edge"), kernel, mode="valid")
    lo = max(2, int(round(0.28 * n)))
    hi = min(n - 1, max(lo + 1, int(round(0.86 * n))))
    peak_idx = lo + int(np.argmax(smooth[lo:hi]))
    # Err 1 step early per Coach Rubric §5 to protect strict pre-contact causality
    contact_idx = max(lo, peak_idx - 1)
    return contact_idx, float(smooth[peak_idx])


def _extract_clip_biomech_summary(frames_tel: list[dict[str, Any]], contact_idx: int) -> dict[str, Any]:
    """Summarize strictly pre-impact motion for offline review."""
    window = frames_tel[:contact_idx]
    head_disps: list[float] = []
    strides: list[float] = []
    balances: list[float] = []
    wrist_peaks: list[float] = []
    coils: list[float] = []
    valid_steps = 0

    for f in window:
        # Prefer side view when present, else front view
        chosen_pose = None
        for view in ("side", "front"):
            vd = f.get(view) or {}
            if vd.get("present") and (vd.get("pose") or {}).get("valid"):
                chosen_pose = vd["pose"]
                break
        if chosen_pose is None:
            continue
        valid_steps += 1
        head_disps.append(float(chosen_pose.get("head_displacement") or 0.0))
        strides.append(float(chosen_pose.get("stride_span") or 0.0))
        balances.append(abs(float(chosen_pose.get("balance_offset") or 0.0)))
        wrist_peaks.append(
            max(float(chosen_pose.get("wrist_speed_l") or 0.0), float(chosen_pose.get("wrist_speed_r") or 0.0))
        )
        coils.append(abs(float(chosen_pose.get("shoulder_hip_cos") or 0.0)))

    pose_cov = valid_steps / max(len(window), 1)
    if valid_steps < 3:
        return {"pose_coverage": pose_cov, "usable": False}

    return {
        "pose_coverage": pose_cov,
        "usable": True,
        "head_disp_p75": float(np.percentile(head_disps, 75)),
        "stride_max": float(np.max(strides)),
        "balance_p75": float(np.percentile(balances, 75)),
        "wrist_peak": float(np.max(wrist_peaks)),
        "coil_mean": float(np.mean(coils)),
    }


def auto_annotate_manifest(
    manifest_path: str | Path,
    output_manifest: str | Path,
    *,
    audit_path: str | Path | None = None,
    backend: str = "real",
    enable_dino: bool = False,
    yolo_weights: str | Path | None = None,
    base_dir: Path | None = None,
    reviewer_id: str = "auto_sam3d_v1",
) -> dict[str, Any]:
    """Run SAM 3D Body + motion analysis to produce draft contact timestamps and technique labels."""
    manifest = Path(manifest_path)
    out_manifest = Path(output_manifest)
    resolved_base = base_dir or (manifest.parent.parent if manifest.parent.name == "manifests" else manifest.parent)
    resolved_audit = Path(audit_path) if audit_path is not None else out_manifest.parent / "review_audit.jsonl"

    actions = read_actions(manifest)
    extractor = CricketFeatureExtractor(
        backend=backend,
        enable_dino=enable_dino,
        sample_fps=25.0,
        max_prefix_frames=64,
        yolo_weights=yolo_weights,
    )

    analyzed: list[tuple[ActionRecord, dict[str, Any] | None, str | None]] = []
    for action in actions:
        if backend == "real" and (action.review_status == ReviewStatus.ADJUDICATED or action.contact_time_ms() is not None
                                  or action.labels.technique.attributes
                                  or action.labels.contact.contact_class != "unknown"
                                  or action.labels.technique.overall != "unknown"):
            analyzed.append((action, None, "preserved"))
            continue
        try:
            seq = extractor.extract(
                action,
                base_dir=resolved_base,
                horizon_ms=None,
                include_post_contact=True,
                collect_telemetry=True,
            )
            frames_tel = seq.telemetry.get("frames", [])
            contact_idx, swing_peak = _estimate_contact_step(frames_tel)
            summary = _extract_clip_biomech_summary(frames_tel, contact_idx)
            summary["contact_ms"] = float(frames_tel[contact_idx]["timestamp_ms"])
            summary["contact_idx"] = contact_idx
            summary["swing_peak"] = swing_peak
            summary["frames_tel"] = frames_tel
            analyzed.append((action, summary, None))
        except (ExtractionError, OSError, ValueError) as error:
            analyzed.append((action, None, str(error)))

    # Synthetic fixtures only. Real motion is descriptive and has no automatic quality target.
    usable_scores: list[tuple[int, float]] = []
    for idx, (action, summary, err) in enumerate(analyzed):
        if backend != "mock" or summary is None or not summary.get("usable"):
            continue
        # Higher = cleaner stability, stride, balance, wrist speed
        comp = (
            -1.4 * summary["head_disp_p75"]
            + 0.9 * min(summary["stride_max"], 1.5)
            - 1.0 * summary["balance_p75"]
            + 0.35 * min(summary["wrist_peak"], 4.0)
        )
        summary["composite_score"] = float(comp)
        if action.split == "train":
            usable_scores.append((idx, float(comp)))

    if len(usable_scores) >= 6:
        vals = np.array([v for _, v in usable_scores], dtype=np.float64)
        q33 = float(np.percentile(vals, 33.0))
        q67 = float(np.percentile(vals, 67.0))
    else:
        q33, q67 = -0.25, 0.25

    updated_actions: list[ActionRecord] = []
    counts = {"approved": 0, "pending": 0, "poor": 0, "acceptable": 0, "good": 0, "unknown": 0}

    for idx, (action, summary, err) in enumerate(analyzed):
        if err == "preserved":
            updated_actions.append(action)
            counts["preserved"] = counts.get("preserved", 0) + 1
            continue
        if summary is None or not summary.get("usable"):
            counts["pending"] += 1
            counts["unknown"] += 1
            note = f"Auto-annotation failed or low pose coverage ({err or 'pose_coverage < 0.35'})."
            updated = action.model_copy(
                update={
                    "review_status": ReviewStatus.PENDING,
                    "notes": f"{action.notes} | {note}".strip(" |"),
                }
            )
            updated_actions.append(updated)
            continue

        frames_tel = summary["frames_tel"]
        contact_idx = summary["contact_idx"]
        contact_ms = round(summary["contact_ms"], 1)
        ref_cam = action.cameras.get("side") or action.cameras.get("front")
        fps = ref_cam.fps if ref_cam else 25.0

        if backend == "real":
            # Do not manufacture supervised quality labels from a universal stance template.
            overall = "unknown"
            attrs = {k: "unknown" for k in TECHNIQUE_ATTRIBUTES}
        else:
            # Attribute scores from biomechanics
            attrs = {
                "head_stability": _score_to_ordinal(summary["head_disp_p75"], 0.18, 0.34, lower_is_better=True),
                "footwork_stride": _score_to_ordinal(summary["stride_max"], 0.55, 0.35, lower_is_better=False),
                "balance_alignment": _score_to_ordinal(summary["balance_p75"], 0.22, 0.42, lower_is_better=True),
                "backlift_bat_path": _score_to_ordinal(summary["wrist_peak"], 1.8, 0.9, lower_is_better=False),
                "body_rotation": _score_to_ordinal(summary["coil_mean"], 0.55, 0.30, lower_is_better=False),
            }

            comp = summary["composite_score"]
            overall = 2 if comp >= q67 else (1 if comp >= q33 else 0)
        # A stance score provides no evidence of bat-ball contact.
        contact_class = "unknown"

        events = dict(action.events)
        events["stance"] = TemporalEvent(
            event_name="stance",
            timestamp_ms=round(float(frames_tel[0]["timestamp_ms"]), 1),
            frame_index=0,
            uncertainty_ms=20.0,
            visibility=Visibility.VISIBLE,
            annotator_id=reviewer_id,
            review_status=ReviewStatus.APPROVED,
        )
        if contact_idx >= 3:
            events["stride_start"] = TemporalEvent(
                event_name="stride_start",
                timestamp_ms=round(float(frames_tel[max(1, contact_idx // 2)]["timestamp_ms"]), 1),
                frame_index=int(round(frames_tel[max(1, contact_idx // 2)]["timestamp_ms"] * fps / 1000.0)),
                uncertainty_ms=25.0,
                visibility=Visibility.PARTIAL,
                annotator_id=reviewer_id,
                review_status=ReviewStatus.APPROVED,
            )
        events["bat_ball_contact"] = TemporalEvent(
            event_name="bat_ball_contact",
            timestamp_ms=contact_ms,
            frame_index=int(round(contact_ms * fps / 1000.0)),
            uncertainty_ms=20.0,
            visibility=Visibility.VISIBLE,
            annotator_id=reviewer_id,
            review_status=ReviewStatus.APPROVED,
        )

        rationale = (
            f"AI-assisted draft ({reviewer_id}): head_disp={summary['head_disp_p75']:.2f}, "
            f"stride={summary['stride_max']:.2f}, balance={summary['balance_p75']:.2f}, "
            f"wrist_peak={summary['wrist_peak']:.2f}."
        )
        labels = ActionLabels(
            technique=TechniqueAssessment(
                overall=overall,
                attributes={k: attrs[k] for k in TECHNIQUE_ATTRIBUTES},
                rubric_version="1.0",
                coach_id=reviewer_id,
                confidence=0.70,
                rationale=rationale,
            ),
            contact=ContactLabel(
                contact_class=contact_class,
                evidence_source="auto_sam3d_motion_draft",
                timestamp_interval_ms=(max(0.0, round(contact_ms - 15.0, 1)), round(contact_ms + 15.0, 1)),
            ),
            outcome=action.labels.outcome,
            shot_type=action.labels.shot_type,
        )

        review = ReviewStatus.PENDING if backend == "real" else ReviewStatus.APPROVED
        updated = action.model_copy(
            update={
                "events": events,
                "labels": labels,
                "review_status": review,
            }
        )
        updated_actions.append(updated)
        counts[review.value] += 1
        counts[{0: "poor", 1: "acceptable", 2: "good", "unknown": "unknown"}[overall]] += 1

        record_coach_review(
            resolved_audit,
            action_id=action.action_id,
            reviewer_id=reviewer_id,
            updated_labels={
                "technique_overall": overall,
                "contact_class": contact_class,
                "shot_type": action.labels.shot_type,
                "bat_ball_contact_ms": contact_ms,
            },
            rationale=rationale,
            status=review,
        )

    write_actions(out_manifest, updated_actions)
    summary_payload = {
        "manifest": str(out_manifest),
        "audit_path": str(resolved_audit),
        "backend": backend,
        "total_actions": len(actions),
        "counts": counts,
    }
    write_json(out_manifest.parent / "auto_annotate_summary.json", summary_payload)
    return summary_payload
