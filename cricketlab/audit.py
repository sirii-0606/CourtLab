"""Real-footage and mock-backend audit utilities for PitchLab manifests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .collection import resolve_manifest_base_dir
from .features import CricketFeatureExtractor
from .schemas import ActionRecord
from .storage import atomic_write, read_actions, write_json
from .sync import check_sync_quality, frame_timestamps_ms


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(np.mean(values)), 4)


def _longest_missing_gap(mask: np.ndarray) -> int:
    """Return length of the longest consecutive absent run (mask <= 0)."""
    best = 0
    cur = 0
    for val in mask:
        if float(val) <= 0.0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _gap_summary(longest_gaps: list[int]) -> dict[str, Any]:
    if not longest_gaps:
        return {"clips_measured": 0, "clips_with_gap": 0, "median_longest_gap": None, "max_longest_gap": None}
    return {
        "clips_measured": len(longest_gaps),
        "clips_with_gap": sum(1 for g in longest_gaps if g > 0),
        "median_longest_gap": round(float(np.median(longest_gaps)), 2),
        "max_longest_gap": int(max(longest_gaps)),
    }


def _decode_specific_frames(video_path: Path, target_indices: set[int]) -> dict[int, np.ndarray]:
    """Decode only the requested frame indices from video_path."""
    if not target_indices:
        return {}
    max_idx = max(target_indices)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return {}
    decoded: dict[int, np.ndarray] = {}
    try:
        for idx in range(max_idx + 1):
            if not capture.grab():
                break
            if idx in target_indices:
                ok, frame = capture.retrieve()
                if ok and frame is not None:
                    decoded[idx] = frame
    finally:
        capture.release()
    return decoded


def _save_jpeg(frame: np.ndarray, dest: Path, max_dim: int = 640) -> bool:
    h, w = frame.shape[:2]
    ratio = min(1.0, float(max_dim) / max(h, w, 1))
    resized = (
        cv2.resize(frame, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_AREA)
        if ratio < 1.0
        else frame
    )
    ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return False
    atomic_write(dest, lambda temp: temp.write_bytes(encoded.tobytes()))
    return True


def _save_inspection_frames(
    action: ActionRecord,
    *,
    base_dir: Path,
    output_dir: Path,
) -> dict[str, str]:
    """Save lightweight pre-contact and contact inspection frames for human QA."""
    saved: dict[str, str] = {}
    action_frames_dir = output_dir / "inspection_frames" / action.action_id
    contact_ms = action.contact_time_ms()

    for view in ("front", "side"):
        asset = action.cameras.get(view)
        if asset is None:
            continue
        video_path = action.resolve_camera_path(view, base_dir)
        if video_path is None or not video_path.is_file():
            continue

        offset = 0.0 if view == "front" else action.synchronization.offset_ms
        drift = 0.0 if view == "front" else action.synchronization.drift_ms_per_sec
        try:
            timestamps = frame_timestamps_ms(asset, offset_ms=offset, drift_ms_per_sec=drift)
        except ValueError:
            continue
        if len(timestamps) == 0:
            continue

        targets: dict[str, int] = {}
        if contact_ms is not None:
            pre_indices = np.where(timestamps < float(contact_ms))[0]
            if len(pre_indices) > 0:
                preferred = np.where(
                    (timestamps <= float(contact_ms) - 200.0) & (timestamps < float(contact_ms))
                )[0]
                targets["precontact"] = int(preferred[-1]) if len(preferred) > 0 else int(pre_indices[-1])
            targets["contact"] = int(np.argmin(np.abs(timestamps - float(contact_ms))))
        else:
            targets["precontact"] = int(len(timestamps) // 2)

        decoded = _decode_specific_frames(video_path, set(targets.values()))
        for label, f_idx in targets.items():
            frame = decoded.get(f_idx)
            if frame is None:
                continue
            dest = action_frames_dir / f"{view}_{label}.jpg"
            if _save_jpeg(frame, dest):
                saved[f"{view}_{label}"] = dest.relative_to(output_dir).as_posix()

    return saved


def audit_footage_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    backend: str = "mock",
    enable_dino: bool = False,
    yolo_weights: str | Path | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Run CricketFeatureExtractor across every action in a manifest and write audit_report.json.

    Mock and real backend reports are tagged explicitly with `backend`, `is_real_backend`, and
    `audit_scope` so deterministic mock checks are never conflated with real GPU footage audits.
    """
    if backend not in ("mock", "real"):
        raise ValueError(f"Unsupported backend {backend!r}; choose 'mock' or 'real'")

    manifest = Path(manifest_path)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_base_dir = resolve_manifest_base_dir(manifest, base_dir)
    actions = read_actions(manifest)

    extractor = CricketFeatureExtractor(
        backend=backend,
        enable_dino=enable_dino,
        yolo_weights=yolo_weights,
    )

    per_action: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    latencies_ms: list[float] = []

    overall_pose_covs: list[float] = []
    front_pose_covs: list[float] = []
    side_pose_covs: list[float] = []

    overall_bat_covs: list[float] = []
    front_bat_covs: list[float] = []
    side_bat_covs: list[float] = []

    overall_ball_covs: list[float] = []
    front_ball_covs: list[float] = []
    side_ball_covs: list[float] = []
    bat_longest_gaps: list[int] = []
    ball_longest_gaps: list[int] = []

    sync_ok_count = 0
    dual_camera_count = 0
    single_camera_count = 0
    sync_warning_actions = 0
    max_uncertainty_ms = 0.0

    for action in actions:
        sync_info = check_sync_quality(action)
        if sync_info["sync_ok"]:
            sync_ok_count += 1
        if sync_info["has_front"] and sync_info["has_side"]:
            dual_camera_count += 1
        else:
            single_camera_count += 1
        if sync_info["warnings"]:
            sync_warning_actions += 1
        max_uncertainty_ms = max(max_uncertainty_ms, float(action.synchronization.uncertainty_ms))

        inspection_frames = _save_inspection_frames(
            action,
            base_dir=resolved_base_dir,
            output_dir=out_dir,
        )

        start_t = time.perf_counter()
        try:
            seq = extractor.extract(
                action,
                base_dir=resolved_base_dir,
                horizon_ms=None,
                include_post_contact=False,
                collect_telemetry=False,
            )
            elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
            latencies_ms.append(elapsed_ms)

            has_front = "front" in action.cameras
            has_side = "side" in action.cameras
            f_pose = round(float((seq.masks["front_pose"] > 0).mean()), 4) if has_front else None
            s_pose = round(float((seq.masks["side_pose"] > 0).mean()), 4) if has_side else None
            f_bat = round(float((seq.masks["front_bat"] > 0).mean()), 4) if has_front else None
            s_bat = round(float((seq.masks["side_bat"] > 0).mean()), 4) if has_side else None
            f_ball = round(float((seq.masks["front_ball"] > 0).mean()), 4) if has_front else None
            s_ball = round(float((seq.masks["side_ball"] > 0).mean()), 4) if has_side else None

            overall_pose_covs.append(float(seq.input_quality.pose_coverage))
            overall_bat_covs.append(float(seq.input_quality.bat_coverage))
            overall_ball_covs.append(float(seq.input_quality.ball_coverage))
            any_bat = np.maximum(seq.masks["front_bat"] > 0, seq.masks["side_bat"] > 0).astype(np.float32)
            any_ball = np.maximum(seq.masks["front_ball"] > 0, seq.masks["side_ball"] > 0).astype(np.float32)
            bat_gap = _longest_missing_gap(any_bat)
            ball_gap = _longest_missing_gap(any_ball)
            bat_longest_gaps.append(bat_gap)
            ball_longest_gaps.append(ball_gap)
            if f_pose is not None:
                front_pose_covs.append(f_pose)
                front_bat_covs.append(f_bat if f_bat is not None else 0.0)
                front_ball_covs.append(f_ball if f_ball is not None else 0.0)
            if s_pose is not None:
                side_pose_covs.append(s_pose)
                side_bat_covs.append(s_bat if s_bat is not None else 0.0)
                side_ball_covs.append(s_ball if s_ball is not None else 0.0)

            per_action.append(
                {
                    "action_id": action.action_id,
                    "player_id": action.player.player_id,
                    "session_id": action.session_id,
                    "status": "ok",
                    "error": None,
                    "latency_ms": elapsed_ms,
                    "cameras": sorted(action.cameras.keys()),
                    "contact_ms": action.earliest_contact_time_ms(),
                    "num_steps": seq.num_steps,
                    "effective_lead_time_ms": seq.effective_lead_time_ms,
                    "bat_longest_gap": bat_gap,
                    "ball_longest_gap": ball_gap,
                    "pose_coverage_by_view": {
                        "overall": seq.input_quality.pose_coverage,
                        "front": f_pose,
                        "side": s_pose,
                    },
                    "bat_coverage_by_view": {
                        "overall": seq.input_quality.bat_coverage,
                        "front": f_bat,
                        "side": s_bat,
                    },
                    "ball_coverage_by_view": {
                        "overall": seq.input_quality.ball_coverage,
                        "front": f_ball,
                        "side": s_ball,
                    },
                    "input_quality": seq.input_quality.model_dump(mode="json"),
                    "sync_ok": sync_info["sync_ok"],
                    "sync_warnings": sync_info["warnings"],
                    "inspection_frames": inspection_frames,
                }
            )
        except Exception as error:
            elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
            failures.append({"action_id": action.action_id, "error": str(error)})
            per_action.append(
                {
                    "action_id": action.action_id,
                    "player_id": action.player.player_id,
                    "session_id": action.session_id,
                    "status": "failed",
                    "error": str(error),
                    "latency_ms": elapsed_ms,
                    "cameras": sorted(action.cameras.keys()),
                    "contact_ms": action.contact_time_ms(),
                    "num_steps": 0,
                    "effective_lead_time_ms": None,
                    "pose_coverage_by_view": {"overall": 0.0, "front": None, "side": None},
                    "bat_coverage_by_view": {"overall": 0.0, "front": None, "side": None},
                    "ball_coverage_by_view": {"overall": 0.0, "front": None, "side": None},
                    "input_quality": None,
                    "sync_ok": sync_info["sync_ok"],
                    "sync_warnings": sync_info["warnings"],
                    "inspection_frames": inspection_frames,
                }
            )

    if latencies_ms:
        latency_summary = {
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "mean": round(float(np.mean(latencies_ms)), 2),
            "max": round(float(np.max(latencies_ms)), 2),
        }
    else:
        latency_summary = {"p50": None, "p95": None, "mean": None, "max": None}

    succeeded = len(actions) - len(failures)
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend,
        "is_real_backend": backend == "real",
        "audit_scope": "real_video_gpu_audit" if backend == "real" else "deterministic_mock_verification",
        "enable_dino": bool(enable_dino),
        "yolo_weights": str(yolo_weights) if yolo_weights is not None else None,
        "manifest_path": str(manifest.resolve()),
        "base_dir": str(resolved_base_dir),
        "total_actions": len(actions),
        "succeeded_actions": succeeded,
        "failed_actions": len(failures),
        "extraction_failure_rate": round(len(failures) / max(len(actions), 1), 4),
        "latency_ms": latency_summary,
        "pose_coverage": {
            "overall_mean": _mean_or_none(overall_pose_covs),
            "front_mean": _mean_or_none(front_pose_covs),
            "side_mean": _mean_or_none(side_pose_covs),
        },
        "bat_track_coverage": {
            "overall_mean": _mean_or_none(overall_bat_covs),
            "front_mean": _mean_or_none(front_bat_covs),
            "side_mean": _mean_or_none(side_bat_covs),
        },
        "ball_track_coverage": {
            "overall_mean": _mean_or_none(overall_ball_covs),
            "front_mean": _mean_or_none(front_ball_covs),
            "side_mean": _mean_or_none(side_ball_covs),
        },
        "track_continuity": {
            "bat": _gap_summary(bat_longest_gaps),
            "ball": _gap_summary(ball_longest_gaps),
        },
        "sync_summary": {
            "dual_camera_actions": dual_camera_count,
            "single_camera_actions": single_camera_count,
            "sync_ok_count": sync_ok_count,
            "actions_with_sync_warnings": sync_warning_actions,
            "max_uncertainty_ms": round(max_uncertainty_ms, 2),
        },
        "failures": failures,
        "actions": per_action,
    }

    report_path = write_json(out_dir / "audit_report.json", report)
    report["report_path"] = str(report_path)
    return report
