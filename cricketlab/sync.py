"""Synchronized dual-camera timestamp alignment and calibration validation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .schemas import ActionRecord, CameraAsset, SyncRecord


@dataclass(frozen=True)
class AlignedStep:
    """One synchronized pre-contact timeline step referencing front and/or side frame indices."""

    step_index: int
    timestamp_ms: float
    front_frame_idx: int | None
    side_frame_idx: int | None
    front_time_ms: float | None
    side_time_ms: float | None
    sync_delta_ms: float | None


def frame_timestamps_ms(asset: CameraAsset, offset_ms: float = 0.0, drift_ms_per_sec: float = 0.0) -> np.ndarray:
    """Compute strictly monotonic action-clock start timestamps (ms) for every frame in a camera stream."""
    if asset.fps <= 0 or not math.isfinite(asset.fps):
        raise ValueError(f"Camera {asset.video_id!r} has invalid FPS {asset.fps!r}")
    if asset.frame_count < 1:
        raise ValueError(f"Camera {asset.video_id!r} has zero frames")
    indices = np.arange(asset.frame_count, dtype=np.float64)
    raw_ms = indices * (1000.0 / float(asset.fps))
    drift = (raw_ms / 1000.0) * float(drift_ms_per_sec)
    timestamps = raw_ms + float(offset_ms) + drift
    if len(timestamps) > 1 and not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"Non-monotonic timestamps computed for camera {asset.video_id!r}")
    return timestamps


def frame_end_timestamps_ms(asset: CameraAsset, offset_ms: float = 0.0, drift_ms_per_sec: float = 0.0) -> np.ndarray:
    """Compute frame end-timestamps `(idx + 1) * (1000 / fps)` to prevent partial-frame boundary leakage."""
    start_ts = frame_timestamps_ms(asset, offset_ms=offset_ms, drift_ms_per_sec=drift_ms_per_sec)
    frame_dt = (1000.0 / float(asset.fps)) * (1.0 + float(drift_ms_per_sec) / 1000.0)
    return start_ts + frame_dt


def align_action_timeline(
    action: ActionRecord,
    *,
    sample_fps: float = 30.0,
    max_timestamp_ms: float | None = None,
    strict_before_ms: float | None = None,
    max_pair_gap_ms: float = 60.0,
    use_frame_end_cutoff: bool = True,
) -> list[AlignedStep]:
    """Build a strictly causal, monotonic synchronized timeline across front and side cameras.

    Every selected frame in either camera is guaranteed to have action-clock timestamp
    <= step.timestamp_ms, <= max_timestamp_ms (if provided), and strictly < strict_before_ms
    using frame end-timestamps when `use_frame_end_cutoff=True`.
    """
    if sample_fps <= 0 or not math.isfinite(sample_fps):
        raise ValueError("sample_fps must be finite and positive")

    sync: SyncRecord = action.synchronization
    front = action.cameras.get("front")
    side = action.cameras.get("side")
    if front is None and side is None:
        raise ValueError(f"Action {action.action_id!r} has no camera assets")

    front_ts = frame_timestamps_ms(front, offset_ms=0.0) if front is not None else None
    front_end_ts = frame_end_timestamps_ms(front, offset_ms=0.0) if front is not None else None
    side_ts = (
        frame_timestamps_ms(side, offset_ms=sync.offset_ms, drift_ms_per_sec=sync.drift_ms_per_sec)
        if side is not None
        else None
    )
    side_end_ts = (
        frame_end_timestamps_ms(side, offset_ms=sync.offset_ms, drift_ms_per_sec=sync.drift_ms_per_sec)
        if side is not None
        else None
    )

    starts = []
    ends = []
    if front_ts is not None:
        starts.append(float(front_ts[0]))
        ends.append(float(front_ts[-1]))
    if side_ts is not None:
        starts.append(float(side_ts[0]))
        ends.append(float(side_ts[-1]))

    t_start = max(0.0, min(starts))
    t_end = max(ends)
    if max_timestamp_ms is not None:
        t_end = min(t_end, float(max_timestamp_ms))
    if strict_before_ms is not None:
        # Step strictly before contact boundary
        t_end = min(t_end, math.nextafter(float(strict_before_ms), -math.inf))

    if t_end < t_start:
        return []

    step_dt = 1000.0 / float(sample_fps)
    count = int(math.floor((t_end - t_start) / step_dt)) + 1
    grid = [t_start + i * step_dt for i in range(count) if t_start + i * step_dt <= t_end + 1e-6]
    if not grid:
        grid = [t_start]

    def latest_causal_frame(
        ts_array: np.ndarray | None,
        end_array: np.ndarray | None,
        target_ms: float,
    ) -> tuple[int | None, float | None]:
        if ts_array is None or len(ts_array) == 0:
            return None, None
        upper = target_ms
        if max_timestamp_ms is not None:
            upper = min(upper, float(max_timestamp_ms))
        idx = int(np.searchsorted(ts_array, upper, side="right")) - 1
        while idx >= 0 and strict_before_ms is not None:
            ref_ms = float(end_array[idx]) if (use_frame_end_cutoff and end_array is not None) else float(ts_array[idx])
            if ref_ms < float(strict_before_ms):
                break
            idx -= 1
        if idx < 0:
            return None, None
        chosen_ms = float(ts_array[idx])
        if target_ms - chosen_ms > max_pair_gap_ms:
            return None, None
        return idx, chosen_ms

    steps: list[AlignedStep] = []
    for target_ms in grid:
        if strict_before_ms is not None and target_ms >= strict_before_ms:
            continue
        f_idx, f_ms = latest_causal_frame(front_ts, front_end_ts, target_ms)
        s_idx, s_ms = latest_causal_frame(side_ts, side_end_ts, target_ms)
        if f_idx is None and s_idx is None:
            continue
        delta = abs(f_ms - s_ms) if (f_ms is not None and s_ms is not None) else None
        if steps and target_ms <= steps[-1].timestamp_ms:
            continue
        steps.append(
            AlignedStep(
                step_index=len(steps),
                timestamp_ms=round(float(target_ms), 3),
                front_frame_idx=f_idx,
                side_frame_idx=s_idx,
                front_time_ms=round(f_ms, 3) if f_ms is not None else None,
                side_time_ms=round(s_ms, 3) if s_ms is not None else None,
                sync_delta_ms=round(delta, 3) if delta is not None else None,
            )
        )
    return steps


def check_sync_quality(action: ActionRecord, max_uncertainty_ms: float = 40.0) -> dict:
    """Validate dual-camera synchronization metadata and frame-rate alignment."""
    front = action.cameras.get("front")
    side = action.cameras.get("side")
    sync = action.synchronization
    warnings: list[str] = []

    if front is None or side is None:
        warnings.append("Single-camera action; multi-view synchronization unavailable.")
    if sync.uncertainty_ms > max_uncertainty_ms:
        warnings.append(
            f"Sync uncertainty {sync.uncertainty_ms:.1f} ms exceeds threshold {max_uncertainty_ms:.1f} ms."
        )
    if not sync.verified:
        warnings.append("Camera synchronization offset has not been human-verified.")
    if front is not None and side is not None:
        fps_ratio = max(front.fps, side.fps) / max(min(front.fps, side.fps), 1e-6)
        if fps_ratio > 2.5:
            warnings.append(f"Large FPS mismatch between front ({front.fps:g}) and side ({side.fps:g}).")

    timeline = align_action_timeline(action, sample_fps=min(30.0, front.fps if front else side.fps))
    deltas = [step.sync_delta_ms for step in timeline if step.sync_delta_ms is not None]
    return {
        "action_id": action.action_id,
        "has_front": front is not None,
        "has_side": side is not None,
        "offset_ms": sync.offset_ms,
        "uncertainty_ms": sync.uncertainty_ms,
        "verified": sync.verified,
        "aligned_steps": len(timeline),
        "max_sync_delta_ms": round(max(deltas), 3) if deltas else None,
        "sync_ok": len(warnings) == 0,
        "warnings": warnings,
    }
