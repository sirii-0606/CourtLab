"""Prepare blinded, scoreboard-masked review sheets and scene-cut audits for Stage 2 clips.

Handles both short 1-second IPL clips (22-30 frames -> every frame shown at 1-frame step)
and longer 4-10s CDV broadcast clips (100-250 frames -> overview + 1-frame-per-tile batter zoom
centered on the live delivery swing window, with scene-cut boundary detection).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cricketlab.storage import read_actions, write_json


def mask_scoreboard(frame: np.ndarray) -> np.ndarray:
    """Mask bottom broadcast scoreboard bar and top-corner score bugs for strict blinding."""
    out = frame.copy()
    h, w = out.shape[:2]
    # Bottom scoreboard strip (18% of height)
    out[int(h * 0.82) :, :] = 18
    # Top-left and top-right broadcaster/score bug corners (11% height x 24% width)
    out[: int(h * 0.11), : int(w * 0.24)] = 18
    out[: int(h * 0.11), int(w * 0.76) :] = 18
    return out


def detect_scene_cuts(frames_gray: list[np.ndarray], threshold: float = 34.0) -> list[int]:
    """Detect sharp broadcast camera cuts (indices where a new shot begins)."""
    cuts: list[int] = []
    for i in range(1, len(frames_gray)):
        diff = float(np.mean(np.abs(frames_gray[i].astype(np.float32) - frames_gray[i - 1].astype(np.float32))))
        if diff >= threshold:
            cuts.append(i)
    return cuts


def find_delivery_window(frames_bgr: list[np.ndarray], fps: float) -> dict[str, Any]:
    """Locate the main behind-bowler delivery segment and peak batter-swing frame index."""
    n = len(frames_bgr)
    small_gray = [cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    cuts = detect_scene_cuts(small_gray, threshold=24.0)

    # Build continuous segments [start, end)
    bounds = [0] + cuts + [n]
    segments = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] - bounds[i] >= 12]
    if not segments:
        segments = [(0, n)]

    # For short clips (<= 40 frames), the whole clip is the delivery
    if n <= 40:
        seg_start, seg_end = 0, n
    else:
        # Pick the earliest substantial segment (>= 25 frames = 1.0s) in the first 50% of the clip
        chosen = None
        for s, e in segments:
            if (e - s) >= 25 and s < int(n * 0.50):
                chosen = (s, e)
                break
        if chosen is None:
            chosen = max(segments, key=lambda pair: pair[1] - pair[0])
        seg_start, seg_end = chosen

    # Estimate peak batter-region motion strictly inside the live delivery window [0.4s .. 2.6s] after seg_start
    # (prevents post-shot fielders/celebrations/zoom-outs from hijacking the zoom center)
    search_lo = min(seg_start + max(8, int(fps * 0.4)), max(seg_start + 2, seg_end - 4))
    search_hi = min(seg_end - 3, seg_start + int(fps * 2.6))
    best_idx = seg_start + int(fps * 1.4)
    best_score = -1.0
    h0, w0 = small_gray[0].shape
    y1, y2 = int(h0 * 0.16), int(h0 * 0.62)
    x1, x2 = int(w0 * 0.30), int(w0 * 0.70)
    for idx in range(max(1, search_lo), max(2, search_hi)):
        full_diff = float(np.median(np.abs(small_gray[idx].astype(np.float32) - small_gray[idx - 1].astype(np.float32))))
        if full_diff > 10.0:
            continue  # skip broadcast zooms/cuts
        patch_cur = small_gray[idx][y1:y2, x1:x2].astype(np.float32)
        patch_prev = small_gray[idx - 1][y1:y2, x1:x2].astype(np.float32)
        roi_diff = float(np.mean(np.abs(patch_cur - patch_prev))) - full_diff
        if roi_diff > best_score:
            best_score = roi_diff
            best_idx = idx

    return {
        "total_frames": n,
        "fps": round(float(fps), 3),
        "cuts": cuts,
        "delivery_segment": [int(seg_start), int(seg_end)],
        "peak_batter_motion_frame": int(best_idx),
        "has_opening_cut": bool(seg_start > 0),
    }


def _crop_batter_zoom(frame: np.ndarray) -> np.ndarray:
    """Zoom into the central pitch + batter crease zone (preserving full body + bat arc)."""
    h, w = frame.shape[:2]
    # Standard broadcast pitch view: batter occupies center-upper to center-middle
    y1, y2 = int(h * 0.08), int(h * 0.78)
    x1, x2 = int(w * 0.22), int(w * 0.78)
    return frame[y1:y2, x1:x2]


def _annotate_tile(img: np.ndarray, label: str, tw: int, th: int) -> np.ndarray:
    tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (min(tw, 175), 22), (10, 10, 10), -1)
    cv2.putText(tile, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 255), 1, cv2.LINE_AA)
    return tile


def render_sheet(video_path: Path, action_id: str, out_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not decode frames from {video_path}")

    info = find_delivery_window(frames, fps)
    n = len(frames)
    seg_s, seg_e = info["delivery_segment"]
    peak = info["peak_batter_motion_frame"]
    frame_ms = 1000.0 / fps

    if n <= 35:
        # Short clip: show up to 25 frames at 1-frame step (5x5 grid), zoomed slightly on center with masked scoreboard
        tw, th = 270, 200
        start_f = max(0, (n - 25) // 2) if n > 25 else 0
        idxs = list(range(start_f, min(n, start_f + 25)))
        tiles = []
        for idx in idxs:
            masked = mask_scoreboard(frames[idx])
            t_start = int(round(idx * frame_ms))
            t_end = int(round((idx + 1) * frame_ms))
            tiles.append(_annotate_tile(masked, f"F{idx:02d} {t_start}-{t_end}ms", tw, th))
        while len(tiles) < 25:
            tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[r * 5 : (r + 1) * 5]) for r in range(5)])
        header = np.full((34, grid.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(
            header,
            f"{action_id} | SHORT CLIP ({n}f @ {fps:.1f}fps, 1f={frame_ms:.0f}ms) | FULL 1-FRAME SEQUENCE (SCOREBOARD MASKED)",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        canvas = np.vstack([header, grid])
    else:
        # Longer broadcast clip:
        # Top (2x5 = 10 overview tiles spanning seg_s .. seg_s + 3.2s)
        tw, th = 270, 175
        ov_end = min(n - 1, seg_s + int(fps * 3.2))
        if seg_e - seg_s >= int(fps * 1.5):
            ov_end = min(ov_end, seg_e - 1)
        ov_idxs = [int(round(x)) for x in np.linspace(seg_s, max(seg_s + 1, ov_end), 10)]
        ov_tiles = []
        for idx in ov_idxs:
            masked = mask_scoreboard(frames[idx])
            t_ms = int(round(idx * frame_ms))
            ov_tiles.append(_annotate_tile(masked, f"OV F{idx:03d} {t_ms}ms", tw, th))
        ov_grid = np.vstack([np.hstack(ov_tiles[:5]), np.hstack(ov_tiles[5:10])])

        # Bottom 20 consecutive zoomed tiles (~700-800ms window; step=2 for ~60fps containers)
        z_step = 2 if fps >= 45.0 else 1
        span = 20 * z_step
        z_start = max(seg_s, min(peak - span // 2, max(seg_s, min(n, seg_e) - span)))
        z_idxs = list(range(z_start, min(n, z_start + span), z_step))[:20]
        z_tiles = []
        for idx in z_idxs:
            masked = mask_scoreboard(frames[idx])
            zoomed = _crop_batter_zoom(masked)
            t_s = int(round(idx * frame_ms))
            t_e = int(round((idx + 1) * frame_ms))
            z_tiles.append(_annotate_tile(zoomed, f"Z F{idx:03d} {t_s}-{t_e}ms", tw, th))
        while len(z_tiles) < 20:
            z_tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
        z_grid = np.vstack([np.hstack(z_tiles[r * 5 : (r + 1) * 5]) for r in range(4)])

        header = np.full((34, ov_grid.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(
            header,
            f"{action_id} | {n}f @ {fps:.1f}fps | SEG [{seg_s}..{seg_e}] | TOP: OVERVIEW | BOTTOM: 1-FRAME ZOOM (SCOREBOARD MASKED)",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        divider = np.full((6, ov_grid.shape[1], 3), (40, 180, 240), dtype=np.uint8)
        canvas = np.vstack([header, ov_grid, divider, z_grid])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    info["action_id"] = action_id
    info["sheet_path"] = str(out_path)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    args = parser.parse_args()

    actions = read_actions(args.manifest)
    results = []
    for act in actions:
        vid_path = act.resolve_camera_path("side", args.base_dir) or act.resolve_camera_path("front", args.base_dir)
        if vid_path is None or not vid_path.is_file():
            raise FileNotFoundError(f"Missing video for {act.action_id}: {vid_path}")
        out_jpg = args.out_dir / f"{act.action_id}.jpg"
        info = render_sheet(vid_path, act.action_id, out_jpg)
        results.append(info)
    write_json(args.audit_out, {"total": len(results), "clips": results})
    opening_cuts = [r["action_id"] for r in results if r["has_opening_cut"]]
    print(f"Rendered {len(results)} blinded review sheets in {args.out_dir} (opening cuts flagged: {len(opening_cuts)})", flush=True)


if __name__ == "__main__":
    main()
