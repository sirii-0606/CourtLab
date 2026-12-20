"""Render 1-frame-per-tile zoomed impact-window contact sheets for Stage 1 Round 2.

Centers each 20-frame (1-frame step) strip around the blinded Round 1 reviewer interval
midpoint so reviewers inspect consecutive frames at native 1-frame resolution with
batter-centered zoom and scoreboard masking.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from cricketlab.storage import read_actions, read_json


ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data" / "stage1_pilot"
MANIFEST = PILOT_DIR / "manifests" / "pilot_v1.jsonl"
ZOOM_DIR = PILOT_DIR / "impact_sheets"


def build_zoom_sheet(
    video_path: Path,
    dest_path: Path,
    center_ms: float,
    *,
    cols: int = 5,
    rows: int = 4,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_tiles = min(cols * rows, max(total, 1))

    center_idx = int(round(center_ms * fps / 1000.0))
    start_idx = max(0, min(center_idx - (n_tiles // 2), max(total - n_tiles, 0)))
    indices = list(range(start_idx, min(start_idx + n_tiles, total)))
    needed = set(indices)

    frames: dict[int, np.ndarray] = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in needed:
            frames[idx] = frame
        idx += 1
    cap.release()

    tile_w, tile_h = 340, 220
    header_h = 24
    cell_h = tile_h + header_h
    actual_rows = int(np.ceil(len(indices) / cols))
    canvas = np.full((actual_rows * cell_h, cols * tile_w, 3), 24, dtype=np.uint8)

    for slot, fidx in enumerate(indices):
        r, c = divmod(slot, cols)
        y0, x0 = r * cell_h, c * tile_w
        frm = frames.get(fidx)
        if frm is None:
            continue
        h_f, w_f = frm.shape[:2]
        blinded = frm.copy()
        blinded[int(h_f * 0.88) :, :] = (20, 20, 20)
        # Mild center-upper pitch zoom (keep full batter, crease, and wicketkeeper/slips visible)
        cy0, cy1 = int(h_f * 0.04), int(h_f * 0.86)
        cx0, cx1 = int(w_f * 0.14), int(w_f * 0.86)
        crop = blinded[cy0:cy1, cx0:cx1]
        resized = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
        canvas[y0 + header_h : y0 + cell_h, x0 : x0 + tile_w] = resized

        start_ms = fidx * (1000.0 / fps)
        end_ms = (fidx + 1) * (1000.0 / fps)
        label = f"f={fidx:02d} | {start_ms:.0f}-{end_ms:.0f} ms"
        cv2.putText(
            canvas,
            label,
            (x0 + 8, y0 + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 240, 175),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + cell_h - 1), (80, 95, 85), 1)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return {
        "fps": round(fps, 2),
        "start_frame": indices[0],
        "end_frame": indices[-1],
        "count": len(indices),
    }


def main() -> None:
    actions = read_actions(MANIFEST)
    rev_a = {r["action_id"]: r for r in read_json(ROOT / "runs" / "stage1-pilot" / "subagent_a_biomech.json")["reviews"]}
    rev_b = {r["action_id"]: r for r in read_json(ROOT / "runs" / "stage1-pilot" / "subagent_b_control.json")["reviews"]}
    ZOOM_DIR.mkdir(parents=True, exist_ok=True)

    for idx, act in enumerate(actions, start=1):
        view = next(iter(act.cameras))
        vpath = act.resolve_camera_path(view, PILOT_DIR)
        iva = rev_a[act.action_id].get("contact_interval_ms") or [900, 1000]
        ivb = rev_b[act.action_id].get("contact_interval_ms") or [900, 1000]
        center_ms = 0.25 * (float(iva[0]) + float(iva[1]) + float(ivb[0]) + float(ivb[1]))
        dest = ZOOM_DIR / f"{act.action_id}_zoom.jpg"
        info = build_zoom_sheet(vpath, dest, center_ms)
        print(f"{idx:2d}. {act.action_id}: frames {info['start_frame']:02d}..{info['end_frame']:02d} (1-frame step, fps={info['fps']}) -> {dest.name}")


if __name__ == "__main__":
    main()
