"""Generate blinded, timestamped contact-sheet frame strips for Stage 1 visual review."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from cricketlab.storage import read_actions


ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data" / "stage1_pilot"
MANIFEST = PILOT_DIR / "manifests" / "pilot_v1.jsonl"
SHEETS_DIR = PILOT_DIR / "frame_sheets"


def build_contact_sheet(video_path: Path, dest_path: Path, *, cols: int = 5, rows: int = 5) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_tiles = min(cols * rows, max(total, 1))
    if total <= n_tiles:
        indices = list(range(total))
    else:
        # Sample denser (20 tiles) across the first 75% (setup -> stride -> impact -> follow-through)
        # and 5 tiles across the final 25% so contact intervals achieve ~1-2 frame precision.
        split_frame = max(1, int(round(0.75 * (total - 1))))
        early = [int(round(i)) for i in np.linspace(0, split_frame, min(20, n_tiles))]
        late = [int(round(i)) for i in np.linspace(split_frame + 1, total - 1, max(1, n_tiles - len(early)))]
        indices = sorted(set(early + late))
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

    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")

    tile_w, tile_h = 320, 196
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
        # Mask the bottom 12% broadcast scoreboard strip to reduce outcome/runs bias during blinded review
        h_f, w_f = frm.shape[:2]
        blinded = frm.copy()
        strip_y = int(h_f * 0.88)
        blinded[strip_y:, :] = (20, 20, 20)

        resized = cv2.resize(blinded, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas[y0 + header_h : y0 + cell_h, x0 : x0 + tile_w] = resized

        start_ms = fidx * (1000.0 / fps)
        end_ms = (fidx + 1) * (1000.0 / fps)
        label = f"f={fidx:02d} | {start_ms:.0f}-{end_ms:.0f} ms"
        cv2.putText(
            canvas,
            label,
            (x0 + 8, y0 + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 245, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + cell_h - 1), (70, 80, 75), 1)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return {
        "video": video_path.name,
        "fps": round(fps, 2),
        "total_frames": total,
        "duration_ms": round(total * 1000.0 / fps, 1),
        "sampled_frames": len(indices),
        "sheet": str(dest_path),
    }


def main() -> None:
    actions = read_actions(MANIFEST)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    for idx, act in enumerate(actions, start=1):
        view = next(iter(act.cameras))
        vpath = act.resolve_camera_path(view, PILOT_DIR)
        dest = SHEETS_DIR / f"{act.action_id}.jpg"
        info = build_contact_sheet(vpath, dest)
        print(f"{idx:2d}. {act.action_id}: fps={info['fps']} frames={info['total_frames']} dur={info['duration_ms']}ms -> {dest.name}")


if __name__ == "__main__":
    main()
