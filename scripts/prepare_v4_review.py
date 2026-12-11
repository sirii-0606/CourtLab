"""Prepare a batch of broadcast contact sheets with the outcome cues hidden."""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

import cv2
import numpy as np

from shot_prototype.artifacts import read_reviews, write_json
from shot_prototype.pilot import save_image


def next_batch(rows, reviewed, limit):
    groups = defaultdict(list)
    for row in rows:
        if row["clip_id"] not in reviewed:
            groups[row["group"]].append(row)
    priority = {"f3set:unforced-err": 0, "f3set:forced-err": 1, "snp:no_bounce_after_last_shot": 2}
    queues = deque(deque(sorted(groups[group], key=lambda row: (
        priority.get(row["source_outcome"], 3), row["clip_id"]
    ))) for group in sorted(groups))
    batch = []
    while queues and len(batch) < limit:
        queue = queues.popleft()
        batch.append(queue.popleft())
        if queue:
            queues.append(queue)
    return batch


def review_strip(path, contact_frame, index, stroke):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            decoded, frame = capture.read()
            if not decoded:
                break
            frames.append(cv2.resize(frame, (256, 144)))
    finally:
        capture.release()
    if len(frames) < 6 or not 0 <= contact_frame < len(frames):
        raise ValueError("Cannot decode the stroke around its source contact frame")

    offsets = (-9, -4, 0, 4, 9)
    indices = np.clip(np.asarray(offsets) + contact_frame, 0, len(frames) - 1)
    window = frames[max(0, contact_frame - 5):contact_frame + 6]
    motion = np.ptp([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in window], axis=0).astype(np.float32)
    # Suppress the far court and common scorebug locations. The full frame is
    # shown alongside the crop so the reviewer can reject an incorrect focus.
    motion[:60] = 0
    motion[:, :15] = motion[:, 241:] = 0
    motion[122:, :61] = motion[122:, 210:] = 0
    density = cv2.boxFilter(motion, -1, (23, 23))
    y, x = np.unravel_index(density.argmax(), density.shape)
    left = int(np.clip(x, 48, 208)) - 48
    top = int(np.clip(y, 49, 111)) - 33
    crops = [cv2.resize(frames[i][top:top + 66, left:left + 96], (156, 108), interpolation=cv2.INTER_CUBIC)
             for i in indices]
    court = cv2.resize(frames[contact_frame], (192, 108))
    cv2.rectangle(court, (round(left * .75), round(top * .75)),
                  (round((left + 96) * .75), round((top + 66) * .75)), (140, 140, 0), 1)
    strip = cv2.copyMakeBorder(cv2.hconcat([court, *crops]), 23, 0, 0, 0, cv2.BORDER_CONSTANT,
                               value=(26, 26, 26))
    cv2.putText(strip, f"{index:03}  {stroke}  |  Court and five timed views around contact",
                (8, 16), cv2.FONT_HERSHEY_SIMPLEX, .49, (240, 240, 240), 1, cv2.LINE_AA)
    return strip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=60)
    args = parser.parse_args()
    if args.limit < 1 or args.output.exists():
        parser.error("Use a positive limit and a new batch output directory")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    reviewed = read_reviews(args.reviews)
    batch = next_batch(rows, reviewed, args.limit)
    sheets = []
    index, failures = {}, {}
    for row in batch:
        clip_id = row["clip_id"]
        try:
            strip = review_strip(args.manifest.parent / row["path"], row["contact_frame"], len(index),
                                 row["stroke_type"])
        except (ValueError, cv2.error) as error:
            failures[clip_id] = str(error)
            continue
        sheet = f"sheet-{len(index) // 6:03}.jpg"
        index[len(index)] = {"clip_id": clip_id, "sheet": sheet}
        sheets.append(strip)
        if len(sheets) == 6:
            save_image(args.output / sheet, cv2.vconcat(sheets))
            sheets.clear()
    if sheets:
        save_image(args.output / sheet, cv2.vconcat(sheets))
    write_json(args.output / "index.json", {"manifest": str(args.manifest), "rows": index, "failures": failures})
    print(f"Prepared {len(index)} clips for mechanics review with {len(failures)} decode failures")


if __name__ == "__main__":
    main()
