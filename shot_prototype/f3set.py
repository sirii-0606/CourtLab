"""Cut single-stroke clips from locally available F³Set source matches."""

from collections import defaultdict
import json
from math import isfinite
from pathlib import Path

import cv2

from .artifacts import atomic_write, write_json
from .extractor import ExtractionError


def shot_jobs(annotations, before, after):
    development, held_out = defaultdict(dict), defaultdict(dict)
    for published in ("train", "val", "test"):
        destination = held_out if published == "test" else development
        path = Path(annotations) / f"{published}.json"
        for rally in json.loads(path.read_text(encoding="utf-8")):
            video = rally["video"]
            match, start, end = video.rsplit("_", 2)
            if not match or Path(match).name != match or "\\" in match:
                raise ValueError(f"Invalid F³Set source match ID {match!r}")
            fps, start, end = float(rally["fps"]), int(start), int(end)
            if not isfinite(fps) or fps <= 0 or start < 0 or end <= start:
                raise ValueError(f"Invalid annotation timeline for {video}")
            events = sorted(rally["events"], key=lambda event: event["frame"])
            frames = [int(event["frame"]) for event in events]
            for index, event in enumerate(events):
                frame = frames[index]
                if not 0 <= frame < end - start:
                    raise ValueError(f"F³Set contact lies outside annotated video {video}")
                first = max(0, frame - round(fps * before))
                stop = min(end - start, frame + round(fps * after) + 1)
                if index:
                    first = max(first, (frames[index - 1] + frame) // 2 + 1)
                if index + 1 < len(frames):
                    stop = min(stop, (frame + frames[index + 1]) // 2 + 1)
                side, _, action, hand, technique, *_ = event["label"].split("_")
                clip_id = f"f3set-{match}-{start + frame}"
                detail = {
                    "clip_id": clip_id, "group": f"f3set:{match}", "camera": "broadcast",
                    "stroke_type": action if action != "stroke" or technique == "-" else technique,
                    "athlete_id": rally.get(f"{side}_name"), "stroke_id": clip_id,
                    "source_outcome": event.get("outcome"), "label": None,
                    "contact_frame": frame - first, "start": start + first, "stop": start + stop,
                    "source_contact": start + frame, "fps": fps,
                }
                previous = destination[match].setdefault(clip_id, detail)
                if previous != detail:
                    raise ValueError(f"Conflicting annotations for F³Set stroke {clip_id}")
    overlap = development.keys() & held_out.keys()
    if overlap:
        raise ValueError(f"Published F³Set splits share a source match: {min(overlap)}")
    return {"train": development, "test": held_out}


def cut_video(capture, job, fps, target):
    start, stop = job["start"], job["stop"]
    if stop - start < 6 or not start <= job["source_contact"] < stop:
        raise ExtractionError("The annotated contact window is too short")
    if stop > capture.get(cv2.CAP_PROP_FRAME_COUNT):
        raise ExtractionError("The annotated contact window extends beyond the source file")
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
        raise ExtractionError("Could not seek to the annotated frame")
    ok, first = capture.read()
    if not ok:
        raise ExtractionError("Could not decode the first frame of the stroke")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        if not writer.isOpened():
            raise ExtractionError("OpenCV could not write the output MP4")
        writer.write(first)
        for _ in range(start + 1, stop):
            ok, frame = capture.read()
            if not ok:
                raise ExtractionError("The source ended inside the annotated stroke")
            writer.write(frame)
    finally:
        writer.release()


def prepare_f3set(annotations, videos, output, before=0.6, after=0.5, max_per_match=None):
    if not all(isfinite(value) and value > 0 for value in (before, after)):
        raise ValueError("Before and after durations must be positive")
    if max_per_match is not None and max_per_match < 1:
        raise ValueError("--max-per-match must be positive")
    videos, output = Path(videos), Path(output)
    jobs = shot_jobs(annotations, before, after)
    summary = {}
    for split, matches in jobs.items():
        rows, missing, failures = [], [], []
        for match, entries in sorted(matches.items()):
            path = videos / f"{match}.mp4"
            if not path.is_file():
                missing.append(path.name)
                continue
            capture = cv2.VideoCapture(str(path))
            try:
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                for job in sorted(entries.values(), key=lambda entry: entry["source_contact"])[:max_per_match]:
                    try:
                        if not isfinite(fps) or abs(fps - job["fps"]) > 0.05:
                            raise ExtractionError(f"Source FPS {fps:g} must match annotated FPS {job['fps']:g}")
                        relative = Path("clips") / split / f"{job['clip_id']}.mp4"
                        atomic_write(output / relative, lambda temporary: cut_video(capture, job, fps, temporary))
                    except (ExtractionError, OSError, cv2.error) as error:
                        failures.append({"clip_id": job["clip_id"], "error": str(error)})
                        continue
                    rows.append({**job, "path": relative.as_posix()})
            finally:
                capture.release()
        manifest = output / f"{split}.jsonl"
        if rows:
            atomic_write(manifest, lambda path: path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            ))
        elif manifest.exists():
            raise ValueError(f"No new {split} clips were prepared. Choose a new output directory.")
        summary[split] = {"prepared": len(rows), "manifest": str(manifest) if rows else None,
                          "missing_source_matches": missing, "extraction_failures": failures}
    write_json(output / "preparation.json", summary)
    return summary
