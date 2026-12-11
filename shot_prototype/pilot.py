"""Save real-video audit frames and diagnostics without training a head."""

from pathlib import Path
from time import monotonic

import cv2

from .artifacts import atomic_write, write_json
from .extractor import ExtractionError, PHASES
from .motion import track_activity


def save_image(path, frame):
    def write(temporary):
        if not cv2.imwrite(str(temporary), frame):
            raise OSError(f"Could not save {path}")
    atomic_write(path, write)


def inspect_video(extractor, video, output, detector_only=False, expected_contact=None):
    output = Path(output)
    if detector_only:
        tracking = extractor.prepare_tracking(video, allow_empty=True)
        samples, tracks = tracking.samples, tracking.tracks
        diagnostics = {"video": str(video), "mode": "detector_only", "fps": tracking.fps, "frames": [],
                       "track_lengths": [len(track) for track in tracks], "tiled_detection": tracking.tiled_detection,
                       "foreground_search": tracking.foreground_search,
                       "track_activity": [track_activity(track, samples) for track in tracks],
                       "hitter_candidates": list(tracking.active_tracks)}
        for index, sample in enumerate(samples):
            frame = sample.frame.copy()
            people = []
            for track_id, track in enumerate(tracks):
                if index not in track:
                    continue
                detection = track[index]
                x1, y1, x2, y2 = detection.box.round().astype(int)
                color = (40, 220, 160) if track_id in diagnostics["hitter_candidates"] else (170, 170, 170)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"Track {track_id}", (x1, max(18, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                people.append({"track": track_id, "box": detection.box.tolist(), "score": detection.score})
            diagnostics["frames"].append({"frame": sample.number, "people": people})
            save_image(output / f"frame_{sample.number:06d}.jpg", frame)
    else:
        analysis = extractor.analyze(video)
        diagnostics = {"video": str(video), "mode": "sam_body", **analysis.diagnostics(expected_contact)}
        for phase, frame in zip(PHASES, extractor.phase_images(analysis), strict=True):
            save_image(output / f"{phase}.jpg", frame)
    write_json(output / "inspection.json", diagnostics)
    return diagnostics


def audit_pose_manifest(extractor, clips, output):
    import torch

    output = Path(output)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    results = []
    peak = None
    for index, clip in enumerate(clips):
        started = monotonic()
        directory = output / f"{index:06d}"
        row = {"clip_id": clip.clip_id, "camera": clip.camera, "stroke_type": clip.stroke_type}
        if clip.hitter_side is not None:
            row["expected_hitter_side"] = clip.hitter_side
        try:
            report = inspect_video(extractor, clip.path, directory, expected_contact=clip.contact_frame)
            row.update(status="ok", inspection=str(directory / "inspection.json"),
                       pose_frames=len(report["tracked_pose_frames"]), phase_frames=report["phase_frames"])
            if "contact_error_frames" in report:
                row["contact_error_frames"] = report["contact_error_frames"]
        except (ExtractionError, OSError, cv2.error) as error:
            row.update(status="extraction_failure", error=str(error))
        row["seconds"] = round(monotonic() - started, 2)
        results.append(row)
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None
        write_json(output / "summary.json", {"clips": results, "gpu_peak_allocated_mib": peak})
    return {"audited": len(results), "successful": sum(row["status"] == "ok" for row in results),
            "summary": str(output / "summary.json"), "gpu_peak_allocated_mib": peak}
