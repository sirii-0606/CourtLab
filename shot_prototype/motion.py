"""Sample a single-stroke clip and estimate its phases from the hitter's motion."""

from dataclasses import dataclass

import cv2
import numpy as np

from .extractor import ExtractionError


# Meta's MHR70 convention.
SHOULDERS = [5, 6]
ELBOWS = [7, 8]
HIPS = [9, 10]
KNEES = [11, 12]
ANKLES = [13, 14]
WRISTS = [62, 41]


@dataclass
class Sample:
    number: int
    frame: np.ndarray


@dataclass
class Detection:
    box: np.ndarray
    score: float


def sample_video(path, count):
    capture = cv2.VideoCapture(str(path))
    try:
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(frame_count) or frame_count < 6 or not np.isfinite(fps) or fps <= 0:
            raise ExtractionError("The stroke needs a readable video with FPS metadata and at least six frames")
        total = int(frame_count)
        wanted = set(np.linspace(0, total - 1, min(total, count), dtype=int))
        samples = []
        for number in range(total):
            if not capture.grab():
                break
            if number in wanted:
                ok, frame = capture.retrieve()
                if ok:
                    samples.append(Sample(number, frame))
        if len(samples) < 6:
            raise ExtractionError("Too few video frames could be decoded for phase estimation")
        return samples, fps
    finally:
        capture.release()


def box_metrics(a, b):
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    area_a, area_b = (a[2:] - a[:2]).prod(), (b[2:] - b[:2]).prod()
    overlap = intersection / max(area_a + area_b - intersection, 1)
    offset = np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2)
    return overlap, offset / max(a[3] - a[1], b[3] - b[1], 1)


def track_people(detections, max_gap=3):
    """Associate boxes one to one across short detector gaps."""
    tracks = []
    for index, boxes in enumerate(detections):
        matches = []
        for track_id, track in enumerate(tracks):
            previous = max(track)
            gap = index - previous
            if gap > max_gap:
                continue
            prev_box = track[previous].box
            prev_h = max(float(prev_box[3] - prev_box[1]), 1.0)
            for box_id, box in enumerate(boxes):
                box_h = max(float(box.box[3] - box.box[1]), 1.0)
                if min(prev_h, box_h) / max(prev_h, box_h) < 0.50:
                    continue
                overlap, offset = box_metrics(prev_box, box.box)
                if gap > 3 and (min(prev_h, box_h) / max(prev_h, box_h) < .65 or offset > .45 * gap):
                    continue
                if overlap >= 0.10 or offset <= 0.80 * gap:
                    gap_penalty = .05 * (gap - 1) if max_gap > 3 else 0.0
                    matches.append((overlap - offset / 2 - gap_penalty, track_id, box_id))
        assigned_tracks, assigned_boxes = set(), set()
        for _, track_id, box_id in sorted(matches, reverse=True):
            if track_id in assigned_tracks or box_id in assigned_boxes:
                continue
            tracks[track_id][index] = boxes[box_id]
            assigned_tracks.add(track_id)
            assigned_boxes.add(box_id)
        tracks.extend({index: box} for box_id, box in enumerate(boxes) if box_id not in assigned_boxes)
    return sorted(tracks, key=lambda track: (len(track), np.mean([d.score for d in track.values()])),
                  reverse=True)


def fill_single_sample_gaps(track, max_missing=1):
    """Interpolate interior boxes bracketed by detections of the same track."""
    boxes = {index: detection.box for index, detection in track.items()}
    indices = sorted(track)
    for before, after in zip(indices, indices[1:]):
        if after - before <= max_missing + 1:
            for index in range(before + 1, after):
                fraction = (index - before) / (after - before)
                boxes[index] = (1 - fraction) * boxes[before] + fraction * boxes[after]
    return sorted(boxes.items())


def track_activity(track, samples):
    """Estimate local image change within a track's consecutive boxes."""
    indices = sorted(track)
    changes = []
    for before, after in zip(indices, indices[1:]):
        first, second = track[before].box, track[after].box
        left, top = np.floor(np.minimum(first[:2], second[:2])).astype(int)
        right, bottom = np.ceil(np.maximum(first[2:], second[2:])).astype(int)
        patches = []
        for frame in (samples[before].frame, samples[after].frame):
            patch = frame[max(0, top):bottom, max(0, left):right]
            if not patch.size:
                break
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            patches.append(cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA))
        if len(patches) == 2:
            changes.append(float(cv2.absdiff(*patches).mean()))
    return float(np.median(changes)) if changes else 0.0


def track_image_motion(tracks, samples, *, max_missing=1):
    """Measure sustained upper-body motion above the frame-wide camera shift."""
    height, width = samples[0].frame.shape[:2]
    scale = min(1.0, 320 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    gray = [cv2.resize(cv2.cvtColor(sample.frame, cv2.COLOR_BGR2GRAY), size,
                       interpolation=cv2.INTER_AREA) for sample in samples]
    boxes = [dict(fill_single_sample_gaps(track, max_missing=max_missing)) for track in tracks]
    strengths = [[] for _ in tracks]
    for index, (before, after) in enumerate(zip(gray, gray[1:])):
        flow = cv2.calcOpticalFlowFarneback(before, after, None, .5, 2, 13, 2, 5, 1.1, 0)
        flow -= np.median(flow[::4, ::4], axis=(0, 1))
        magnitude = np.linalg.norm(flow, axis=2)
        for track, values in zip(boxes, strengths, strict=True):
            if index not in track or index + 1 not in track:
                continue
            a, b = track[index], track[index + 1]
            left, top = np.minimum(a[:2], b[:2]) * scale
            right, bottom = np.maximum(a[2:], b[2:]) * scale
            padding = .12 * (bottom - top)
            region = magnitude[max(0, int(top)):int(top + .75 * (bottom - top)) + 1,
                               max(0, int(left - padding)):int(right + padding) + 1]
            if region.size:
                values.append(float(np.percentile(region, 85)))
    return [float(np.percentile(values, 75)) if values else 0.0 for values in strengths]


def angle_cosine(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return np.clip(np.dot(a, b) / max(float(denominator), 1e-6), -1, 1)


def relative_wrists(joints):
    shoulders = joints[..., SHOULDERS, :].mean(axis=-2)
    torso = np.linalg.norm(shoulders - joints[..., HIPS, :].mean(axis=-2), axis=-1)
    if not np.isfinite(torso).all() or np.any(torso <= 1e-5):
        raise ExtractionError("SAM 3D Body returned a degenerate torso")
    scale = np.median(torso)
    return (joints[..., WRISTS, :] - shoulders[..., None, :]) / scale


def mechanics(joints):
    shoulders, elbows, wrists = joints[SHOULDERS], joints[ELBOWS], joints[WRISTS]
    hips, knees, ankles = joints[HIPS], joints[KNEES], joints[ANKLES]
    elbows_cos = [angle_cosine(a - b, c - b) for a, b, c in zip(shoulders, elbows, wrists, strict=True)]
    knees_cos = [angle_cosine(a - b, c - b) for a, b, c in zip(hips, knees, ankles, strict=True)]
    shoulders_to_hips = angle_cosine(shoulders[0] - shoulders[1], hips[0] - hips[1])
    return np.r_[elbows_cos, knees_cos, shoulders_to_hips, relative_wrists(joints).ravel()]


def wrist_speeds(joints, seconds):
    wrists = relative_wrists(joints)
    padded = np.pad(wrists, ((1, 1), (0, 0), (0, 0)), mode="edge")
    smooth = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4
    return np.linalg.norm(np.gradient(smooth, seconds, axis=0), axis=2)


def swing_excursion(poses, samples, contact, fps):
    """Measure coherent shoulder-relative arm travel around the estimated strike."""
    indices = [index for index in sorted(poses)
               if abs(samples[index].number - samples[contact].number) <= .30 * fps]
    wrists = relative_wrists(np.stack([poses[index]["pred_keypoints_3d"] for index in indices]))
    if len(wrists) < 3:
        return 0.0
    smooth = (wrists[:-2] + 2 * wrists[1:-1] + wrists[2:]) / 4
    distances = np.linalg.norm(np.diff(wrists, axis=0), axis=-1).sum(axis=0).clip(1e-6)
    # A real stroke travels across poses. A single pose jump and return adds
    # wrist speed but little displacement after smoothing.
    travel = np.linalg.norm(smooth[:, None] - smooth[None, :], axis=-1).max(axis=(0, 1))
    return float(np.max(travel * np.sqrt(np.minimum(travel / distances, 1))))


def stroke_phases(poses, samples, fps):
    """Find a contact proxy supported by nearby samples and the motion in the image."""
    indices = sorted(poses)
    if len(indices) < 6:
        raise ExtractionError("No hitter had six usable SAM 3D Body samples")
    seconds = np.asarray([samples[index].number / fps for index in indices])
    speed = wrist_speeds(np.stack([poses[index]["pred_keypoints_3d"] for index in indices]), seconds)
    projected = [poses[index].get("pred_keypoints_2d") for index in indices]
    evidence = speed
    if all(joints is not None and np.isfinite(joints).all() for joints in projected):
        try:
            image_speed = wrist_speeds(np.stack(projected), seconds)
        except ExtractionError:
            image_speed = speed
        # Retain some 3D evidence for swings toward the camera. Cap the image
        # contribution so a foreshortened or noisy projection cannot dominate.
        evidence = (speed + np.sqrt(speed * np.minimum(image_speed, 2 * speed))) / 2
    motion = ((evidence[:-2] + 2 * evidence[1:-1] + evidence[2:]) / 4).max(axis=1)
    first = max(2, len(indices) // 5)
    stop = min(len(indices) - 1, -(-4 * len(indices) // 5))
    contact = first + int(np.argmax(motion[first - 1:stop - 1]))
    preparation = 0
    load = contact // 2
    follow_through = (contact + len(indices)) // 2
    phase_indices = tuple(indices[i] for i in (preparation, load, contact, follow_through))
    return phase_indices, float(motion[contact - 1]), speed
