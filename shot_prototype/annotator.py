"""Keyboard review and the agreed tennis labeling rubric."""

from pathlib import Path

import cv2

from .artifacts import read_reviews, write_json
from .extractor import ExtractionError


MECHANICS = {ord("1"): "sound", ord("2"): "borderline", ord("3"): "faulty", ord("0"): "unreadable"}
OUTCOMES = {ord("4"): "success", ord("5"): "failure", ord("6"): "unknown"}


def rubric_label(mechanics, outcome):
    if mechanics == "sound":
        return "good"
    if mechanics == "faulty":
        return "not_good"
    if mechanics == "borderline":
        return {"success": "good", "failure": "not_good"}.get(outcome, "skip")
    return "skip"


def annotate(clips, output, extractor=None, *, revisit=False):
    """Save each decision so quitting or restarting preserves reviewed clips."""
    output = Path(output)
    reviews = read_reviews(output) if output.exists() else {}
    try:
        for clip in clips:
            previous = reviews.get(clip.clip_id)
            if previous is not None and not revisit:
                continue
            phase_images = []
            if extractor is not None:
                try:
                    phase_images = extractor.phase_images(extractor.analyze(clip.path))
                except ExtractionError as error:
                    if previous is not None:
                        raise
                    reviews[clip.clip_id] = {"label": "skip", "mechanics": "unreadable", "outcome": "unknown",
                                             "error": str(error)}
                    write_json(output, reviews)
                    continue
            decision = review(clip, phase_images, previous)
            if decision is None:
                break
            reviews[clip.clip_id] = decision
            write_json(output, reviews)
    finally:
        cv2.destroyAllWindows()
    return reviews


def review(clip, phase_images=(), previous=None):
    capture = cv2.VideoCapture(str(clip.path))
    if not capture.isOpened():
        capture.release()
        if previous is not None:
            raise ExtractionError("Cannot reopen the previously reviewed video")
        return {"label": "skip", "mechanics": "unreadable", "outcome": "unknown",
                "error": "Cannot open video"}
    saved = previous or {}
    mechanics, outcome = saved.get("mechanics", "unreadable"), saved.get("outcome", "unknown")
    message = f"Saved label: {saved['label']}" if previous is not None else ""
    strip = make_phase_strip(phase_images) if phase_images else None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = capture.read()
                if not ok:
                    if previous is not None:
                        raise ExtractionError("Cannot decode the previously reviewed video")
                    return {"label": "skip", "mechanics": "unreadable", "outcome": "unknown",
                            "error": "Cannot decode video"}
            canvas = cv2.copyMakeBorder(cv2.resize(frame, (800, 450)), 149, 0, 0, 0,
                                        cv2.BORDER_CONSTANT, value=(24, 24, 24))
            lines = (
                clip.clip_id,
                f"Mechanics: {mechanics} (1 sound / 2 borderline / 3 faulty / 0 unreadable)",
                f"Outcome: {outcome} (4 success / 5 failure / 6 unknown) | g good / n not good / s skip / q quit",
                f"Expected hitter: {clip.hitter_side} court. Skip if the mesh follows the wrong player."
                if clip.hitter_side and strip is not None else "",
                f"Source: {clip.source_outcome}" if clip.source_outcome else "",
                message,
            )
            for index, line in enumerate(lines):
                cv2.putText(canvas, line, (10, 20 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (245, 245, 245), 1, cv2.LINE_AA)
            if strip is not None:
                canvas = cv2.vconcat([canvas, strip])
            cv2.imshow("Tennis annotation", canvas)
            key = cv2.waitKey(35) & 0xFF
            mechanics = MECHANICS.get(key, mechanics)
            outcome = OUTCOMES.get(key, outcome)
            if key == ord("q") or cv2.getWindowProperty("Tennis annotation", cv2.WND_PROP_VISIBLE) < 1:
                return None
            decision = {ord("g"): "good", ord("n"): "not_good", ord("s"): "skip"}.get(key)
            if decision is None:
                continue
            expected = rubric_label(mechanics, outcome)
            if decision == "skip" or decision == expected:
                return {"label": decision, "mechanics": mechanics, "outcome": outcome}
            message = f"Rubric suggests {expected}. Check mechanics and outcome."
    finally:
        capture.release()


def make_phase_strip(images):
    from .extractor import PHASES

    thumbnails = []
    for phase, image in zip(PHASES, images, strict=True):
        thumbnail = cv2.resize(image, (200, 114), interpolation=cv2.INTER_AREA)
        thumbnail = cv2.copyMakeBorder(thumbnail, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        text = "estimated contact" if phase == "contact" else phase.replace("_", " ")
        cv2.putText(thumbnail, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (245, 245, 245), 1, cv2.LINE_AA)
        thumbnails.append(thumbnail)
    return cv2.hconcat(thumbnails)
