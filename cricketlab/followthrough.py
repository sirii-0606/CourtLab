"""Retrospective shot recognition only. Never called by the forecast or its extractor."""
import logging

import cv2
import numpy as np


def swing_features(path, impact_ms, detector, visual):
    """Independent tracker for this replay. Reject gaps and camera cuts."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            return None
        indices = [round((impact_ms + dt) * fps / 1000) for dt in (-560, -400, -240, -120, 80, 200, 320)]
        if indices[0] < 0 or len(set(indices)) != len(indices):
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
        box = None
        features = []
        for i in range(indices[0], indices[-1] + 1):
            if not cap.grab():
                break
            if i not in indices:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            if box is None:
                det = detector.detect(frame)
                if det.bat is None or det.batter is None:
                    continue
                box = det.batter.bbox_xyxy.copy()
                h = box[3] - box[1]
                box += np.array([-.18*h, -.12*h, .18*h, .06*h])
                anchor = frame
            # A fixed striker crop preserves footwork relative to the initial stance.
            # Drop large cuts rather than following another player.
            if cv2.absdiff(cv2.resize(anchor,(32,18)), cv2.resize(frame,(32,18))).mean() > 48:
                break
            features.append((i, visual.encode(frame, box).cls_vector))
        before = [v for i,v in features if i <= indices[3]]
        after = [v for i,v in features if i >= indices[4]]
        if not before or len(after) < 2:
            return None
        start, finish = np.mean(before, axis=0), np.mean(after, axis=0)
        return np.concatenate([finish, finish - start])
    finally:
        cap.release()


def rank_shots(vector, bank):
    x = (vector - bank["mean"]) @ bank["weights"]
    return sorted(zip(bank["labels"].tolist(), x.tolist()), key=lambda pair: -pair[1])



def replay_candidates(path, impact_ms, extractor, bank):
    """Return uncalibrated alternatives only. Never override the pre-contact prediction."""
    try:
        vector = swing_features(path, impact_ms, extractor._get_detector(), extractor._get_visual())
        if vector is not None:
            with np.load(bank, allow_pickle=False) as weights:
                return [name for name, _ in rank_shots(vector, weights)[:2]]
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error):
        logging.exception("Optional follow-through recognition failed")
    return []
