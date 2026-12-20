"""Cache strictly chronological frozen DINO features for the experimental classifier."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from cricketlab.inference import CricketPredictor
from cricketlab.storage import digest_file

OUT = Path("artifacts/batter-refresh")
ROOT = Path("data/batter_cohort")
TEST = Path("data/analysis_testset")
BUNDLE = Path("artifacts/cricket-real-pilot-84/ablations/full_model.joblib")


def extract(path, cutoff, detector, visual):
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(path))
    times, features, valid, latency = [], [], [], []
    box = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0 or not 0 < cutoff < np.inf:
            raise ValueError(path)
        stride = max(1, round(fps * .08))
        i = 0
        while i * 1000 / fps < cutoff - 1e-6:
            if not cap.grab():
                raise ValueError(f"Truncated video {path}")
            if i % stride == 0:
                ok, frame = cap.retrieve()
                vector = None
                if ok:
                    small = cv2.resize(frame, (32, 18))
                    if box is None:
                        det = detector.detect(frame)
                        if det.bat is not None and det.batter is not None:
                            box = np.array(det.batter.bbox_xyxy, dtype=float)
                            h = box[3] - box[1]
                            box += h * np.array([-.2, -.1, .2, .06])
                            anchor = small
                    if box is not None and cv2.absdiff(anchor, small).mean() <= 48:
                        vector = visual.encode(frame, box).cls_vector
                times.append(i*1000/fps)
                valid.append(vector is not None)
                if vector is not None:
                    features.append(vector)
                latency.append((time.perf_counter()-start)*1000)
            i += 1
    finally:
        cap.release()
    return dict(times=np.array(times), features=np.asarray(features), valid=np.array(valid, bool),
                latency=np.array(latency), cutoff=cutoff)


def cache(ext, path, key, sha, cutoff):
    if digest_file(path) != sha:
        raise ValueError(path)
    dst = OUT / "features" / (key + ".npz")
    if dst.exists():
        with np.load(dst) as z:
            if z["sha"] == sha and z["cutoff"] == cutoff and z["bundle"] == digest_file(BUNDLE):
                return
    data = extract(path, cutoff, ext._get_detector(), ext._get_visual())
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, **data, sha=sha, bundle=digest_file(BUNDLE))
    tmp.replace(dst)
    print(key, sum(data['valid']), len(data['times']), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--enable-dino", required=True, action="store_true")
    p.add_argument("--external", action="store_true")
    args = p.parse_args()
    (OUT / "features").mkdir(parents=True, exist_ok=True)
    ext = CricketPredictor(BUNDLE).extractor
    if args.external:
        control = {r["clip_id"]: r for r in map(json.loads, (OUT/"base/results.jsonl").read_text().splitlines())}
        for r in json.loads((TEST/"manifest.json").read_text())["items"]:
            key = r["clip_id"]
            result = control.get(key, {})
            if result.get("status") == "ok" and result["causal_ok"]:
                cache(ext, TEST/r["video"], key, r["sha256"], result["contact_ms"])
    else:
        for r in json.loads((ROOT/"index.json").read_text()):
            cache(ext, ROOT/r["video"], r["action_id"], r["sha256"], r["contact_ms"])


if __name__ == "__main__":
    main()
