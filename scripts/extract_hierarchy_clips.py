"""Extract only new training prefixes with the original frozen real backend."""
from pathlib import Path
import time
import numpy as np
from cricketlab.features import CricketFeatureExtractor, FeatureCache
from cricketlab.storage import read_actions, write_json
from scripts.compare_development import WEIGHTS
from scripts.hierarchy_clips import ROOT


def main():
    ext = CricketFeatureExtractor(backend="real", enable_dino=True, yolo_weights=WEIGHTS)
    cache = FeatureCache(Path("runs/hierarchy/features"))
    report = []
    for action in read_actions(ROOT/"pending.jsonl"):
        if action.split != "train":
            raise ValueError("Unexpected partition")
        for h in (200, 300):
            started = time.monotonic()
            cached = cache._cache_path(action, ext, h).exists()
            seq = cache.get_or_extract(action, ext, base_dir=Path("."), horizon_ms=h)
            if not np.all(seq.frame_ends_ms < action.earliest_contact_time_ms() - h):
                raise ValueError("Invalid causal prefix")
            report.append(dict(action=action.action_id, horizon=h, frames=seq.num_steps,
                seconds=time.monotonic()-started, cached=cached,
                quality=seq.input_quality.model_dump(mode="json")))
            write_json(Path("runs/hierarchy/extraction.json"), report)
            print(action.action_id, h, seq.num_steps, seq.input_quality.pose_coverage, flush=True)


if __name__ == "__main__":
    main()
