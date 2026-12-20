"""Isolated development runs. Never read the test partition or modify the reviewed manifests."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import shutil

import numpy as np

from cricketlab.features import CricketFeatureExtractor, FeatureCache
from cricketlab.inference import CricketPredictor
from cricketlab.splits import assert_player_disjoint_splits
from cricketlab.storage import read_actions, write_json
from cricketlab.training import fit_cricket_bundle, save_bundle
from scripts.compare_development import CACHE, WEIGHTS
from scripts.hierarchy_clips import DEV, ROOT

OUT = Path("runs/hierarchy")


def main(expanded):
    train, val = [read_actions(DEV / f"{s}.jsonl") for s in ("train", "validation")]
    if expanded:
        # These single-screen labels exist in memory for the sensitivity experiment only.
        with (ROOT/"screens.csv").open() as file:
            screens = {"IPL22_" + r["clip"]: r for r in csv.DictReader(file)}
        for a in read_actions(ROOT/"pending.jsonl"):
            a.labels.technique.overall = int(screens[a.action_id]["grade"])
            train.append(a)
    parts = {"train": train, "validation": val}
    assert_player_disjoint_splits(parts)
    ext = CricketFeatureExtractor(backend="real", enable_dino=True, yolo_weights=WEIGHTS)
    cache = FeatureCache(OUT/"features")
    original = FeatureCache(CACHE)
    prefixes = {}
    for split, actions in parts.items():
        for a in actions:
            if a.split != split:
                raise ValueError(a.action_id)
            a.labels.shot_type = "unknown"
            for h in (200, 300):
                path = cache._cache_path(a, ext, h)
                if not path.exists() and not a.action_id.startswith("IPL22_"):
                    shutil.copyfile(original._cache_path(a, ext, h), path)
                seq = cache._load(path, a, h)
                if seq is None or not seq.num_steps or not np.all(seq.frame_ends_ms < a.earliest_contact_time_ms() - h):
                    raise ValueError(f"Missing or unsafe prefix {a.action_id} at {h}")
                prefixes[a.action_id, h] = seq
    print(Counter(a.labels.technique.overall for a in train), flush=True)
    for seed in (42, 43, 44):
        for hierarchical in (True, False):
            name = ("expanded" if expanded else "original") + ("_hier" if hierarchical else "_ordinal")
            dest = OUT/f"{name}_{seed}.joblib"
            b = fit_cricket_bundle(train, val, backend="real", enable_dino=True,
                yolo_weights=WEIGHTS, feature_cache_dir=OUT/"features", seed=seed, hierarchical=hierarchical,
                horizons_ms=(200, 300), epochs=28, device="cpu",
                fps_options=dict(min_fps_100ms=50, min_fps_default=25))
            if any(b["extraction_failures"].values()):
                raise RuntimeError(b["extraction_failures"])
            b["research_only"] = True
            b["provisional_training_actions"] = [a.action_id for a in train if a.action_id.startswith("IPL22_")]
            predictor = CricketPredictor(save_bundle(dest, b, overwrite=True))
            predictor.umap_model = None
            rows = []
            for a in val:
                for h in (200, 300):
                    seq = prefixes[a.action_id, h]
                    out = predictor._run_sequence_tensors(seq)
                    rec = predictor._build_record_at_step(sequence=seq, outputs=out,
                        step_index=seq.num_steps-1, horizon_ms=h)
                    rows.append(dict(action=a.action_id, player=a.player.player_id, grade=a.labels.technique.overall,
                        horizon=h, status=rec.status.value, logits=out["technique_logits"][-1].tolist(),
                        technique=rec.technique, temperatures=predictor._temperatures(h)))
            write_json(dest.with_suffix(".json"), rows)
            print(name, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-provisional", action="store_true")
    main(parser.parse_args().include_provisional)
