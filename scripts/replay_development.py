"""Replay the frozen development model on cached pre-impact features only."""
import json
from pathlib import Path

import torch
import numpy as np

from cricketlab.features import FeatureCache
from cricketlab.inference import CricketPredictor
from cricketlab.splits import assert_player_disjoint_splits
from cricketlab.storage import read_actions, write_json


def main():
    torch.set_num_threads(2)
    root = Path("runs/stage3-real-v2")
    manifests = Path("data/stage2/research_v2/manifests")
    parts = {s: read_actions(manifests / f"{s}.jsonl") for s in ("train", "validation")}
    assert_player_disjoint_splits(parts)
    predictor = CricketPredictor(root / "ablations/full_model_aux_dynamics.joblib")
    predictor.umap_model = None
    cache = FeatureCache(root / "feature_cache")
    rows = []
    missing = []
    for split, actions in parts.items():
        for action in actions:
            if action.split != split:
                raise ValueError("Unexpected partition")
            for h in (200, 300, 500):
                path = cache._cache_path(action, predictor.extractor, h)
                if not path.exists():
                    missing.append([split, h, action.action_id])
                    continue
                seq = cache._load(path, action, h)
                cutoff = action.earliest_contact_time_ms() - h
                if seq is None or not np.all(seq.frame_ends_ms < cutoff):
                    raise ValueError(f"Invalid cached prefix for {action.action_id}")
                out = predictor._run_sequence_tensors(seq)
                rec = predictor._build_record_at_step(sequence=seq, outputs=out,
                      step_index=seq.num_steps - 1, horizon_ms=h)
                rows.append(dict(split=split, player=action.player.player_id,
                    session=action.session_id, horizon=h, action=action.action_id,
                    grade=action.labels.technique.overall, status=rec.status.value,
                    logits=out["technique_logits"][-1].tolist(),
                    temperature=predictor._temperatures(h)["technique"],
                    quality=seq.input_quality.model_dump(mode="json")))
    write_json(Path("runs/dev-diagnosis/logits.json"), dict(rows=rows, missing=missing))
    print(len(rows), len(missing))


if __name__ == "__main__":
    main()
