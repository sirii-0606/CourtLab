"""CPU sensitivity study on historical development features. Never load the test split."""
from pathlib import Path
import numpy as np

from cricketlab.features import CricketFeatureExtractor, FeatureCache
from cricketlab.inference import CricketPredictor
from cricketlab.splits import assert_player_disjoint_splits
from cricketlab.storage import read_actions, write_json
from cricketlab.training import fit_cricket_bundle, save_bundle

ROOT = Path("runs/dev-diagnosis")
CACHE = Path("runs/stage3-real-v2/feature_cache")
WEIGHTS = ".models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt"


def main():
    manifests = Path("data/stage2/research_v2/manifests")
    parts = {s: read_actions(manifests / f"{s}.jsonl") for s in ("train", "validation")}
    assert_player_disjoint_splits(parts)
    ext = CricketFeatureExtractor(backend="real", enable_dino=True, yolo_weights=WEIGHTS)
    cache = FeatureCache(CACHE)
    prefixes = {}
    for split, actions in parts.items():
        for action in actions:
            if action.split != split:
                raise ValueError("Unexpected partition")
            action.labels.shot_type = "unknown"  # Failed review gate. Exclude this task entirely.
            for h in (200, 300):
                seq = cache._load(cache._cache_path(action, ext, h), action, h)
                if seq is None or not np.all(seq.frame_ends_ms < action.earliest_contact_time_ms() - h):
                    raise ValueError(f"Missing or unsafe pre-impact cache for {action.action_id}")
                prefixes[action.action_id, h] = seq
    for name, width, epochs, dropout, mae in (
        ("control", 96, 28, .15, 0.), ("compact", 32, 10, .35, 0.),
        ("compact_mae", 32, 10, .35, .5),
    ):
        for seed in (42, 43, 44):
            bundle = fit_cricket_bundle(parts["train"], parts["validation"], backend="real",
                enable_dino=True, yolo_weights=WEIGHTS, feature_cache_dir=CACHE, seed=seed,
                horizons_ms=(200, 300), epochs=epochs, hidden_dim=width, dropout=dropout,
                device="cpu", loss_weights={"expected_grade_mae": mae},
                fps_options=dict(min_fps_100ms=50, min_fps_default=25))
            if bundle["extraction_failures"] and any(bundle["extraction_failures"].values()):
                raise ValueError("Extraction failure")
            path = save_bundle(ROOT / f"{name}_{seed}.joblib", bundle, overwrite=True)
            model = CricketPredictor(path)
            model.umap_model = None
            rows = []
            for split, actions in parts.items():
                for a in actions:
                    for h in (200, 300):
                        seq = prefixes[a.action_id, h]
                        out = model._run_sequence_tensors(seq)
                        rec = model._build_record_at_step(sequence=seq, outputs=out,
                            step_index=seq.num_steps - 1, horizon_ms=h)
                        rows.append(dict(split=split, player=a.player.player_id, action=a.action_id,
                            session=a.session_id, horizon=h, grade=a.labels.technique.overall,
                            status=rec.status.value, logits=out["technique_logits"][-1].tolist(),
                            temperature=model._temperatures(h)["technique"]))
            write_json(path.with_suffix(".json"), dict(rows=rows))
            print(name, seed, flush=True)


if __name__ == "__main__":
    main()
