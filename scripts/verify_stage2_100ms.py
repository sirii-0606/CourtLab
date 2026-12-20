"""Run the isolated synthetic 100 ms smoke test from the repository root."""
from hashlib import sha256
from pathlib import Path

from cricketlab.evaluation import evaluate_bundle
from cricketlab.features import slice_precontact_steps
from cricketlab.inference import CricketPredictor
from cricketlab.splits import assert_player_disjoint_splits
from cricketlab.storage import read_actions
from cricketlab.sync import frame_end_timestamps_ms
from cricketlab.training import fit_cricket_bundle, save_bundle


def main():
    root = Path("data/stage2/synthetic60")
    out = Path("runs/stage2-100ms")
    parts = {s: read_actions(root/"manifests"/f"{s}.jsonl") for s in ("train", "validation", "test")}
    print(assert_player_disjoint_splits(parts), flush=True)
    for split in parts.values():
        for action in split:
            if not action.player.player_id.startswith("SIM60_") or set(action.cameras) != {"front", "side"}:
                raise ValueError(action.action_id)
            steps, _ = slice_precontact_steps(action, horizon_ms=100, sample_fps=60, enforce_fps_floor=True)
            limit = action.earliest_contact_time_ms() - 100
            for view, cam in action.cameras.items():
                if cam.fps != 60 or sha256((root / cam.path).read_bytes()).hexdigest() != cam.sha256:
                    raise ValueError(cam.video_id)
                ends = frame_end_timestamps_ms(cam, action.synchronization.offset_ms if view == "side" else 0)
                indices = [getattr(step, f"{view}_frame_idx") for step in steps]
                used = [idx for idx in indices if idx is not None]
                if not used or used != sorted(used) or any(ends[idx] >= limit for idx in used):
                    raise ValueError(f"Invalid 100 ms prefix for {cam.video_id}")
    cache = out/"features"
    bundle = fit_cricket_bundle(parts["train"], parts["validation"], base_dir=root,
        horizons_ms=(100,), sample_fps=60, epochs=3, backend="mock", device="cpu",
        fps_options=dict(min_fps_100ms=50, min_fps_default=25), feature_cache_dir=cache)
    path = save_bundle(out/"synthetic.joblib", bundle, overwrite=True)
    result = evaluate_bundle(CricketPredictor(path), parts["test"], out, base_dir=root,
        horizons_ms=(100,), enforce_fps_floor=True, bootstrap_samples=50, feature_cache_dir=cache)
    stats = result["by_horizon"]["100"]
    fields = ("count", "available_count", "players", "coverage", "ood_rejection_rate",
              "insufficient_evidence_rate", "extraction_failures", "fps_below_floor_count")
    print({key: stats[key] for key in fields})
    if (stats["count"] != len(parts["test"]) or not stats["available_count"]
            or stats["extraction_failures"] or stats["fps_below_floor_count"]):
        raise RuntimeError("Synthetic 100 ms evaluation failed")


if __name__ == "__main__":
    main()
