"""Train and evaluate an isolated candidate. No dashboard bundle is changed."""
import argparse
from collections import Counter
import json
import numpy as np

from cricketlab.batter_model import fit, predict, prefix
from cricketlab.storage import read_actions, digest_file, write_json
from cricketlab.splits import assert_player_disjoint_splits
from scripts.extract_batter import ROOT, OUT, BUNDLE


def load_features(key, sha, cutoff, bundle):
    with np.load(OUT/"features"/(key+".npz")) as cached:
        data = dict(cached)
    if data["sha"] != sha or data["bundle"] != bundle or data["cutoff"] != cutoff:
        raise ValueError("Stale features for "+key)
    if (data["times"] >= cutoff).any() or data["valid"].sum() != len(data["features"]):
        raise ValueError("Invalid feature cache for "+key)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--enable-dino", action="store_true", required=True)
    parser.parse_args()
    partitions = {k:read_actions(ROOT/(k+".jsonl")) for k in ("train","validation")}
    assert_player_disjoint_splits(partitions)
    rows = {r["action_id"]:r for r in json.loads((ROOT/"index.json").read_text())}
    bundle = digest_file(BUNDLE)
    samples, validation, skipped = [], [], []
    for split, actions in partitions.items():
        for a in actions:
            use = "training" if split == "train" else "evaluation"
            if a.player.consent_status == "withdrawn" or use not in a.player.permitted_use:
                raise ValueError("Use not permitted for "+a.action_id)
            r = rows[a.action_id]
            if r["sha256"] != a.cameras["side"].sha256 or r["shot_type"] != a.labels.shot_type:
                raise ValueError("Inconsistent manifest for "+a.action_id)
            if (r["split"], "CS_"+r["player_id"], "CS_"+r["match"]) != (split,a.player.player_id,a.session_id):
                raise ValueError(a.action_id)
            data = load_features(a.action_id, r["sha256"], a.events["bat_ball_contact"].timestamp_ms, bundle)
            x, audit = prefix(data, 0)
            if x is None:
                skipped.append(dict(action_id=a.action_id, split=split, **audit))
                continue
            r["outcome"] = a.labels.outcome.outcome_class
            (samples if split == "train" else validation).append((r,x))
    model = fit(samples)
    model["bundle"] = bundle
    model["actions"] = np.array([r["action_id"] for r,x in samples])
    np.savez(OUT/"candidate.npz", **model)
    scores = [dict(action_id=r["action_id"], expected=r["shot_type"], runs_class=r["outcome"],
                   **predict(model,x)) for r,x in validation]
    summary = dict(train=len(samples), players=dict(Counter(r["player_id"] for r,x in samples)),
                   shots=dict(Counter(r["shot_type"] for r,x in samples)),
                   runs=dict(Counter(r["outcome"] for r,x in samples)), excluded=skipped,
                   validation=len(scores), correct=sum(s["expected"]==s["raw_shot_type"] for s in scores),
                   run_correct=sum(s["runs_class"]==s["raw_outcome"] for s in scores))
    print(summary)
    write_json(OUT/"training.json",dict(**summary, predictions=scores))


if __name__ == "__main__":
    main()
