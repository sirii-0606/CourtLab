"""Optional offline replay experiment. Never load these features for forecasting."""
import argparse
import json
import numpy as np

from cricketlab.batter_model import fit, predict
from cricketlab.followthrough import swing_features
from cricketlab.inference import CricketPredictor
from cricketlab.splits import assert_player_disjoint_splits
from cricketlab.storage import digest_file, read_actions, write_json
from scripts.extract_batter import BUNDLE, OUT, ROOT, TEST


def replay(path, impact, ext):
    swing = swing_features(path, impact, ext._get_detector(), ext._get_visual())
    if swing is None:
        return None
    finish, delta = np.split(swing,2)
    return np.stack([finish,delta])


def train(ext):
    parts = {k:read_actions(ROOT/(k+".jsonl")) for k in ("train","validation")}
    assert_player_disjoint_splits(parts)
    samples, validation = [], []
    for split, actions in parts.items():
        for a in actions:
            cam = a.cameras["side"]
            path = ROOT/cam.path
            use = "training" if split=="train" else "evaluation"
            if (a.split!=split or a.player.consent_status=="withdrawn" or
                    use not in a.player.permitted_use or digest_file(path)!=cam.sha256):
                raise ValueError(a.action_id)
            x = replay(path,a.contact_time_ms(),ext)
            print(a.action_id,x is not None,flush=True)
            if x is not None:
                row = dict(split=split, player_id=a.player.player_id.removeprefix("CS_"),
                           shot_type=a.labels.shot_type, action_id=a.action_id)
                (samples if split=="train" else validation).append((row,x))
    model = fit(samples)
    model["actions"] = np.array([r["action_id"] for r,x in samples])
    model["bundle"] = digest_file(BUNDLE)
    np.savez(OUT/"offline_replay.npz",**model)
    val = [dict(action_id=r["action_id"],truth=r["shot_type"],**predict(model,x)) for r,x in validation]
    write_json(OUT/"offline_validation.json",dict(training=len(samples),validation=val))


def evaluate(ext):
    from scripts.compare_batter import table, write_table, metric
    with np.load(OUT/"offline_replay.npz") as f:
        model = dict(f)
    if model["bundle"] != digest_file(BUNDLE):
        raise ValueError("Extractor changed")
    control = table(OUT/"base/results.csv")
    results = []
    for r in json.loads((TEST/"manifest.json").read_text())["items"]:
        key = r["clip_id"]
        path = TEST/r["video"]
        if digest_file(path)!=r["sha256"]:
            raise ValueError(key)
        impact = control[key].get("contact_ms")
        value = predict(model,replay(path,float(impact),ext)) if impact else {"status":"unresolved_impact"}
        results.append(dict(clip_id=key,truth=r["mapped_shot_type"],**value))
        print(key,value["status"],flush=True)
    write_table(OUT/"offline_replay.csv",results)
    print(metric(results,"raw_shot_type"),metric(results,"shot_type"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--enable-dino",required=True,action="store_true")
    p.add_argument("--external",action="store_true")
    args=p.parse_args()
    (evaluate if args.external else train)(CricketPredictor(BUNDLE).extractor)
