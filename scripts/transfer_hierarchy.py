"""Freeze the previous auxiliary model and fit a conditional head on non-good training actions."""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from cricketlab.features import FeatureCache
from cricketlab.inference import CricketPredictor
from cricketlab.splits import assert_player_disjoint_splits, reserved_identities
from cricketlab.storage import read_actions, write_json
from cricketlab.training import save_bundle
from scripts.hierarchy_clips import DEV, ROOT
from scripts.train_hierarchy_study import OUT


def main():
    torch.set_num_threads(2)
    base = Path("runs/stage3-real-v2/ablations/full_model_aux_dynamics.joblib")
    predictor = CricketPredictor(base)
    predictor.umap_model = None
    cache = FeatureCache(OUT/"features")
    train, val = [read_actions(DEV/f"{s}.jsonl") for s in ("train", "validation")]
    extra = read_actions(ROOT/"pending.jsonl")
    assert_player_disjoint_splits({"train": train+extra, "validation": val})
    with (ROOT/"screens.csv").open() as f:
        grades = {"IPL22_"+r["clip"]:int(r["grade"]) for r in csv.DictReader(f)}
    samples = []
    hidden = []
    hook = predictor.net.technique_head.register_forward_pre_hook(
        lambda module, args: hidden.append(args[0][0,-1].detach().cpu().numpy().copy()))
    validation = []
    for a in train + extra + val:
        grade = grades.get(a.action_id, a.labels.technique.overall)
        if a.split == "train" and grade not in (0,1):
            continue
        for h in (200,300):
            seq = cache._load(cache._cache_path(a, predictor.extractor, h), a, h)
            if seq is None or not np.all(seq.frame_ends_ms < a.earliest_contact_time_ms() - h):
                raise ValueError(a.action_id)
            if a.split == "validation":
                validation.append((a, h, seq))
            elif a.split == "train":
                predictor._run_sequence_tensors(seq)
                samples.append((hidden.pop(), grade, a.action_id in grades))
            else:
                raise ValueError(a.split)
    hook.remove()
    # The second ordinal logit estimates good. Preserve that row as the new first branch.
    original = predictor.net.technique_head
    for expanded in (False, True):
        X, y = zip(*[(x,g) for x,g,new in samples if expanded or not new])
        X = np.asarray(X)
        scale = math.sqrt(X.shape[1])
        # Each action contributes two prefixes with a combined weight of one.
        head = LogisticRegression(C=1., max_iter=500).fit(X/scale, y, sample_weight=np.full(len(y), .5))
        b = predictor.bundle
        b["technique_mode"] = "hierarchical"
        b["research_only"] = True
        b["reserved_identities"] = reserved_identities(train + (extra if expanded else []), val)
        b["conditional_head_fit"] = {"source": str(base), "actions": len(y)//2,
                                     "method": "L2 logistic regression", "C": 1.0}
        b["provisional_training_actions"] = list(grades) if expanded else []
        b["umap"] = None
        b["state_dict"]["technique_head.weight"] = torch.stack((
            original.weight[1].detach(), torch.tensor(head.coef_[0]/scale, dtype=torch.float32)))
        b["state_dict"]["technique_head.bias"] = torch.tensor([original.bias[1].item(), float(head.intercept_[0])])
        name = "transfer_expanded" if expanded else "transfer_original"
        dest = save_bundle(OUT/f"{name}.joblib", b, overwrite=True)
        model = CricketPredictor(dest)
        rows = []
        for a, h, seq in validation:
            outputs = model._run_sequence_tensors(seq)
            rec = model._build_record_at_step(sequence=seq, outputs=outputs,
                step_index=seq.num_steps-1, horizon_ms=h)
            rows.append(dict(action=a.action_id, player=a.player.player_id, grade=a.labels.technique.overall,
                horizon=h, status=rec.status.value, logits=outputs["technique_logits"][-1].tolist(),
                technique=rec.technique, temperatures=model._temperatures(h)))
        write_json(dest.with_suffix(".json"), rows)
        print(name, len(y)//2, flush=True)


if __name__ == "__main__":
    main()
