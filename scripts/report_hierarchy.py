"""Paired, development-only comparison of saved and retrained models."""
from pathlib import Path
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from scripts.summarize_development import probabilities, crossfit_temperature, metrics

ROOT = Path("runs/hierarchy")
SEEDS = (42, 43, 44)
MODES = ("original_ordinal", "original_hier", "expanded_ordinal", "expanded_hier")


def conditional_crossfit(z, y, players, *, fixed_lower=False):
    temp = np.ones_like(z)
    for player in np.unique(players):
        other = players != player
        for col, mask in enumerate((other, other & (y < 2))):
            if fixed_lower and col == 1:
                continue
            labs = (y[mask] == (2 if col == 0 else 1)).astype(float)
            if len(labs) < 4 or np.unique(labs).size != 2:
                continue
            def objective(t):
                scores = z[mask, col] / t
                return (np.logaddexp(0., scores) - labs * scores).mean()
            temp[~other, col] = minimize_scalar(objective, bounds=(.25, 5.), method="bounded").x
    good, acceptable = expit(z / temp).T
    return np.column_stack(((1-good)*(1-acceptable), (1-good)*acceptable, good))


def compare(h):
    old = json.loads(Path("runs/dev-diagnosis/logits.json").read_text())["rows"]
    train = [r["grade"] for r in old if r["split"] == "train" and r["horizon"] == h]
    med = np.median(train)
    data = {"previous": [r for r in old if r["split"] == "validation"]}
    for name in ("transfer_original", "transfer_expanded"):
        data[name] = json.loads((ROOT/f"{name}.json").read_text())
    for mode in MODES:
        for seed in SEEDS:
            key = f"{mode}_{seed}"
            data[key] = json.loads((ROOT/f"{key}.json").read_text())
    runs = {}
    for key, rows in data.items():
        rows = sorted([r for r in rows if r["horizon"] == h], key=lambda r: r["action"])
        identity = [(r["action"], r["player"], r["grade"]) for r in rows]
        if key == "previous":
            reference = identity
            if len(identity) != 16:
                raise ValueError("Expected 16 validation clips")
            y = np.array([r["grade"] for r in rows])
            players = np.array([r["player"] for r in rows])
        if identity != reference:
            raise ValueError(key)
        z = np.array([r["logits"] for r in rows])
        active = np.array([r["status"] == "prediction_available" for r in rows])
        if key == "previous":
            p = probabilities(z, np.array([r["temperature"] for r in rows]))
        else:
            p = np.array([[r["technique"][k] for k in ("poor","acceptable","good")] for r in rows])
        cross = (conditional_crossfit(z, y, players, fixed_lower=key.startswith("transfer"))
                 if "_hier_" in key or key.startswith("transfer") else
                 probabilities(z, crossfit_temperature(z, y, players)))
        runs[key] = (active, p, cross)
    common = np.logical_and.reduce([a for a, _, _ in runs.values()])
    report = {"common_count": int(common.sum()), "median": float(med),
              "baseline_mae": float(abs(y-med).mean()), "runs": {}}
    for key, (active, p, cross) in runs.items():
        entry = {"n":int(active.sum())}
        for mask_name, use in (("common", common), ("covered", active)):
            if not use.any():
                continue
            for label, probs in (("saved", p), ("crossfit", cross)):
                entry[mask_name+"_"+label] = metrics(y[use], probs[use], players[use], med)
        report["runs"][key] = entry
    print(h, "common",common.sum(), "full baseline",report["baseline_mae"])
    for name in ("previous", "transfer_original", "transfer_expanded", *MODES):
        group = [r for key,r in report["runs"].items() if key.startswith(name)]
        print(name,[r["n"] for r in group],np.mean([[r["covered_saved"]["mae"],
               r["covered_saved"]["baseline"],r["covered_saved"]["brier"],
               r["common_saved"]["mae"],r["common_crossfit"]["mae"],
               r["common_crossfit"]["baseline"]] for r in group],axis=0).round(4))
    return report


if __name__ == "__main__":
    results = {h:compare(h) for h in (200,300)}
    (ROOT/"comparison.json").write_text(json.dumps(results, indent=2))
