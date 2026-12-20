"""Summarize existing development logits without touching holdout or changing live predictions."""
from pathlib import Path
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

ROOT = Path("runs/dev-diagnosis")


def crossfit_temperature(z, y, players):
    """Leave out the current batter when estimating the ordinal BCE temperature."""
    result = np.ones(len(y))
    for player in np.unique(players):
        fit = players != player
        if fit.sum() < 4 or np.unique(y[fit]).size < 2:
            continue
        levels = y[fit, None] > np.arange(2)

        def nll(t):
            scores = z[fit] / t
            return np.mean(np.logaddexp(0., scores) - levels * scores)

        result[~fit] = minimize_scalar(nll, bounds=(.25, 5.), method="bounded").x
    return result


def probabilities(z, temperature):
    ge = expit(z / temperature[:, None])
    ge[:, 1] = np.minimum(ge[:, 0], ge[:, 1])
    p = np.column_stack((1 - ge[:, 0], ge[:, 0] - ge[:, 1], ge[:, 1])).clip(1e-6, 1)
    return p / p.sum(axis=1, keepdims=True)


def conditional_prior(p, train_grades):
    """Diagnostic only. Keep P(good) and use training frequencies below good."""
    counts = np.bincount(train_grades, minlength=3)[:2]
    if not counts.sum():
        raise ValueError("No training evidence for non-good grades")
    out = p.copy()
    out[:, :2] = (1 - p[:, 2:]) * (counts / counts.sum())
    return out


def paired_interval(errors, players):
    """Paired difference in action MAE, resampling whole validation players."""
    groups = [errors[players == player] for player in np.unique(players)]
    sampled = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    totals = np.array([g.sum() for g in groups])[sampled].sum(1)
    counts = np.array([len(g) for g in groups])[sampled].sum(1)
    return np.quantile(totals / counts, [.025, .975]).round(4).tolist()


def metrics(y, p, players, median):
    expected = p @ np.arange(3)
    err = abs(expected - y)
    predicted = np.argmax(p, axis=1)
    baseline = abs(median - y)
    values = dict(mae=err.mean(), baseline=baseline.mean(),
                  brier=((p - np.eye(3)[y])**2).sum(1).mean(),
                  argmax_mae=abs(predicted - y).mean(),
                  player_mae=np.mean([err[players == v].mean() for v in np.unique(players)]))
    out = {key: round(float(value), 4) for key, value in values.items()}
    out["diff_vs_median_ci95"] = paired_interval(err - baseline, players)
    out["by_grade"] = {str(g): dict(n=int((y == g).sum()),
        mean_prediction=round(float(expected[y == g].mean()), 4),
        mae=round(float(err[y == g].mean()), 4)) for g in np.unique(y)}
    return out


def summarize(rows, horizon, common=None):
    train = [r for r in rows if r["horizon"] == horizon and r["split"] == "train"]
    val = [r for r in rows if r["horizon"] == horizon and r["split"] == "validation"]
    if not val:
        return None
    if any(r["grade"] not in (0, 1, 2) for r in train + val):
        raise ValueError("Expected the historical fully graded cohort")
    ty = np.array([r["grade"] for r in train])
    tz = np.array([r["logits"] for r in train])
    median = np.median(ty)
    train_mae = abs(probabilities(tz, np.ones(len(ty))) @ np.arange(3) - ty).mean()
    players = np.array([r["player"] for r in val])
    y = np.array([r["grade"] for r in val])
    z = np.array([r["logits"] for r in val])
    use = np.array([r["status"] == "prediction_available" and
                    (common is None or r["action"] in common) for r in val])
    result = dict(available=int(use.sum()), train_raw_mae=round(float(train_mae), 4),
                  temperature=val[0]["temperature"])
    if use.any():
        temps = {"saved": np.array([r["temperature"] for r in val]),
                 "crossfit": crossfit_temperature(z, y, players), "raw": np.ones(len(y))}
        for mode, temp in temps.items():
            result[mode] = metrics(y[use], probabilities(z, temp)[use], players[use], median)
        raw = probabilities(z, temps["raw"])[use]
        prior = conditional_prior(raw, ty)
        for mode, p in (("conditional_prior", prior), ("partial_shrinkage", (prior + raw) / 2)):
            result[mode] = metrics(y[use], p, players[use], median)
    return result


def main():
    names = ["logits"] + [f"{name}_{seed}" for name in ("control", "compact", "compact_mae")
                           for seed in (42, 43, 44)]
    runs = {name: json.loads((ROOT / f"{name}.json").read_text())["rows"] for name in names}
    report = {}
    for horizon in (200, 300, 500):
        relevant = {k: rows for k, rows in runs.items() if any(r["horizon"] == horizon for r in rows)}
        common = set.intersection(*[{r["action"] for r in rows if r["split"] == "validation"
            and r["horizon"] == horizon and r["status"] == "prediction_available"} for rows in relevant.values()])
        report[horizon] = {name: {"available": summarize(rows, horizon),
                                   "common": summarize(rows, horizon, common)}
                           for name, rows in relevant.items()}
        print(horizon, "ms, common actions", len(common))
        for name, entry in report[horizon].items():
            r = entry["available"]
            print(name, r["available"], r["train_raw_mae"], r["saved"]["mae"],
                  r["crossfit"]["mae"], r["crossfit"]["brier"], r["raw"]["mae"],
                  entry["common"]["crossfit"]["mae"])
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
