"""Compare detailed validation metrics for the top 3 frozen candidates (NEVER reads test.jsonl)."""

from __future__ import annotations

from pathlib import Path
from cricketlab.evaluation import (
    _median_prior_rows,
    _prior_prediction_rows,
    compare_models_paired,
    summarize_horizon_predictions,
)
from cricketlab.features import FeatureCache
from cricketlab.inference import CricketPredictor
from cricketlab.storage import read_actions

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    train = read_actions(ROOT / "data/human_v1/splits/train.jsonl")
    val = read_actions(ROOT / "data/human_v1/splits/validation.jsonl")
    cache = FeatureCache(ROOT / "runs/human_v1/feature_cache")
    med = {h: _median_prior_rows(train, val, h) for h in (200, 300, 500)}
    prior = {h: _prior_prediction_rows(train, val, h) for h in (200, 300, 500)}

    for cid in ("C01_reg_base5_tcn_ord", "C06_reg_batball_tcn_hier_mae", "C07_reg_batball_gru_hier_mae"):
        p = ROOT / "runs/human_v1/val_tuning" / f"{cid}_s42.joblib"
        pred = CricketPredictor(p)
        print(f"\n=== {cid} (seed=42) ===")
        for h in (200, 300, 500):
            rows = []
            for a in val:
                seq = cache.get_or_extract(a, pred.extractor, base_dir=ROOT, horizon_ms=h)
                pr = pred.predict_sequence(seq, horizon_ms=h)
                rows.append(
                    {
                        "action_id": a.action_id,
                        "player_id": a.player.player_id,
                        "session_id": a.session_id,
                        "horizon_ms": h,
                        "status": pr.status.value,
                        "truth": {
                            "technique": a.labels.technique.overall,
                            "contact": a.labels.contact.contact_class,
                            "shot_type": a.labels.shot_type,
                            "outcome": a.labels.outcome.outcome_class,
                        },
                        "prediction": pr.model_dump(mode="json"),
                    }
                )
            sm = summarize_horizon_predictions(rows, bootstrap_samples=400, seed=42)
            pm = compare_models_paired(rows, med[h], bootstrap_samples=400, seed=42)
            pp = compare_models_paired(rows, prior[h], bootstrap_samples=400, seed=42)
            t = sm["technique"]
            print(
                f"  {h}ms: expMAE={t['expected_grade_mae']} argMAE={t['argmax_mae']} "
                f"F1={t['macro_f1']} kw={t['weighted_kappa']} Brier={t['brier']} ECE={t['ece']} cov={sm['coverage']}"
            )
            print(
                f"       vs Median: diff={pm['expected_grade_mae']['diff_model_minus_baseline']} "
                f"CI95={pm['expected_grade_mae']['diff_ci95']} | "
                f"vs Prior: diff={pp['expected_grade_mae']['diff_model_minus_baseline']} "
                f"CI95={pp['expected_grade_mae']['diff_ci95']}"
            )
            print(
                f"       contact_F1={sm['contact']['macro_f1']} shot_F1={sm['shot_type']['macro_f1']} "
                f"cm={t['confusion_matrix']}"
            )


if __name__ == "__main__":
    main()
