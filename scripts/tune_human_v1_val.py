"""Validation-only 3-seed regularization & architecture sweep on human_v1 cached real GPU features.

Strictly NEVER reads `test.jsonl`. All candidate training uses `train.jsonl`, calibration and
selection use `validation.jsonl` (3-seed mean/std), and top candidates are additionally
verified via 5-fold player-grouped CV inside `train.jsonl`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cricketlab.evaluation import (
    _median_prior_rows,
    compare_models_paired,
    summarize_horizon_predictions,
)
from cricketlab.features import BASE_MODALITIES, DINO_MODALITIES, ExtractionError, FeatureCache
from cricketlab.inference import CricketPredictor
from cricketlab.splits import player_group_folds
from cricketlab.storage import read_actions, write_json
from cricketlab.training import fit_cricket_bundle, save_bundle

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "human_v1" / "splits" / "train.jsonl"
VAL_PATH = ROOT / "data" / "human_v1" / "splits" / "validation.jsonl"
CACHE_DIR = ROOT / "runs" / "human_v1" / "feature_cache"
OUT_DIR = ROOT / "runs" / "human_v1" / "val_tuning"
YOLO_WEIGHTS = ".models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt"
HORIZONS = (500, 300, 200)
SEEDS = (42, 43, 44)

BAT_BALL_MODALITIES = ("front_bat", "side_bat", "front_ball", "side_ball", "context")
POSE_DINO_MODALITIES = ("front_pose", "side_pose", "front_dino", "side_dino", "context")
FULL_MODALITIES = tuple(BASE_MODALITIES) + tuple(DINO_MODALITIES)

FOCUSED_LOSS = {
    "technique": 1.0,
    "expected_grade_mae": 0.5,
    "attributes": 0.0,
    "contact": 0.3,
    "shot_type": 0.2,
    "outcome": 0.0,
    "contrastive": 0.1,
}

MAE_HEAVY_LOSS = {
    "technique": 1.0,
    "expected_grade_mae": 0.75,
    "attributes": 0.0,
    "contact": 0.3,
    "shot_type": 0.2,
    "outcome": 0.0,
    "contrastive": 0.1,
}

CANDIDATES: list[dict[str, Any]] = [
    {
        "id": "C01_reg_base5_tcn_ord",
        "enable_dino": False,
        "active_modalities": tuple(BASE_MODALITIES),
        "temporal_encoder": "tcn",
        "hierarchical": False,
        "hidden_dim": 48,
        "dropout": 0.35,
        "weight_decay": 3e-2,
        "epochs": 12,
        "learning_rate": 1.5e-3,
        "loss_weights": None,
    },
    {
        "id": "C02_reg_base5_tcn_hier",
        "enable_dino": False,
        "active_modalities": tuple(BASE_MODALITIES),
        "temporal_encoder": "tcn",
        "hierarchical": True,
        "hidden_dim": 48,
        "dropout": 0.35,
        "weight_decay": 3e-2,
        "epochs": 12,
        "learning_rate": 1.5e-3,
        "loss_weights": None,
    },
    {
        "id": "C03_reg_base5_tcn_hier_mae",
        "enable_dino": False,
        "active_modalities": tuple(BASE_MODALITIES),
        "temporal_encoder": "tcn",
        "hierarchical": True,
        "hidden_dim": 48,
        "dropout": 0.35,
        "weight_decay": 3e-2,
        "epochs": 12,
        "learning_rate": 1.5e-3,
        "loss_weights": FOCUSED_LOSS,
    },
    {
        "id": "C04_reg_base5_gru_hier_mae",
        "enable_dino": False,
        "active_modalities": tuple(BASE_MODALITIES),
        "temporal_encoder": "gru",
        "hierarchical": True,
        "hidden_dim": 48,
        "dropout": 0.35,
        "weight_decay": 3e-2,
        "epochs": 12,
        "learning_rate": 1.5e-3,
        "loss_weights": FOCUSED_LOSS,
    },
    {
        "id": "C05_reg_base5_mlp_hier_mae",
        "enable_dino": False,
        "active_modalities": tuple(BASE_MODALITIES),
        "temporal_encoder": "pooled_mlp",
        "hierarchical": True,
        "hidden_dim": 48,
        "dropout": 0.35,
        "weight_decay": 3e-2,
        "epochs": 12,
        "learning_rate": 1.5e-3,
        "loss_weights": FOCUSED_LOSS,
    },
    {
        "id": "C06_reg_batball_tcn_hier_mae",
        "enable_dino": False,
        "active_modalities": BAT_BALL_MODALITIES,
        "temporal_encoder": "tcn",
        "hierarchical": True,
        "hidden_dim": 32,
        "dropout": 0.35,
        "weight_decay": 3e-2,
        "epochs": 12,
        "learning_rate": 1.5e-3,
        "loss_weights": FOCUSED_LOSS,
    },
    {
        "id": "C07_reg_batball_gru_hier_mae",
        "enable_dino": False,
        "active_modalities": BAT_BALL_MODALITIES,
        "temporal_encoder": "gru",
        "hierarchical": True,
        "hidden_dim": 32,
        "dropout": 0.35,
        "weight_decay": 3e-2,
        "epochs": 12,
        "learning_rate": 1.5e-3,
        "loss_weights": FOCUSED_LOSS,
    },
    {
        "id": "C08_reg_posedino_tcn_hier_mae",
        "enable_dino": True,
        "active_modalities": POSE_DINO_MODALITIES,
        "temporal_encoder": "tcn",
        "hierarchical": True,
        "hidden_dim": 48,
        "dropout": 0.40,
        "weight_decay": 5e-2,
        "epochs": 10,
        "learning_rate": 1e-3,
        "loss_weights": FOCUSED_LOSS,
    },
    {
        "id": "C09_reg_full_tcn_hier_mae",
        "enable_dino": True,
        "active_modalities": FULL_MODALITIES,
        "temporal_encoder": "tcn",
        "hierarchical": True,
        "hidden_dim": 48,
        "dropout": 0.40,
        "weight_decay": 5e-2,
        "epochs": 10,
        "learning_rate": 1e-3,
        "loss_weights": FOCUSED_LOSS,
    },
    {
        "id": "C10_reg_base5_tcn_ord_mae",
        "enable_dino": False,
        "active_modalities": tuple(BASE_MODALITIES),
        "temporal_encoder": "tcn",
        "hierarchical": False,
        "hidden_dim": 32,
        "dropout": 0.40,
        "weight_decay": 5e-2,
        "epochs": 10,
        "learning_rate": 1.5e-3,
        "loss_weights": MAE_HEAVY_LOSS,
    },
]


def _predict_rows(bundle: dict[str, Any], actions, cache: FeatureCache, tmp_path: Path | None = None) -> dict[int, list[dict[str, Any]]]:
    bpath = save_bundle(tmp_path or (OUT_DIR / "_tmp_eval.joblib"), bundle, overwrite=True)
    predictor = CricketPredictor(bpath)
    rows_by_h: dict[int, list[dict[str, Any]]] = {h: [] for h in HORIZONS}
    for action in actions:
        if action.is_unreferenced_miss():
            continue
        truth = {
            "technique": action.labels.technique.overall,
            "contact": action.labels.contact.contact_class,
            "shot_type": action.labels.shot_type,
            "outcome": action.labels.outcome.outcome_class,
        }
        for h in HORIZONS:
            try:
                seq = cache.get_or_extract(action, predictor.extractor, base_dir=ROOT, horizon_ms=int(h))
                pred = predictor.predict_sequence(seq, horizon_ms=int(h))
                rows_by_h[h].append(
                    {
                        "action_id": action.action_id,
                        "player_id": action.player.player_id,
                        "session_id": action.session_id,
                        "horizon_ms": int(h),
                        "status": pred.status.value,
                        "truth": truth,
                        "prediction": pred.model_dump(mode="json"),
                    }
                )
            except (ExtractionError, OSError, ValueError) as error:
                rows_by_h[h].append(
                    {
                        "action_id": action.action_id,
                        "player_id": action.player.player_id,
                        "session_id": action.session_id,
                        "horizon_ms": int(h),
                        "status": "extraction_failure",
                        "truth": truth,
                        "prediction": {"status": "extraction_failure", "abstention_reason": str(error)},
                    }
                )
    return rows_by_h


def _run_candidate(cfg: dict[str, Any], train_actions, val_actions, med_rows_by_h, cache: FeatureCache) -> dict[str, Any]:
    seed_results: list[dict[str, Any]] = []
    for seed in SEEDS:
        bundle = fit_cricket_bundle(
            train_actions,
            val_actions,
            base_dir=ROOT,
            backend="real",
            enable_dino=cfg["enable_dino"],
            active_modalities=cfg["active_modalities"],
            temporal_encoder=cfg["temporal_encoder"],
            fusion_mode="gated",
            hierarchical=cfg["hierarchical"],
            horizons_ms=HORIZONS,
            hidden_dim=cfg["hidden_dim"],
            epochs=cfg["epochs"],
            learning_rate=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
            dropout=cfg["dropout"],
            loss_weights=cfg["loss_weights"],
            seed=seed,
            device="cpu",
            feature_cache_dir=CACHE_DIR,
            yolo_weights=YOLO_WEIGHTS,
        )
        rows_by_h = _predict_rows(bundle, val_actions, cache)
        by_h = {}
        for h in HORIZONS:
            rows = rows_by_h[h]
            hm = summarize_horizon_predictions(rows, bootstrap_samples=200, seed=seed)
            t = hm.get("technique") or {}
            paired = compare_models_paired(rows, med_rows_by_h[h], bootstrap_samples=400, seed=seed)
            by_h[str(h)] = {
                "exp_mae": t.get("expected_grade_mae"),
                "arg_mae": t.get("argmax_mae"),
                "macro_f1": t.get("macro_f1"),
                "kappa": t.get("weighted_kappa"),
                "brier": t.get("brier"),
                "ece": t.get("ece"),
                "coverage": hm.get("coverage"),
                "diff_vs_median": paired["expected_grade_mae"]["diff_model_minus_baseline"],
                "ci95_diff": paired["expected_grade_mae"].get("diff_ci95"),
            }
        seed_results.append({"seed": seed, "by_horizon": by_h})
        if seed == 42:
            save_bundle(OUT_DIR / f"{cfg['id']}_s42.joblib", bundle, overwrite=True)

    agg: dict[str, dict[str, Any]] = {}
    for h in HORIZONS:
        hs = str(h)
        agg[hs] = {}
        for metric in ("exp_mae", "arg_mae", "macro_f1", "kappa", "brier", "ece", "coverage", "diff_vs_median"):
            vals = [sr["by_horizon"][hs][metric] for sr in seed_results if sr["by_horizon"][hs][metric] is not None]
            agg[hs][metric] = round(float(np.mean(vals)), 4) if vals else None
            if metric == "exp_mae" and vals:
                agg[hs]["exp_mae_std"] = round(float(np.std(vals)), 4)
    return {
        "id": cfg["id"],
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "mean_by_horizon": agg,
        "seeds": seed_results,
    }


def _inner_player_cv(cfg: dict[str, Any], train_actions, cache: FeatureCache) -> dict[str, Any]:
    """5-fold player-grouped CV strictly inside train.jsonl at 200/300/500 ms."""
    y = [int(a.labels.technique.overall) for a in train_actions]
    pids = [a.player.player_id for a in train_actions]
    folds = player_group_folds(y, pids, seed=42, max_splits=5)
    errs_by_h: dict[str, list[float]] = {str(h): [] for h in HORIZONS}
    med_errs_by_h: dict[str, list[float]] = {str(h): [] for h in HORIZONS}
    cov_counts: dict[str, list[int]] = {str(h): [0, 0] for h in HORIZONS}
    for fidx, (itr, iva) in enumerate(folds):
        tr_orig = [train_actions[int(i)] for i in itr]
        va_orig = [train_actions[int(i)] for i in iva]
        bundle = fit_cricket_bundle(
            tr_orig,
            va_orig,
            base_dir=ROOT,
            backend="real",
            enable_dino=cfg["enable_dino"],
            active_modalities=cfg["active_modalities"],
            temporal_encoder=cfg["temporal_encoder"],
            fusion_mode="gated",
            hierarchical=cfg["hierarchical"],
            horizons_ms=HORIZONS,
            hidden_dim=cfg["hidden_dim"],
            epochs=cfg["epochs"],
            learning_rate=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
            dropout=cfg["dropout"],
            loss_weights=cfg["loss_weights"],
            seed=42 + fidx,
            device="cpu",
            feature_cache_dir=CACHE_DIR,
            yolo_weights=YOLO_WEIGHTS,
        )
        rows_by_h = _predict_rows(bundle, va_orig, cache)
        tr_med = float(np.median([int(a.labels.technique.overall) for a in tr_orig]))
        for h in HORIZONS:
            hs = str(h)
            for row in rows_by_h[h]:
                yt = row["truth"]["technique"]
                if yt not in (0, 1, 2):
                    continue
                cov_counts[hs][1] += 1
                pred = row["prediction"]
                if row["status"] == "prediction_available":
                    probs = pred["technique_probabilities"]
                    exp_g = float(probs["acceptable"]) + 2.0 * float(probs["good"])
                    cov_counts[hs][0] += 1
                    errs_by_h[hs].append(abs(float(yt) - exp_g))
                    med_errs_by_h[hs].append(abs(float(yt) - tr_med))
    out = {}
    for h in HORIZONS:
        hs = str(h)
        m_mae = round(float(np.mean(errs_by_h[hs])), 4) if errs_by_h[hs] else None
        b_mae = round(float(np.mean(med_errs_by_h[hs])), 4) if med_errs_by_h[hs] else None
        out[hs] = {
            "cv_exp_mae": m_mae,
            "cv_med_mae": b_mae,
            "cv_diff": round(m_mae - b_mae, 4) if (m_mae is not None and b_mae is not None) else None,
            "cv_cov": round(cov_counts[hs][0] / max(cov_counts[hs][1], 1), 4),
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = FeatureCache(CACHE_DIR)
    train_actions = read_actions(TRAIN_PATH)
    val_actions = read_actions(VAL_PATH)
    med_rows_by_h = {h: _median_prior_rows(train_actions, val_actions, h) for h in HORIZONS}

    print(f"Running {len(CANDIDATES)} candidates x {len(SEEDS)} seeds on human_v1 dev (train={len(train_actions)}, val={len(val_actions)})...")
    results = []
    for cfg in CANDIDATES:
        res = _run_candidate(cfg, train_actions, val_actions, med_rows_by_h, cache)
        results.append(res)
        m200 = res["mean_by_horizon"]["200"]
        m300 = res["mean_by_horizon"]["300"]
        m500 = res["mean_by_horizon"]["500"]
        print(
            f"{cfg['id']:30s} | "
            f"200ms: MAE={m200['exp_mae']:.4f}±{m200.get('exp_mae_std',0):.3f} (diff={m200['diff_vs_median']:+.4f}, arg={m200['arg_mae']:.3f}, F1={m200['macro_f1']:.3f}, kw={m200['kappa']:+.3f}, cov={m200['coverage']:.2f}) | "
            f"300ms: MAE={m300['exp_mae']:.4f} (diff={m300['diff_vs_median']:+.4f}) | "
            f"500ms: MAE={m500['exp_mae']:.4f} (diff={m500['diff_vs_median']:+.4f})",
            flush=True,
        )

    ranked = sorted(
        results,
        key=lambda r: (r["mean_by_horizon"]["200"]["exp_mae"] + r["mean_by_horizon"]["300"]["exp_mae"]) / 2.0,
    )
    print("\n=== INNER 5-FOLD PLAYER-GROUPED TRAIN CV ON TOP 3 CANDIDATES ===")
    for r in ranked[:3]:
        cfg = next(c for c in CANDIDATES if c["id"] == r["id"])
        cv = _inner_player_cv(cfg, train_actions, cache)
        r["inner_5fold_player_cv"] = cv
        print(f"  {r['id']:30s} | CV 200ms={cv['200']} | 300ms={cv['300']} | 500ms={cv['500']}", flush=True)

    write_json(OUT_DIR / "summary.json", {"seeds": list(SEEDS), "horizons": list(HORIZONS), "results": results})
    print("\nSaved summary to runs/human_v1/val_tuning/summary.json")


if __name__ == "__main__":
    main()
