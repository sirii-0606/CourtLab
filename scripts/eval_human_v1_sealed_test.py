"""Single-shot evaluation of pre-registered frozen human_v1 models on the sealed test split.

Refuses to overwrite an existing output directory (`runs/human_v1/sealed_test_final`).
Evaluates:
  - Primary Frozen Validation Winner: C06_reg_batball_tcn_hier_mae (Bat+Ball TCN, Hierarchical + MAE)
  - Pre-Registered Multimodal Kinematic Comparator: C01_reg_base5_tcn_ord (Pose+Bat+Ball TCN, CORAL)
  - Pre-Registered Unregularized Full Model Comparator: ablations_val/full_model (Pose+Bat+Ball+DINO)
  - Baselines: Baseline 0m (Training Median), Baseline 0 (Class Prior), Baseline 0b (Shot Prior)
Also runs a strict bit-for-bit real-video pre-contact causality check on a sealed test clip.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np

from cricketlab.evaluation import (
    _median_prior_rows,
    _prior_prediction_rows,
    _rows_from_eval_report,
    _shot_type_marginal_rows,
    compare_models_paired,
    evaluate_bundle,
    summarize_horizon_predictions,
)
from cricketlab.inference import CricketPredictor
from cricketlab.storage import read_actions, write_json

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/human_v1/splits/train.jsonl"
TEST_PATH = ROOT / "data/human_v1/splits/test.jsonl"
OUT_DIR = ROOT / "runs/human_v1/sealed_test_final"
TEST_CACHE = ROOT / "runs/human_v1/feature_cache_test"
HORIZONS = (500, 300, 200)

PRE_REGISTERED_MODELS = [
    ("primary_frozen_winner", "C06_reg_batball_tcn_hier_mae", ROOT / "runs/human_v1/val_tuning/C06_reg_batball_tcn_hier_mae_s42.joblib"),
    ("multimodal_kinematic_comparator", "C01_reg_base5_tcn_ord", ROOT / "runs/human_v1/val_tuning/C01_reg_base5_tcn_ord_s42.joblib"),
    ("default_full_model_comparator", "default_full_model_dino_28ep", ROOT / "runs/human_v1/ablations_val/full_model.joblib"),
]


def verify_real_video_causality(predictor: CricketPredictor, action, horizon_ms: int = 200) -> dict[str, Any]:
    """Perturb all video frames at or after `t_cutoff = t_c - horizon_ms` and verify bit-for-bit identical output."""
    t_c = action.earliest_contact_time_ms()
    cutoff_ms = float(t_c) - float(horizon_ms)

    view = "side" if "side" in action.cameras else "front"
    orig_path = action.resolve_camera_path(view, ROOT)
    with tempfile.TemporaryDirectory() as tmpdir:
        orig_avi = Path(tmpdir) / f"{action.action_id}_orig_lossless.avi"
        pert_avi = Path(tmpdir) / f"{action.action_id}_pert_lossless.avi"
        cap = cv2.VideoCapture(str(orig_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or action.cameras[view].fps
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"FFV1")
        w_orig = cv2.VideoWriter(str(orig_avi), fourcc, fps, (w, h))
        w_pert = cv2.VideoWriter(str(pert_avi), fourcc, fps, (w, h))
        idx = 0
        kept_frames = 0
        perturbed_frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            w_orig.write(frame)
            frame_end_ms = (idx + 1) * (1000.0 / float(fps))
            if frame_end_ms >= cutoff_ms:
                w_pert.write(np.full_like(frame, 255))
                perturbed_frames += 1
            else:
                w_pert.write(frame)
                kept_frames += 1
            idx += 1
        w_orig.release()
        w_pert.release()
        cap.release()

        orig_action = action.model_copy(deep=True)
        orig_action.cameras[view].path = str(orig_avi)
        pert_action = action.model_copy(deep=True)
        pert_action.cameras[view].path = str(pert_avi)

        orig_seq = predictor.extractor.extract(orig_action, base_dir=None, horizon_ms=horizon_ms, include_post_contact=False)
        pert_seq = predictor.extractor.extract(pert_action, base_dir=None, horizon_ms=horizon_ms, include_post_contact=False)
        orig_pred = predictor.predict_sequence(orig_seq, horizon_ms=horizon_ms)
        pert_pred = predictor.predict_sequence(pert_seq, horizon_ms=horizon_ms)

    orig_probs = orig_pred.technique
    pert_probs = pert_pred.technique
    max_diff = max(abs(float(orig_probs[k]) - float(pert_probs[k])) for k in orig_probs)
    return {
        "action_id": action.action_id,
        "horizon_ms": horizon_ms,
        "contact_ms": t_c,
        "cutoff_ms": cutoff_ms,
        "kept_pre_cutoff_frames": kept_frames,
        "whiteout_post_cutoff_frames": perturbed_frames,
        "orig_status": orig_pred.status.value,
        "pert_status": pert_pred.status.value,
        "max_abs_prob_diff": max_diff,
        "bit_for_bit_identical": bool(max_diff == 0.0 and orig_pred.status == pert_pred.status),
    }


def main() -> None:
    if (OUT_DIR / "sealed_test_summary.json").is_file():
        raise RuntimeError(f"Refusing to reopen already-evaluated sealed holdout at {OUT_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEST_CACHE.mkdir(parents=True, exist_ok=True)

    train_actions = read_actions(TRAIN_PATH)
    test_actions = read_actions(TEST_PATH)

    baselines = {
        "Baseline 0m (Training Median)": {h: _median_prior_rows(train_actions, test_actions, h) for h in HORIZONS},
        "Baseline 0 (Class Frequency Prior)": {h: _prior_prediction_rows(train_actions, test_actions, h) for h in HORIZONS},
        "Baseline 0b (Oracle Shot Prior)": {h: _shot_type_marginal_rows(train_actions, test_actions, h) for h in HORIZONS},
    }

    baseline_summary: dict[str, Any] = {}
    for bname, rows_by_h in baselines.items():
        baseline_summary[bname] = {}
        for h in HORIZONS:
            sm = summarize_horizon_predictions(rows_by_h[h], bootstrap_samples=400, seed=42)
            t = sm["technique"]
            baseline_summary[bname][str(h)] = {
                "exp_mae": t["expected_grade_mae"],
                "arg_mae": t["argmax_mae"],
                "macro_f1": t["macro_f1"],
                "kappa": t["weighted_kappa"],
                "brier": t["brier"],
                "ece": t["ece"],
                "coverage": sm["coverage"],
            }

    model_summaries: dict[str, Any] = {}
    causality_report: dict[str, Any] | None = None

    for role, model_id, bundle_path in PRE_REGISTERED_MODELS:
        print(f"\n=== Evaluating {role}: {model_id} on sealed test ({len(test_actions)} clips) ===", flush=True)
        predictor = CricketPredictor(bundle_path)
        sub_out = OUT_DIR / model_id
        report = evaluate_bundle(
            predictor,
            test_actions,
            sub_out,
            base_dir=ROOT,
            horizons_ms=HORIZONS,
            collect_telemetry=False,
            bootstrap_samples=400,
            seed=42,
            feature_cache_dir=TEST_CACHE,
            enforce_fps_floor=True,
        )

        by_h: dict[str, Any] = {}
        for h in HORIZONS:
            hs = str(h)
            rows = _rows_from_eval_report(report, h)
            hm = report["by_horizon"][hs]
            t = hm["technique"]
            vs_med = compare_models_paired(rows, baselines["Baseline 0m (Training Median)"][h], bootstrap_samples=1000, seed=42)
            vs_prior = compare_models_paired(rows, baselines["Baseline 0 (Class Frequency Prior)"][h], bootstrap_samples=1000, seed=42)
            vs_shot = compare_models_paired(rows, baselines["Baseline 0b (Oracle Shot Prior)"][h], bootstrap_samples=1000, seed=42)
            by_h[hs] = {
                "available_count": hm["available_count"],
                "total_count": hm["count"],
                "coverage": hm["coverage"],
                "exp_mae": t["expected_grade_mae"],
                "arg_mae": t["argmax_mae"],
                "macro_f1": t["macro_f1"],
                "kappa": t["weighted_kappa"],
                "brier": t["brier"],
                "ece": t["ece"],
                "aurc": hm["aurc"].get("aurc"),
                "confusion_matrix": t["confusion_matrix"],
                "contact_macro_f1": hm["contact"]["macro_f1"],
                "shot_macro_f1": hm["shot_type"]["macro_f1"],
                "paired_vs_median": vs_med,
                "paired_vs_prior": vs_prior,
                "paired_vs_shot_prior": vs_shot,
            }
            print(
                f"  {h}ms: expMAE={t['expected_grade_mae']} argMAE={t['argmax_mae']} F1={t['macro_f1']} kw={t['weighted_kappa']} "
                f"Brier={t['brier']} ECE={t['ece']} cov={hm['available_count']}/{hm['count']} ({hm['coverage']})\n"
                f"       vs Median: diff={vs_med['expected_grade_mae']['diff_model_minus_baseline']} CI95={vs_med['expected_grade_mae']['diff_ci95']} meets_gate={vs_med.get('meets_rq1_decision_criteria', vs_med.get('meets_decision_criteria'))}\n"
                f"       vs Prior : diff={vs_prior['expected_grade_mae']['diff_model_minus_baseline']} CI95={vs_prior['expected_grade_mae']['diff_ci95']}\n"
                f"       cm={t['confusion_matrix']}",
                flush=True,
            )

        model_summaries[model_id] = {
            "role": role,
            "bundle_path": str(bundle_path.relative_to(ROOT).as_posix()),
            "by_horizon": by_h,
        }

        if role == "primary_frozen_winner":
            # Verify strict bit-for-bit pre-contact causality on first eligible test clip
            causality_report = verify_real_video_causality(predictor, test_actions[0], horizon_ms=200)
            print(f"\n=== Real-Video Pre-Contact Causality Verification ===\n{json.dumps(causality_report, indent=2)}", flush=True)

    summary = {
        "train_clips": len(train_actions),
        "test_clips": len(test_actions),
        "test_players": len({a.player.player_id for a in test_actions}),
        "test_sessions": len({a.session_id for a in test_actions}),
        "horizons_ms": list(HORIZONS),
        "baselines": baseline_summary,
        "models": model_summaries,
        "causality_verification": causality_report,
    }
    write_json(OUT_DIR / "sealed_test_summary.json", summary)
    print("\nSaved sealed test summary to runs/human_v1/sealed_test_final/sealed_test_summary.json")


if __name__ == "__main__":
    main()
