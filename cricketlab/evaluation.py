"""Multi-horizon evaluation, calibration diagnostics, player bootstrap CIs, and Baselines 0-5 ablations."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence, Callable

import numpy as np
from sklearn.metrics import brier_score_loss, cohen_kappa_score, f1_score, log_loss

from .features import BASE_MODALITIES, DINO_MODALITIES, ExtractionError, FeatureCache
from .inference import CricketPredictor
from .schemas import ActionRecord, CONTACT_CLASSES, HORIZONS_MS, PredictionStatus, SHOT_TYPES, TECHNIQUE_LABELS
from .splits import assert_player_disjoint_splits, check_held_out_identities, detect_reencoded_duplicates
from .storage import write_json
from .training import fit_cricket_bundle, save_bundle


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Compute multiclass top-confidence ECE and reliability diagram bins."""
    if len(targets) == 0:
        return 0.0, []
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (confidences >= lo) & (confidences <= hi if i == n_bins - 1 else confidences < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"bin_low": round(lo, 2), "bin_high": round(hi, 2), "count": 0, "confidence": None, "accuracy": None})
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(accuracies[mask].mean())
        ece += (count / len(targets)) * abs(avg_acc - avg_conf)
        bins.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": count,
                "confidence": round(avg_conf, 4),
                "accuracy": round(avg_acc, 4),
            }
        )
    return round(float(ece), 4), bins


def multiclass_brier(probs: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    if len(targets) == 0:
        return 0.0
    one_hot = np.eye(num_classes, dtype=np.float64)[targets]
    return round(float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))), 4)


def player_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    player_ids: Sequence[str],
    metric_fn,
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, float | None]:
    """Compute 95% confidence interval by resampling independent players with replacement."""
    unique_players = sorted(set(player_ids))
    if len(unique_players) < 2 or len(y_true) == 0:
        return {"low": None, "high": None}
    by_player = defaultdict(list)
    for idx, pid in enumerate(player_ids):
        by_player[pid].append(idx)
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for _ in range(n_boot):
        chosen = rng.choice(unique_players, size=len(unique_players), replace=True)
        idxs = [i for pid in chosen for i in by_player[str(pid)]]
        val = metric_fn(y_true[idxs], y_pred[idxs])
        if np.isfinite(val):
            scores.append(float(val))
    if not scores:
        return {"low": None, "high": None}
    return {
        "low": round(float(np.percentile(scores, 2.5)), 4),
        "high": round(float(np.percentile(scores, 97.5)), 4),
    }


def _confusion_dict(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> dict[str, dict[str, int]]:
    """Build explicit row=truth, col=predicted class confusion table."""
    table: dict[str, dict[str, int]] = {}
    for t_idx, t_name in enumerate(class_names):
        table[t_name] = {
            p_name: int(((y_true == t_idx) & (y_pred == p_idx)).sum())
            for p_idx, p_name in enumerate(class_names)
        }
    return table


def compute_aurc(rows: Sequence[dict[str, Any]]) -> dict[str, float | int | None]:
    """Compute Area Under the Risk-Coverage Curve (AURC) and Excess-AURC on 0-2 expected-grade MAE.

    Predictions are ranked from highest to lowest reliability (available before abstained,
    then lower OOD ratio and higher top-class probability). Lower AURC is better.
    """
    scored: list[tuple[float, float]] = []
    for r in rows:
        truth = r.get("truth", {}).get("technique")
        pred = r.get("prediction")
        if truth not in (0, 1, 2) or not pred or not pred.get("technique"):
            continue
        p = pred["technique"]
        p_vec = [float(p[c]) for c in TECHNIQUE_LABELS]
        exp_grade = float(p_vec[1] + 2.0 * p_vec[2])
        risk = abs(float(truth) - exp_grade)

        is_avail = 1.0 if r.get("status") == PredictionStatus.AVAILABLE.value else 0.0
        max_p = max(p_vec)
        ood_d = pred.get("ood_distance")
        ood_t = pred.get("ood_threshold")
        ood_margin = (
            float(np.clip(1.0 - float(ood_d) / max(float(ood_t), 1e-4), -1.0, 1.0))
            if (ood_d is not None and ood_t is not None)
            else 0.0
        )
        conf_score = 2.0 * is_avail + max_p + 0.25 * ood_margin
        scored.append((conf_score, risk))

    n = len(scored)
    if n == 0:
        return {"count": 0, "aurc": None, "oracle_aurc": None, "e_aurc": None}

    # Model ordering: highest confidence first
    scored.sort(key=lambda pair: -pair[0])
    risks_model = np.array([pair[1] for pair in scored], dtype=np.float64)
    cum_risk_model = np.cumsum(risks_model) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risk_model))

    # Oracle ordering: lowest true error first
    risks_oracle = np.sort(risks_model)
    cum_risk_oracle = np.cumsum(risks_oracle) / np.arange(1, n + 1, dtype=np.float64)
    oracle_aurc = float(np.mean(cum_risk_oracle))
    return {
        "count": n,
        "aurc": round(aurc, 4),
        "oracle_aurc": round(oracle_aurc, 4),
        "e_aurc": round(max(0.0, aurc - oracle_aurc), 4),
    }


def compare_models_paired(
    rows_model: Sequence[dict[str, Any]],
    rows_baseline: Sequence[dict[str, Any]],
    *,
    bootstrap_samples: int = 400,
    seed: int = 42,
    min_useful_mae_improvement: float = 0.10,
    min_coverage: float = 0.75,
) -> dict[str, Any]:
    """Compare two models strictly on common available actions with 95% whole-player cluster CIs.

    Negative MAE difference (`model_mae - baseline_mae < 0`) indicates improvement over the baseline.
    Abstentions from both models are listed explicitly so rejecting hard clips cannot hide errors.
    """
    m_map = {r["action_id"]: r for r in rows_model}
    b_map = {r["action_id"]: r for r in rows_baseline}
    if len(m_map) != len(rows_model) or len(b_map) != len(rows_baseline) or m_map.keys() != b_map.keys():
        raise ValueError("Paired evaluation requires identical unique action IDs, including abstentions")
    all_ids = sorted(m_map)

    common_ids: list[str] = []
    only_model_abstained: list[str] = []
    only_baseline_abstained: list[str] = []
    both_abstained: list[str] = []

    y_true: list[int] = []
    m_exp: list[float] = []
    b_exp: list[float] = []
    m_cls: list[int] = []
    b_cls: list[int] = []
    pids: list[str] = []

    for aid in all_ids:
        rm, rb = m_map[aid], b_map[aid]
        truth = rm["truth"]["technique"]
        if truth != rb["truth"]["technique"] or rm["player_id"] != rb["player_id"] or rm.get("horizon_ms") != rb.get("horizon_ms"):
            raise ValueError(f"Inconsistent paired metadata for {aid}")
        if truth not in (0, 1, 2):
            continue
        m_avail = rm["status"] == PredictionStatus.AVAILABLE.value and rm.get("prediction") is not None and rm["prediction"].get("technique")
        b_avail = rb["status"] == PredictionStatus.AVAILABLE.value and rb.get("prediction") is not None and rb["prediction"].get("technique")
        if not m_avail and not b_avail:
            both_abstained.append(aid)
            continue
        if not m_avail:
            only_model_abstained.append(aid)
            continue
        if not b_avail:
            only_baseline_abstained.append(aid)
            continue

        pm = rm["prediction"]["technique"]
        pb = rb["prediction"]["technique"]
        pm_vec = [float(pm[c]) for c in TECHNIQUE_LABELS]
        pb_vec = [float(pb[c]) for c in TECHNIQUE_LABELS]
        common_ids.append(aid)
        y_true.append(int(truth))
        m_exp.append(float(pm_vec[1] + 2.0 * pm_vec[2]))
        b_exp.append(float(pb_vec[1] + 2.0 * pb_vec[2]))
        m_cls.append(int(np.argmax(pm_vec)))
        b_cls.append(int(np.argmax(pb_vec)))
        pids.append(rm["player_id"])

    labeled_total = len(common_ids) + len(only_model_abstained) + len(only_baseline_abstained) + len(both_abstained)
    model_cov = round((len(common_ids) + len(only_baseline_abstained)) / max(labeled_total, 1), 4)
    base_cov = round((len(common_ids) + len(only_model_abstained)) / max(labeled_total, 1), 4)

    # Compute baseline 100%-coverage MAE across ALL labeled actions (regardless of model abstentions)
    base_full_errs: list[float] = []
    covered_errs = []
    for aid in all_ids:
        rb = b_map[aid]
        truth = rb["truth"]["technique"]
        if truth not in (0, 1, 2):
            continue
        if rb.get("prediction") is not None and rb["prediction"].get("technique"):
            pb = rb["prediction"]["technique"]
            pb_exp = float(pb["acceptable"]) + 2.0 * float(pb["good"])
            base_full_errs.append(abs(float(truth) - pb_exp))
            if aid in common_ids or aid in only_baseline_abstained:
                covered_errs.append(base_full_errs[-1])
    baseline_full_mae = round(float(np.mean(base_full_errs)), 4) if len(base_full_errs) == labeled_total and labeled_total else None
    covered_mae = (round(float(np.mean(covered_errs)), 4) if covered_errs and
                   len(covered_errs) == len(common_ids) + len(only_baseline_abstained) else None)
    aurc_model = compute_aurc(rows_model)
    aurc_base = compute_aurc(rows_baseline)

    if not common_ids:
        return {
            "labeled_actions": labeled_total,
            "common_actions": 0,
            "common_players": 0,
            "model_coverage": model_cov,
            "baseline_coverage": base_cov,
            "baseline_full_coverage_mae": baseline_full_mae,
            "aurc_model": aurc_model,
            "aurc_baseline": aurc_base,
            "expected_grade_mae": None,
            "argmax_mae": None,
            "only_model_abstained": only_model_abstained,
            "only_baseline_abstained": only_baseline_abstained,
            "both_abstained": both_abstained,
            "meets_evidence_criteria": False,
        }

    yt = np.asarray(y_true, dtype=np.float64)
    me = np.asarray(m_exp, dtype=np.float64)
    be = np.asarray(b_exp, dtype=np.float64)
    mc = np.asarray(m_cls, dtype=np.float64)
    bc = np.asarray(b_cls, dtype=np.float64)

    exp_err_m = np.abs(yt - me)
    exp_err_b = np.abs(yt - be)
    exp_diff = exp_err_m - exp_err_b  # negative = model beats baseline

    cls_err_m = np.abs(yt - mc)
    cls_err_b = np.abs(yt - bc)
    cls_diff = cls_err_m - cls_err_b

    exp_diff_ci = player_bootstrap_ci(
        exp_diff,
        np.zeros_like(exp_diff),
        pids,
        lambda a, _: float(np.mean(a)),
        n_boot=bootstrap_samples,
        seed=seed,
    )
    cls_diff_ci = player_bootstrap_ci(
        cls_diff,
        np.zeros_like(cls_diff),
        pids,
        lambda a, _: float(np.mean(a)),
        n_boot=bootstrap_samples,
        seed=seed,
    )

    exp_gain = float(np.mean(exp_err_b) - np.mean(exp_err_m))
    ci_excludes_zero = exp_diff_ci["high"] is not None and exp_diff_ci["high"] < 0.0
    meets = bool(exp_gain >= min_useful_mae_improvement and model_cov >= min_coverage and ci_excludes_zero and len(set(pids)) >= 2 and not only_baseline_abstained)

    return {
        "labeled_actions": labeled_total,
        "common_actions": len(common_ids),
        "common_players": len(set(pids)),
        "model_coverage": model_cov,
        "baseline_coverage": base_cov,
        "baseline_full_coverage_mae": baseline_full_mae,
        "aurc_model": aurc_model,
        "aurc_baseline": aurc_base,
        "expected_grade_mae": {
            "model": round(float(np.mean(exp_err_m)), 4),
            "baseline": round(float(np.mean(exp_err_b)), 4),
            "baseline_on_model_covered_subset": covered_mae,
            "baseline_on_full_coverage": baseline_full_mae,
            "diff_model_minus_baseline": round(float(np.mean(exp_diff)), 4),
            "improvement": round(exp_gain, 4),
            "diff_ci95": exp_diff_ci,
        },
        "argmax_mae": {
            "model": round(float(np.mean(cls_err_m)), 4),
            "baseline": round(float(np.mean(cls_err_b)), 4),
            "diff_model_minus_baseline": round(float(np.mean(cls_diff)), 4),
            "improvement": round(float(np.mean(cls_err_b) - np.mean(cls_err_m)), 4),
            "diff_ci95": cls_diff_ci,
        },
        "only_model_abstained": only_model_abstained,
        "only_baseline_abstained": only_baseline_abstained,
        "both_abstained": both_abstained,
        "criteria": {
            "min_useful_mae_improvement": min_useful_mae_improvement,
            "min_coverage": min_coverage,
            "ci95_excludes_zero": ci_excludes_zero,
        },
        "meets_evidence_criteria": meets,
    }


def summarize_horizon_predictions(rows: Sequence[dict[str, Any]], *, bootstrap_samples: int = 200, seed: int = 42) -> dict[str, Any]:
    """Summarize multi-task metrics, calibration, abstention, and subgroup slices for one horizon."""
    total = len(rows)
    available = [r for r in rows if r["status"] == PredictionStatus.AVAILABLE.value]
    ood = [r for r in rows if r["status"] == PredictionStatus.OUT_OF_DISTRIBUTION.value]
    insuff = [r for r in rows if r["status"] == PredictionStatus.INSUFFICIENT_EVIDENCE.value]
    failed = [r for r in rows if r["status"] == PredictionStatus.EXTRACTION_FAILURE.value]

    def _task_report(
        pool: Sequence[dict],
        truth_fn,
        prob_key: str,
        class_names: Sequence[str],
        *,
        ordinal: bool = False,
    ) -> dict[str, Any]:
        y_true, y_pred, probs, pids = [], [], [], []
        for r in pool:
            t = truth_fn(r)
            if t is None or t < 0:
                continue
            p_dict = r["prediction"].get(prob_key)
            if not p_dict:
                continue
            p_vec = [float(p_dict[c]) for c in class_names]
            y_true.append(t)
            y_pred.append(int(np.argmax(p_vec)))
            probs.append(p_vec)
            pids.append(r["player_id"])

        if not y_true:
            return {"count": 0, "macro_f1": None, "weighted_f1": None, "brier": None, "ece": None}

        yt = np.asarray(y_true, dtype=np.int64)
        yp = np.asarray(y_pred, dtype=np.int64)
        pr = np.asarray(probs, dtype=np.float64)
        macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))
        ece, bins = expected_calibration_error(pr, yt)
        brier = multiclass_brier(pr, yt, len(class_names))
        ci = player_bootstrap_ci(
            yt,
            yp,
            pids,
            lambda a, b: float(f1_score(a, b, average="macro", zero_division=0)),
            n_boot=bootstrap_samples,
            seed=seed,
        )
        per_class = {}
        for idx, name in enumerate(class_names):
            tp = int(((yt == idx) & (yp == idx)).sum())
            fp = int(((yt != idx) & (yp == idx)).sum())
            fn = int(((yt == idx) & (yp != idx)).sum())
            per_class[name] = {
                "support": int((yt == idx).sum()),
                "precision": round(tp / max(tp + fp, 1), 4) if (tp + fp) else None,
                "recall": round(tp / max(tp + fn, 1), 4) if (tp + fn) else None,
            }
        report: dict[str, Any] = {
            "count": len(y_true),
            "macro_f1": round(macro_f1, 4),
            "macro_f1_ci95": ci,
            "weighted_f1": round(weighted_f1, 4),
            "brier": brier,
            "ece": ece,
            "reliability_bins": bins,
            "per_class": per_class,
            "confusion_matrix": _confusion_dict(yt, yp, class_names),
        }
        if ordinal:
            exp_grade = pr[:, 1] + 2.0 * pr[:, 2]
            exp_mae = float(np.mean(np.abs(yt.astype(np.float64) - exp_grade)))
            argmax_mae = float(np.mean(np.abs(yt.astype(np.float64) - yp.astype(np.float64))))
            report["expected_grade_mae"] = round(exp_mae, 4)
            report["expected_grade_mae_ci95"] = player_bootstrap_ci(
                yt.astype(np.float64),
                exp_grade,
                pids,
                lambda a, b: float(np.mean(np.abs(a - b))),
                n_boot=bootstrap_samples,
                seed=seed,
            )
            report["argmax_mae"] = round(argmax_mae, 4)
            report["argmax_mae_ci95"] = player_bootstrap_ci(
                yt.astype(np.float64),
                yp.astype(np.float64),
                pids,
                lambda a, b: float(np.mean(np.abs(a - b))),
                n_boot=bootstrap_samples,
                seed=seed,
            )
            if len(set(yt.tolist()) | set(yp.tolist())) >= 2:
                report["weighted_kappa"] = round(float(cohen_kappa_score(yt, yp, weights="quadratic")), 4)
            else:
                report["weighted_kappa"] = 1.0 if np.array_equal(yt, yp) else 0.0
            # Secondary good-vs-poor analysis must explicitly disclose omitted middle (acceptable) grades
            omitted_acceptable = int((yt == 1).sum())
            extremes_mask = (yt == 0) | (yt == 2)
            ext_count = int(extremes_mask.sum())
            ext_acc = None
            if ext_count > 0:
                ext_true = (yt[extremes_mask] == 2).astype(np.int64)
                ext_pred = (pr[extremes_mask, 2] >= pr[extremes_mask, 0]).astype(np.int64)
                ext_acc = round(float(np.mean(ext_true == ext_pred)), 4)
            report["secondary_good_vs_poor"] = {
                "evaluated_count": ext_count,
                "omitted_acceptable_count": omitted_acceptable,
                "omitted_acceptable_rate": round(omitted_acceptable / max(len(yt), 1), 4),
                "accuracy": ext_acc,
            }
            good_true = (yt == 2).astype(np.int64)
            good_prob = pr[:, 2]
            if len(set(good_true.tolist())) == 2:
                report["good_vs_not_good_brier"] = round(float(brier_score_loss(good_true, good_prob)), 4)
        else:
            try:
                pr_norm = pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-8)
                report["log_loss"] = round(float(log_loss(yt, pr_norm, labels=list(range(len(class_names))))), 4)
            except ValueError:
                report["log_loss"] = None
        return report

    # Withheld logits may inform the risk curve, never the accepted-prediction metrics.
    active_pool = available
    technique_rep = _task_report(
        active_pool,
        lambda r: r["truth"]["technique"] if r["truth"]["technique"] in (0, 1, 2) else -1,
        "technique",
        TECHNIQUE_LABELS,
        ordinal=True,
    )
    contact_rep = _task_report(
        active_pool,
        lambda r: CONTACT_CLASSES.index(r["truth"]["contact"]) if r["truth"]["contact"] in CONTACT_CLASSES else -1,
        "contact",
        CONTACT_CLASSES,
        ordinal=False,
    )
    shot_rep = _task_report(
        active_pool,
        lambda r: SHOT_TYPES.index(r["truth"]["shot_type"]) if r["truth"]["shot_type"] in SHOT_TYPES else -1,
        "shot_type",
        SHOT_TYPES,
        ordinal=False,
    )

    by_shot: dict[str, dict[str, Any]] = {}
    for st in sorted({r["truth"]["shot_type"] for r in active_pool}):
        sub = [r for r in active_pool if r["truth"]["shot_type"] == st]
        if sub:
            st_rep = _task_report(
                sub,
                lambda r: r["truth"]["technique"] if r["truth"]["technique"] in (0, 1, 2) else -1,
                "technique",
                TECHNIQUE_LABELS,
                ordinal=True,
            )
            by_shot[st] = {
                "count": len(sub),
                "technique_expected_mae": st_rep.get("expected_grade_mae"),
                "technique_macro_f1": st_rep["macro_f1"],
            }

    by_camera_angle: dict[str, dict[str, Any]] = {}
    for ang in sorted({str(r.get("camera_angle") or "unknown") for r in rows}):
        sub_all = [r for r in rows if str(r.get("camera_angle") or "unknown") == ang]
        sub_avail = [r for r in active_pool if str(r.get("camera_angle") or "unknown") == ang]
        ang_rep = (
            _task_report(
                sub_avail,
                lambda r: r["truth"]["technique"] if r["truth"]["technique"] in (0, 1, 2) else -1,
                "technique",
                TECHNIQUE_LABELS,
                ordinal=True,
            )
            if sub_avail
            else {"count": 0, "expected_grade_mae": None, "argmax_mae": None, "macro_f1": None, "weighted_kappa": None}
        )
        by_camera_angle[ang] = {
            "total_count": len(sub_all),
            "available_count": len(sub_avail),
            "coverage": round(len(sub_avail) / max(len(sub_all), 1), 4),
            "technique_expected_mae": ang_rep.get("expected_grade_mae"),
            "technique_argmax_mae": ang_rep.get("argmax_mae"),
            "technique_macro_f1": ang_rep.get("macro_f1"),
            "technique_weighted_kappa": ang_rep.get("weighted_kappa"),
        }

    by_delivery_length: dict[str, dict[str, Any]] = {}
    for length_key in sorted({str((r.get("delivery") or {}).get("length") or "unknown") for r in active_pool}):
        sub = [r for r in active_pool if str((r.get("delivery") or {}).get("length") or "unknown") == length_key]
        if sub:
            d_rep = _task_report(
                sub,
                lambda r: r["truth"]["technique"] if r["truth"]["technique"] in (0, 1, 2) else -1,
                "technique",
                TECHNIQUE_LABELS,
                ordinal=True,
            )
            by_delivery_length[length_key] = {
                "count": len(sub),
                "technique_expected_mae": d_rep.get("expected_grade_mae"),
                "technique_macro_f1": d_rep.get("macro_f1"),
            }

    aurc_summary = compute_aurc(rows)
    fps_below_floor_count = sum(1 for r in rows if r.get("fps_eligible") is False)

    abstentions = [
        {
            "action_id": r["action_id"],
            "player_id": r["player_id"],
            "status": r["status"],
            "status_reason": (r["prediction"].get("status_reason") if r.get("prediction") else r.get("error")),
            "ood_distance": (r["prediction"].get("ood_distance") if r.get("prediction") else None),
            "pose_coverage": (
                r["prediction"].get("input_quality", {}).get("pose_coverage")
                if r.get("prediction")
                else None
            ),
            "truth_technique": r["truth"]["technique"],
        }
        for r in rows
        if r["status"] != PredictionStatus.AVAILABLE.value
    ]

    return {
        "count": total,
        "available_count": len(available),
        "players": len({r["player_id"] for r in rows}),
        "coverage": round(len(available) / max(total, 1), 4),
        "ood_rejection_rate": round(len(ood) / max(total - len(failed), 1), 4),
        "insufficient_evidence_rate": round(len(insuff) / max(total, 1), 4),
        "extraction_failures": len(failed),
        "fps_below_floor_count": fps_below_floor_count,
        "aurc": aurc_summary,
        "abstentions": abstentions,
        "technique": technique_rep,
        "contact": contact_rep,
        "shot_type": shot_rep,
        "by_shot_type": by_shot,
        "by_camera_angle": by_camera_angle,
        "by_delivery_length": by_delivery_length,
    }


def evaluate_bundle(
    predictor: CricketPredictor,
    test_actions: Sequence[ActionRecord],
    output_dir: str | Path,
    *,
    base_dir: Path | None = None,
    horizons_ms: Sequence[int] | None = None,
    collect_telemetry: bool = False,
    bootstrap_samples: int = 200,
    seed: int = 42,
    feature_cache_dir: Path | None = None,
    enforce_fps_floor: bool = False,
    min_fps_100ms: float = 50.0,
    min_fps_default: float = 25.0,
) -> dict[str, Any]:
    """Evaluate a frozen PitchLab bundle across all pre-contact horizons on held-out players."""
    check_held_out_identities(predictor.bundle.get("reserved_identities", {}), test_actions)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_horizons = [int(h) for h in (horizons_ms or predictor.bundle["horizons_ms"])]

    per_horizon_rows: dict[str, list[dict[str, Any]]] = {str(h): [] for h in eval_horizons}
    action_summaries: list[dict[str, Any]] = []
    cache = None
    if feature_cache_dir is not None:
        from .features import FeatureCache

        cache = FeatureCache(feature_cache_dir)

    excluded_unreferenced_misses: list[str] = []
    for idx, action in enumerate(test_actions):
        if action.is_unreferenced_miss():
            excluded_unreferenced_misses.append(action.action_id)
            continue
        truth = {
            "technique": action.labels.technique.overall,
            "contact": action.labels.contact.contact_class,
            "shot_type": action.labels.shot_type,
            "outcome": action.labels.outcome.outcome_class,
            "attributes": dict(action.labels.technique.attributes),
            "rationale": action.labels.technique.rationale,
        }

        # Evaluate each pre-contact horizon with strictly isolated prefix extraction
        action_h_results: dict[str, Any] = {}
        cam_angle = action.camera_angle_bucket()
        delivery_info = action.delivery.model_dump(mode="json")
        for h_ms in eval_horizons:
            fps_ok = action.fps_eligible_for_horizon(
                h_ms, min_fps_100ms=min_fps_100ms, min_fps_default=min_fps_default
            )
            if enforce_fps_floor and not fps_ok:
                req_fps = min_fps_100ms if int(h_ms) <= 100 else min_fps_default
                row = {
                    "action_id": action.action_id,
                    "player_id": action.player.player_id,
                    "session_id": action.session_id,
                    "handedness": action.player.handedness.value,
                    "camera_angle": cam_angle,
                    "delivery": delivery_info,
                    "fps_eligible": False,
                    "horizon_ms": h_ms,
                    "effective_lead_time_ms": None,
                    "status": PredictionStatus.INSUFFICIENT_EVIDENCE.value,
                    "error": f"FPS ({action.max_camera_fps():.1f}) below minimum {req_fps:.0f} fps for {h_ms} ms horizon",
                    "truth": truth,
                    "prediction": None,
                }
                per_horizon_rows[str(h_ms)].append(row)
                action_h_results[str(h_ms)] = row
                continue
            try:
                seq = (
                    cache.get_or_extract(action, predictor.extractor, base_dir=base_dir, horizon_ms=h_ms)
                    if cache is not None
                    else predictor.extractor.extract(
                        action, base_dir=base_dir, horizon_ms=h_ms, include_post_contact=False
                    )
                )
                pred = predictor.predict_sequence(seq, horizon_ms=h_ms)
                row = {
                    "action_id": action.action_id,
                    "player_id": action.player.player_id,
                    "session_id": action.session_id,
                    "handedness": action.player.handedness.value,
                    "camera_angle": cam_angle,
                    "delivery": delivery_info,
                    "fps_eligible": fps_ok,
                    "horizon_ms": h_ms,
                    "effective_lead_time_ms": seq.effective_lead_time_ms,
                    "status": pred.status.value,
                    "truth": truth,
                    "prediction": pred.model_dump(mode="json"),
                }
            except (ExtractionError, OSError, ValueError) as error:
                row = {
                    "action_id": action.action_id,
                    "player_id": action.player.player_id,
                    "session_id": action.session_id,
                    "handedness": action.player.handedness.value,
                    "camera_angle": cam_angle,
                    "delivery": delivery_info,
                    "fps_eligible": fps_ok,
                    "horizon_ms": h_ms,
                    "effective_lead_time_ms": None,
                    "status": PredictionStatus.EXTRACTION_FAILURE.value,
                    "error": str(error),
                    "truth": truth,
                    "prediction": None,
                }
            per_horizon_rows[str(h_ms)].append(row)
            action_h_results[str(h_ms)] = row

        # Optional full rolling video analysis telemetry for dashboard inspection
        telemetry_rel = None
        plot_rel = None
        headline = None
        if collect_telemetry:
            try:
                plot_file = out_dir / "plots" / f"{idx:06d}.png"
                analysis = predictor.analyze_action(
                    action,
                    base_dir=base_dir,
                    collect_telemetry=True,
                    frames_output_dir=out_dir / "frames" / action.action_id,
                    frames_url_prefix=f"/media/actions/{action.action_id}/frames",
                    plot_path=plot_file,
                )
                tel_path = out_dir / "telemetry" / f"{action.action_id}.json"
                write_json(tel_path, analysis["telemetry"])
                telemetry_rel = f"/media/actions/{action.action_id}/telemetry"
                if plot_file.is_file():
                    plot_rel = f"/media/actions/{action.action_id}/plot"
                headline = analysis["prediction"]
            except (ExtractionError, OSError, ValueError):
                pass
        if headline is None:
            nearest_h = str(min(eval_horizons))
            headline = action_h_results[nearest_h]["prediction"]

        action_summaries.append(
            {
                "index": idx,
                "action_id": action.action_id,
                "player_id": action.player.player_id,
                "session_id": action.session_id,
                "handedness": action.player.handedness.value,
                "skill_band": action.player.skill_band.value,
                "has_front": "front" in action.cameras,
                "has_side": "side" in action.cameras,
                "contact_ms": action.earliest_contact_time_ms(),
                "contact_interval_ms": list(action.contact_interval_ms()) if action.contact_interval_ms() is not None else None,
                "truth": truth,
                "headline": headline,
                "horizons": {
                    h_key: {
                        **(r["prediction"] or {}),
                        "status": r["status"],
                        "effective_lead_time_ms": r["effective_lead_time_ms"],
                        "shot_verdict": r["prediction"]["shot_verdict"] if r["prediction"] else None,
                        "good_vs_bad_score": r["prediction"]["good_vs_bad_score"] if r["prediction"] else None,
                        "technique": r["prediction"]["technique"] if r["prediction"] else None,
                        "contact": r["prediction"]["contact"] if r["prediction"] else None,
                        "shot_type": r["prediction"]["shot_type"] if r["prediction"] else None,
                    }
                    for h_key, r in action_h_results.items()
                },
                "telemetry_url": telemetry_rel,
                "plot_url": plot_rel,
            }
        )

    by_horizon = {
        h_key: summarize_horizon_predictions(rows, bootstrap_samples=bootstrap_samples, seed=seed)
        for h_key, rows in per_horizon_rows.items()
    }

    report = {
        "extractor_version": predictor.extractor.version,
        "model_version": predictor.bundle["model_version"],
        "rubric_version": predictor.bundle["rubric_version"],
        "backend": predictor.bundle["extractor_settings"]["backend"],
        "enable_dino": predictor.bundle["extractor_settings"]["enable_dino"],
        "temporal_encoder": predictor.bundle["architecture"]["temporal_encoder"],
        "fusion_mode": predictor.bundle["architecture"]["fusion_mode"],
        "horizons_ms": eval_horizons,
        "excluded_unreferenced_misses": {
            "count": len(excluded_unreferenced_misses),
            "action_ids": excluded_unreferenced_misses,
        },
        "summary": {
            "actions": len(action_summaries),
            "total_input_actions": len(test_actions),
            "players": len({a["player_id"] for a in action_summaries}),
            "primary_horizon_ms": 200 if 200 in eval_horizons else min(eval_horizons),
            "primary_metrics": by_horizon[str(200 if 200 in eval_horizons else min(eval_horizons))],
        },
        "by_horizon": by_horizon,
        "actions": action_summaries,
    }
    write_json(out_dir / "evaluation.json", report)
    return report


def _prior_prediction_rows(
    train_actions: Sequence[ActionRecord],
    eval_actions: Sequence[ActionRecord],
    horizon_ms: int,
) -> list[dict[str, Any]]:
    """Build synthetic Baseline 0 class-frequency rows so paired common-action comparison works uniformly."""
    t_vals = [int(a.labels.technique.overall) for a in train_actions if a.labels.technique.overall in (0, 1, 2)]
    c_vals = [a.labels.contact.contact_class for a in train_actions if a.labels.contact.contact_class in CONTACT_CLASSES]
    s_vals = [a.labels.shot_type for a in train_actions if a.labels.shot_type in SHOT_TYPES]

    if t_vals:
        t_counts = np.bincount(t_vals, minlength=3).astype(np.float64)
        t_probs_arr = t_counts / t_counts.sum()
    else:
        t_probs_arr = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    t_probs = dict(zip(TECHNIQUE_LABELS, [round(float(v), 4) for v in t_probs_arr], strict=True))

    if c_vals:
        c_cnt = Counter(c_vals)
        c_tot = sum(c_cnt.values())
        c_probs = {k: round(c_cnt.get(k, 0) / c_tot, 4) for k in CONTACT_CLASSES}
    else:
        c_probs = {k: round(1.0 / len(CONTACT_CLASSES), 4) for k in CONTACT_CLASSES}

    if s_vals:
        s_cnt = Counter(s_vals)
        s_tot = sum(s_cnt.values())
        s_probs = {k: round(s_cnt.get(k, 0) / s_tot, 4) for k in SHOT_TYPES}
    else:
        s_probs = {k: round(1.0 / len(SHOT_TYPES), 4) for k in SHOT_TYPES}

    rows: list[dict[str, Any]] = []
    for action in eval_actions:
        if action.is_unreferenced_miss():
            continue
        rows.append(
            {
                "action_id": action.action_id,
                "player_id": action.player.player_id,
                "session_id": action.session_id,
                "handedness": action.player.handedness.value,
                "horizon_ms": int(horizon_ms),
                "effective_lead_time_ms": float(horizon_ms),
                "status": PredictionStatus.AVAILABLE.value,
                "truth": {
                    "technique": action.labels.technique.overall,
                    "contact": action.labels.contact.contact_class,
                    "shot_type": action.labels.shot_type,
                    "outcome": action.labels.outcome.outcome_class,
                },
                "prediction": {
                    "status": PredictionStatus.AVAILABLE.value,
                    "technique": t_probs,
                    "contact": c_probs,
                    "shot_type": s_probs,
                    "expected_grade": round(float(t_probs["acceptable"] + 2.0 * t_probs["good"]), 4),
                },
            }
        )
    return rows


def _shot_type_marginal_rows(
    train_actions: Sequence[ActionRecord],
    eval_actions: Sequence[ActionRecord],
    horizon_ms: int,
) -> list[dict[str, Any]]:
    """Baseline 0b: predict training-set grade distribution conditioned only on shot_type."""
    global_rows = _prior_prediction_rows(train_actions, eval_actions, horizon_ms)
    by_shot: dict[str, list[int]] = defaultdict(list)
    for a in train_actions:
        if a.labels.shot_type in SHOT_TYPES and a.labels.technique.overall in (0, 1, 2):
            by_shot[a.labels.shot_type].append(int(a.labels.technique.overall))

    cond_probs: dict[str, dict[str, float]] = {}
    for st, vals in by_shot.items():
        if len(vals) >= 2:
            counts = np.bincount(vals, minlength=3).astype(np.float64)
            arr = counts / counts.sum()
            cond_probs[st] = dict(zip(TECHNIQUE_LABELS, [round(float(v), 4) for v in arr], strict=True))

    out: list[dict[str, Any]] = []
    for row in global_rows:
        st = row["truth"]["shot_type"]
        t_probs = cond_probs.get(st, row["prediction"]["technique"])
        new_pred = dict(row["prediction"])
        new_pred["technique"] = t_probs
        new_pred["expected_grade"] = round(float(t_probs["acceptable"] + 2.0 * t_probs["good"]), 4)
        out.append({**row, "prediction": new_pred})
    return out


def _median_prior_rows(train_actions, eval_actions, horizon_ms):
    """The training median minimizes absolute error among constant forecasts."""
    grades = [a.labels.technique.overall for a in train_actions
              if not a.is_unreferenced_miss() and a.labels.technique.overall in (0, 1, 2)]
    if not grades:
        raise ValueError("The median prior requires graded training actions")
    median = float(np.median(grades))
    probabilities = {label: max(0., 1. - abs(i - median)) for i, label in enumerate(TECHNIQUE_LABELS)}
    rows = _prior_prediction_rows(train_actions, eval_actions, horizon_ms)
    for row in rows:
        row["prediction"].update(technique=probabilities, expected_grade=median)
    return rows


def _rows_from_eval_report(report: dict[str, Any], horizon_ms: int) -> list[dict[str, Any]]:
    h_key = str(horizon_ms)
    rows: list[dict[str, Any]] = []
    for act in report.get("actions", []):
        h_pred = act.get("horizons", {}).get(h_key) or {}
        rows.append(
            {
                "action_id": act["action_id"],
                "player_id": act["player_id"],
                "session_id": act["session_id"],
                "horizon_ms": int(horizon_ms),
                "status": h_pred.get("status", PredictionStatus.EXTRACTION_FAILURE.value),
                "truth": act["truth"],
                "prediction": h_pred if h_pred.get("technique") is not None else None,
            }
        )
    return rows


def run_ablations(
    train_actions: Sequence[ActionRecord],
    val_actions: Sequence[ActionRecord],
    test_actions: Sequence[ActionRecord],
    output_dir: str | Path,
    *,
    base_dir: Path | None = None,
    backend: str = "mock",
    horizons_ms: Sequence[int] = HORIZONS_MS,
    epochs: int = 20,
    seed: int = 42,
    feature_cache_dir: Path | None = None,
    yolo_weights: str | Path | None = None,
    device: str = "auto",
    evaluate_test: bool = True,
    test_loader: Callable[[], Sequence[ActionRecord]] | None = None,
    enable_dino: bool | None = None,
    protocol: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Spec §11.3 Baselines 0-5 and Full Model on identical player-disjoint partitions.

    Model/baseline selection uses `val_actions` only. Held-out `test_actions` are evaluated
    with paired common-action differences against the strongest validation-selected baseline.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = protocol or {}
    primary_h = int(protocol.get("primary_horizon_ms", 200 if 200 in horizons_ms else min(horizons_ms)))
    if primary_h not in horizons_ms:
        raise ValueError("Primary horizon must be included in the evaluation")
    criteria = protocol.get("stage4_rq1_decision_criteria", {})
    boundary = protocol.get("prediction_boundary", {})
    fps_options = dict(min_fps_100ms=boundary.get("min_fps_for_100ms_horizon", 50),
                       min_fps_default=boundary.get("min_fps_for_200ms_plus_horizons", 25))
    if enable_dino is None:
        enable_dino = backend == "mock"

    def screen(partitions, name):
        policy = protocol.get("stage2_split_governance", {})
        assert_player_disjoint_splits(partitions)
        if not policy:
            return
        hands = defaultdict(set)
        for actions in partitions.values():
            for action in actions:
                hand = action.player.handedness.value
                if not action.labels.switch_stance and hand in ("left", "right"):
                    hands[action.player.player_id].add(hand)
                if action.player.consent_status == "withdrawn":
                    raise ValueError("Withdrawn action in research split")
        if policy.get("require_consistent_handedness_per_player") and any(len(h) > 1 for h in hands.values()):
            raise ValueError("Inconsistent handedness across research partitions")
        if policy.get("check_reencoded_duplicates"):
            flags = detect_reencoded_duplicates(
                partitions, base_dir=base_dir,
                similarity_threshold=policy["reencode_similarity_threshold"],
                check_mirrored=policy.get("check_mirrored_duplicates", True))
            write_json(out_dir / name, flags)
            if flags:
                raise ValueError(f"Review possible duplicate deliveries in {name} before evaluation")

    screen({"train": train_actions, "validation": val_actions}, "development_duplicates.json")

    def _summarize_rows_map(actions_pool: Sequence[ActionRecord]) -> dict[str, list[dict[str, Any]]]:
        return {str(h): _prior_prediction_rows(train_actions, actions_pool, int(h)) for h in horizons_ms}

    b0_val_rows = _summarize_rows_map(val_actions)
    b0b_val_rows = {str(h): _shot_type_marginal_rows(train_actions, val_actions, int(h)) for h in horizons_ms}
    def _compact_metrics(summary_dict: dict[str, Any]) -> dict[str, Any]:
        return {
            "technique_expected_mae": summary_dict["technique"].get("expected_grade_mae"),
            "technique_argmax_mae": summary_dict["technique"].get("argmax_mae"),
            "technique_aurc": (summary_dict.get("aurc") or {}).get("aurc"),
            "technique_macro_f1": summary_dict["technique"].get("macro_f1"),
            "technique_kappa": summary_dict["technique"].get("weighted_kappa"),
            "technique_brier": summary_dict["technique"].get("brier"),
            "technique_ece": summary_dict["technique"].get("ece"),
            "contact_macro_f1": summary_dict["contact"].get("macro_f1"),
            "coverage": summary_dict.get("coverage"),
            "abstention_count": len(summary_dict.get("abstentions", [])),
        }

    b0_val_by_h = {
        str(h): _compact_metrics(summarize_horizon_predictions(b0_val_rows[str(h)], bootstrap_samples=50, seed=seed))
        for h in horizons_ms
    }
    b0b_val_by_h = {
        str(h): _compact_metrics(summarize_horizon_predictions(b0b_val_rows[str(h)], bootstrap_samples=50, seed=seed))
        for h in horizons_ms
    }
    ablation_rows: list[dict[str, Any]] = [
        {
            "experiment": "Baseline 0",
            "name": "Training class frequencies",
            "temporal_encoder": "none",
            "modalities": [],
            "enable_dino": False,
            "validation_by_horizon": b0_val_by_h,
            "by_horizon": b0_val_by_h,
        },
        {
            "experiment": "Baseline 0b",
            "name": "Oracle prior using the annotated shot family (comparison only)",
            "temporal_encoder": "none",
            "modalities": [],
            "enable_dino": False,
            "validation_by_horizon": b0b_val_by_h,
            "by_horizon": b0b_val_by_h,
        },
    ]
    if protocol:
        median_metrics = {
            str(h): _compact_metrics(summarize_horizon_predictions(
                _median_prior_rows(train_actions, val_actions, int(h)), bootstrap_samples=50, seed=seed))
            for h in horizons_ms
        }
        ablation_rows.append(dict(experiment="Baseline 0m", name="Training grade median",
                                  temporal_encoder="none", modalities=[], enable_dino=False,
                                  validation_by_horizon=median_metrics, by_horizon=median_metrics))
    bundles = {}
    configs = [
        ("Baseline 1", "Single/pooled pre-contact MLP (no temporal)", "pooled_mlp", False, False, ("front_pose", "side_pose", "context")),
        ("Baseline 2", "SAM 3D Body causal pose only (TCN)", "tcn", False, False, ("front_pose", "side_pose", "context")),
        ("Baseline 3", "Standalone DINOv3 visual only (TCN)", "tcn", True, False, ("front_dino", "side_dino", "context")),
        ("Baseline 4", "SAM 3D Body + DINOv3 (TCN)", "tcn", True, False, ("front_pose", "side_pose", "front_dino", "side_dino", "context")),
        ("Baseline 5", "Pose + Bat/Ball tracks (TCN, no DINO)", "tcn", False, False, tuple(BASE_MODALITIES)),
        ("Full Model", "Full Multimodal Gated TCN (Pose+Bat+Ball+DINO)", "tcn", True, False, tuple(BASE_MODALITIES) + tuple(DINO_MODALITIES)),
        ("Full Model + Aux Dynamics", "Full Multimodal Gated TCN + Training-Only Full-Swing Dynamics Target", "tcn", True, True, tuple(BASE_MODALITIES) + tuple(DINO_MODALITIES)),
    ]

    for exp_id, desc, enc, use_dino, use_dyn_aux, mods in configs:
        if use_dino and not enable_dino:
            continue
        slug = exp_id.lower().replace(" + ", "_").replace(" ", "_")
        bundle = fit_cricket_bundle(
            train_actions,
            val_actions,
            (),
            fps_options=fps_options if boundary else None,
            base_dir=base_dir,
            backend=backend,
            enable_dino=use_dino,
            enable_dynamics_aux_head=use_dyn_aux,
            active_modalities=mods,
            temporal_encoder=enc,
            horizons_ms=horizons_ms,
            epochs=epochs,
            seed=seed,
            device=device,
            feature_cache_dir=feature_cache_dir,
            yolo_weights=yolo_weights,
        )
        bundle_path = save_bundle(out_dir / f"{slug}.joblib", bundle, overwrite=True)
        predictor = CricketPredictor(bundle_path)

        # Evaluate on validation first for unbiased baseline selection
        val_rows_map: dict[str, list[dict[str, Any]]] = {str(h): [] for h in horizons_ms}
        cache = FeatureCache(feature_cache_dir) if feature_cache_dir is not None else None
        for action in val_actions:
            if action.is_unreferenced_miss():
                continue
            truth = {
                "technique": action.labels.technique.overall,
                "contact": action.labels.contact.contact_class,
                "shot_type": action.labels.shot_type,
                "outcome": action.labels.outcome.outcome_class,
            }
            for h_ms in horizons_ms:
                try:
                    if boundary and not action.fps_eligible_for_horizon(h_ms, **fps_options):
                        raise ExtractionError("Below protocol frame rate")
                    seq = (
                        cache.get_or_extract(action, predictor.extractor, base_dir=base_dir, horizon_ms=int(h_ms))
                        if cache is not None
                        else predictor.extractor.extract(action, base_dir=base_dir, horizon_ms=int(h_ms), include_post_contact=False)
                    )
                    pred = predictor.predict_sequence(seq, horizon_ms=int(h_ms))
                    val_rows_map[str(h_ms)].append(
                        {
                            "action_id": action.action_id,
                            "player_id": action.player.player_id,
                            "session_id": action.session_id,
                            "horizon_ms": int(h_ms),
                            "status": pred.status.value,
                            "truth": truth,
                            "prediction": pred.model_dump(mode="json"),
                        }
                    )
                except (ExtractionError, OSError, ValueError) as error:
                    val_rows_map[str(h_ms)].append(
                        {
                            "action_id": action.action_id,
                            "player_id": action.player.player_id,
                            "session_id": action.session_id,
                            "horizon_ms": int(h_ms),
                            "status": PredictionStatus.EXTRACTION_FAILURE.value,
                            "error": str(error),
                            "truth": truth,
                            "prediction": None,
                        }
                    )
        val_by_h = {
            str(h): _compact_metrics(summarize_horizon_predictions(val_rows_map[str(h)], bootstrap_samples=50, seed=seed))
            for h in horizons_ms
        }

        bundles[exp_id] = (bundle_path, slug)
        test_by_h = val_by_h

        ablation_rows.append(
            {
                "experiment": exp_id,
                "name": desc,
                "temporal_encoder": enc,
                "modalities": list(mods),
                "enable_dino": use_dino,
                "enable_dynamics_aux_head": use_dyn_aux,
                "validation_by_horizon": val_by_h,
                "by_horizon": test_by_h,
            }
        )

    # Identify the strongest baseline on VALIDATION only (lowest expected-grade MAE at primary horizon)
    floor = protocol.get("stage3_training_ablations", {}).get("validation_baseline_floor", [])
    allowed = {name.split(":")[0] for name in floor}
    baseline_candidates = [
        row
        for row in ablation_rows
        if row["experiment"].startswith("Baseline")
        and (not allowed or row["experiment"] in allowed)
        and row["validation_by_horizon"].get(str(primary_h), {}).get("technique_expected_mae") is not None
    ]
    strongest_val_baseline = (
        min(
            baseline_candidates,
            key=lambda r: float(r["validation_by_horizon"][str(primary_h)]["technique_expected_mae"]),
        )["experiment"]
        if baseline_candidates
        else None
    )

    candidates = [r for r in ablation_rows if r["experiment"].startswith("Full Model")
                  and r["validation_by_horizon"][str(primary_h)]["technique_expected_mae"] is not None
                  and (r["validation_by_horizon"][str(primary_h)]["coverage"] or 0) >= criteria.get("min_prediction_coverage", 0.75)]
    chosen = min(candidates, key=lambda r: r["validation_by_horizon"][str(primary_h)]["technique_expected_mae"], default=None)
    candidate = chosen["experiment"] if chosen else None
    selection = {
        "validation_candidate": candidate,
        "primary_horizon_ms": primary_h, "strongest_validation_baseline": strongest_val_baseline,
        "validation": {r["experiment"]: r["validation_by_horizon"] for r in ablation_rows},
        "protocol": protocol, "seed": seed, "backend": backend,
    }
    write_json(out_dir / "validation_selection.json", selection)
    test_rows_by_exp = {}
    if evaluate_test:
        if not strongest_val_baseline:
            raise ValueError("No validation baseline available. Test remains sealed.")
        if not candidate and (backend == "real" or protocol):
            raise ValueError("No eligible validation candidate. Test remains sealed.")
        if test_loader is not None:
            test_actions = test_loader()
        screen({"train": train_actions, "validation": val_actions, "test": test_actions}, "holdout_duplicates.json")
        for row in ablation_rows:
            exp_id = row["experiment"]
            if exp_id in bundles:
                path, slug = bundles[exp_id]
                ev = evaluate_bundle(CricketPredictor(path), test_actions, out_dir / slug,
                                     base_dir=base_dir, horizons_ms=horizons_ms, collect_telemetry=False,
                                     bootstrap_samples=50, seed=seed, feature_cache_dir=feature_cache_dir,
                                     enforce_fps_floor=bool(boundary), **fps_options)
                row["by_horizon"] = {str(h): _compact_metrics(ev["by_horizon"][str(h)]) for h in horizons_ms}
                test_rows_by_exp[exp_id] = {str(h): _rows_from_eval_report(ev, int(h)) for h in horizons_ms}
            else:
                prior = {"Baseline 0": _prior_prediction_rows, "Baseline 0b": _shot_type_marginal_rows,
                         "Baseline 0m": _median_prior_rows}[exp_id]
                rows = {str(h): prior(train_actions, test_actions, int(h)) for h in horizons_ms}
                test_rows_by_exp[exp_id] = rows
                row["by_horizon"] = {h: _compact_metrics(summarize_horizon_predictions(rs, bootstrap_samples=50, seed=seed))
                                     for h, rs in rows.items()}

    paired_vs_strongest: dict[str, dict[str, Any]] = {}
    if evaluate_test and strongest_val_baseline in test_rows_by_exp:
        for exp_id, rows_by_h in test_rows_by_exp.items():
            if exp_id == strongest_val_baseline:
                continue
            paired_vs_strongest[exp_id] = {
                str(h): compare_models_paired(
                    rows_by_h[str(h)],
                    test_rows_by_exp[strongest_val_baseline][str(h)],
                    bootstrap_samples=200,
                    min_useful_mae_improvement=criteria.get("min_useful_mae_improvement", 0.10),
                    min_coverage=criteria.get("min_prediction_coverage", 0.75),
                    seed=seed,
                )
                for h in horizons_ms
            }

    summary = {
        "horizons_ms": [int(h) for h in horizons_ms],
        "primary_horizon_ms": int(primary_h),
        "validation_candidate": candidate,
        "primary_decision": (paired_vs_strongest.get(candidate, {}).get(str(primary_h))
                             if candidate and evaluate_test else None),
        "test_evaluated": bool(evaluate_test),
        "strongest_validation_baseline": strongest_val_baseline,
        "paired_vs_strongest_baseline": paired_vs_strongest,
        "experiments": ablation_rows,
    }
    write_json(out_dir / "ablations.json", summary)
    return summary
