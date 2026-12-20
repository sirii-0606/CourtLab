"""Within-batter vs. across-batter movement pattern analysis (Research Question 2).

Separates each batter's baseline movement from per-delivery deviations around that baseline
strictly before the earliest plausible contact cutoff, accounting for shot family, camera
view, and session. All findings are observational associations (non-causal) and never
penalize unusual baseline stances.
"""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .features import CricketFeatureExtractor, ExtractionError, FeatureCache, MultimodalSequence
from .schemas import ActionRecord
from .storage import write_json


# Feature indices inside the 24D CausalBiomechanicsTracker pose vector (cricketlab/pose.py)
MOVEMENT_FEATURES: tuple[tuple[str, str], ...] = (
    ("head_displacement", "Head displacement (torso units)"),
    ("stride_span", "Stride span (torso units)"),
    ("balance_offset_abs", "Balance offset |x| (torso units)"),
    ("shoulder_hip_cos", "Shoulder-hip alignment (cos)"),
    ("shoulder_yaw_abs", "Shoulder yaw |rad|"),
    ("backlift_wrist_y", "Backlift wrist elevation (torso units)"),
    ("wrist_speed_peak", "Peak pre-cutoff wrist speed"),
    ("trajectory_dtw_deviation", "Pre-cutoff trajectory DTW deviation"),
)


def trajectory_dtw_distance(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    *,
    metric: str = "cosine",
) -> float:
    """Length-normalized Dynamic Time Warping distance between two pre-cutoff sequences (T_a, D) and (T_b, D)."""
    a = np.asarray(seq_a, dtype=np.float64)
    b = np.asarray(seq_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or len(a) == 0 or len(b) == 0:
        return float("nan")
    if metric == "cosine":
        an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
        bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
        cost = np.clip(1.0 - (an @ bn.T), 0.0, 2.0)
    else:
        diff = a[:, None, :] - b[None, :, :]
        cost = np.linalg.norm(diff, axis=-1)

    ta, tb = cost.shape
    dp = np.full((ta + 1, tb + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, ta + 1):
        for j in range(1, tb + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[ta, tb] / (ta + tb))


def extract_precutoff_pose_trajectory(seq: MultimodalSequence, view: str) -> np.ndarray | None:
    """Extract valid strictly pre-cutoff 24D causal biomechanics trajectory for one view."""
    mod_key = f"{view}_pose"
    if mod_key not in seq.modalities or mod_key not in seq.masks:
        return None
    mask = seq.masks[mod_key] > 0.0
    if int(mask.sum()) < 3:
        return None
    traj = seq.modalities[mod_key][mask].astype(np.float32)
    if not np.isfinite(traj).all():
        return None
    return traj


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average-tie rank transform (dependency-free Spearman helper)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom < 1e-12:
        return None
    return float(np.dot(xc, yc) / denom)


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    return _pearson_r(_rankdata(x), _rankdata(y))


def _linear_slope(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom < 1e-12:
        return None
    return float(np.dot(xc, y - y.mean()) / denom)


def summarize_sequence_movement(seq: MultimodalSequence, view: str) -> dict[str, float] | None:
    """Summarize strictly pre-cutoff biomechanics for one camera view from a MultimodalSequence."""
    mod_key = f"{view}_pose"
    if mod_key not in seq.modalities or mod_key not in seq.masks:
        return None
    mask = seq.masks[mod_key] > 0.0
    if int(mask.sum()) < 3:
        return None
    feats = seq.modalities[mod_key][mask]
    if feats.shape[1] < 24 or not np.isfinite(feats).all():
        return None

    head_disp = float(np.median(feats[:, 11]))
    stride = float(np.median(feats[:, 22]))
    balance = float(np.median(np.abs(feats[:, 23])))
    sh_cos = float(np.median(feats[:, 12]))
    sh_yaw = float(np.median(np.abs(feats[:, 13])))
    backlift_y = float(np.median(0.5 * (feats[:, 15] + feats[:, 18])))
    wrist_speed_peak = float(np.max(np.maximum(feats[:, 20], feats[:, 21])))

    return {
        "head_displacement": round(head_disp, 5),
        "stride_span": round(stride, 5),
        "balance_offset_abs": round(balance, 5),
        "shoulder_hip_cos": round(sh_cos, 5),
        "shoulder_yaw_abs": round(sh_yaw, 5),
        "backlift_wrist_y": round(backlift_y, 5),
        "wrist_speed_peak": round(wrist_speed_peak, 5),
    }


def _player_cluster_bootstrap_stat(
    xs: np.ndarray,
    ys: np.ndarray,
    player_ids: Sequence[str],
    stat_fn,
    *,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, float | None]:
    unique_players = sorted(set(player_ids))
    if len(unique_players) < 2 or len(xs) < 4:
        return {"low": None, "high": None}
    by_player: dict[str, list[int]] = defaultdict(list)
    for idx, pid in enumerate(player_ids):
        by_player[pid].append(idx)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        chosen = rng.choice(unique_players, size=len(unique_players), replace=True)
        idxs = [i for pid in chosen for i in by_player[str(pid)]]
        res = stat_fn(xs[idxs], ys[idxs])
        if res is not None and math.isfinite(res):
            vals.append(float(res))
    if not vals:
        return {"low": None, "high": None}
    return {
        "low": round(float(np.percentile(vals, 2.5)), 4),
        "high": round(float(np.percentile(vals, 97.5)), 4),
    }


def _shared_estimates(pool, player_specific_trends, bootstrap_samples, seed):
    shared_trends: dict[str, Any] = {}
    for fname, label in MOVEMENT_FEATURES:
        rows_f = [r for r in pool if fname in r["deviations"]]
        if len(rows_f) < 6 or len({r["player_id"] for r in rows_f}) < 2:
            shared_trends[fname] = {
                "label": label,
                "status": "inconclusive",
                "count": len(rows_f),
                "players": len({r["player_id"] for r in rows_f}),
                "spearman_rho": None,
                "spearman_rho_ci95": {"low": None, "high": None},
                "slope": None,
                "leave_one_batter_out": None,
                "cross_session_persistence": None,
                "exceptions": [],
            }
            continue

        xs = np.array([float(r["deviations"][fname]) for r in rows_f], dtype=np.float64)
        ys = np.array([float(r["grade"]) for r in rows_f], dtype=np.float64)
        pids = [r["player_id"] for r in rows_f]
        rho = _spearman_rho(xs, ys)
        r_val = _pearson_r(xs, ys)
        slope = _linear_slope(xs, ys)
        rho_ci = _player_cluster_bootstrap_stat(xs, ys, pids, _spearman_rho, n_boot=bootstrap_samples, seed=seed)

        # Leave-one-batter-out (LOBO) sensitivity check
        unique_pids = sorted(set(pids))
        lobo_rhos: list[dict[str, Any]] = []
        for omit_pid in unique_pids:
            keep = np.array([p != omit_pid for p in pids], dtype=bool)
            if int(keep.sum()) < 4:
                continue
            sub_rho = _spearman_rho(xs[keep], ys[keep])
            if sub_rho is not None:
                lobo_rhos.append({"omitted_player_id": omit_pid, "spearman_rho": round(sub_rho, 4)})
        lobo_vals = [entry["spearman_rho"] for entry in lobo_rhos]
        sign_consistent = (
            bool(len(lobo_vals) == len(unique_pids) and all(v * rho > 0 for v in lobo_vals))
            if (lobo_vals and rho is not None and abs(rho) > 1e-6)
            else False
        )

        # Identify batter-level exceptions whose own estimated trend opposes the shared trend
        exceptions: list[dict[str, Any]] = []
        if rho is not None and abs(rho) >= 0.10:
            shared_sign = 1 if rho > 0 else -1
            for pt in player_specific_trends:
                if pt["status"] != "estimated":
                    continue
                p_rho = pt["features"].get(fname, {}).get("spearman_rho")
                if p_rho is not None and (p_rho * shared_sign) < -0.10:
                    exceptions.append(
                        {
                            "player_id": pt["player_id"],
                            "shot_type": pt["shot_type"],
                            "view": pt["view"],
                            "player_spearman_rho": p_rho,
                            "shared_spearman_rho": round(rho, 4),
                        }
                    )

        # Cross-session persistence: compute within-session correlation across sessions with >= 3 rows
        by_session: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for r in rows_f:
            by_session[r["session_id"]].append((float(r["deviations"][fname]), float(r["grade"])))
        session_rhos: list[dict[str, Any]] = []
        for sid, spairs in sorted(by_session.items()):
            if len(spairs) < 3:
                continue
            s_x = np.array([p[0] for p in spairs], dtype=np.float64)
            s_y = np.array([p[1] for p in spairs], dtype=np.float64)
            s_rho = _spearman_rho(s_x, s_y)
            if s_rho is not None:
                session_rhos.append({"session_id": sid, "count": len(spairs), "spearman_rho": round(s_rho, 4)})
        if session_rhos and rho is not None and abs(rho) > 1e-6:
            same_sign_sessions = sum(1 for sr in session_rhos if sr["spearman_rho"] * rho > 0)
            cross_session = {
                "eligible_sessions": len(session_rhos),
                "matching_sign_sessions": same_sign_sessions,
                "persistence_rate": round(same_sign_sessions / len(session_rhos), 4),
                "sessions": session_rhos,
            }
        else:
            cross_session = {
                "eligible_sessions": len(session_rhos),
                "matching_sign_sessions": 0,
                "persistence_rate": None,
                "sessions": session_rhos,
            }

        shared_trends[fname] = {
            "label": label,
            "status": "estimated",
            "count": len(rows_f),
            "players": len(unique_pids),
            "views": sorted({r["view"] for r in rows_f}),
            "shot_types": sorted({r["shot_type"] for r in rows_f}),
            "spearman_rho": round(rho, 4) if rho is not None else None,
            "spearman_rho_ci95": rho_ci,
            "pearson_r": round(r_val, 4) if r_val is not None else None,
            "slope": round(slope, 4) if slope is not None else None,
            "leave_one_batter_out": {
                "min_rho": round(min(lobo_vals), 4) if lobo_vals else None,
                "max_rho": round(max(lobo_vals), 4) if lobo_vals else None,
                "sign_consistent": sign_consistent,
                "by_omitted_player": lobo_rhos,
            },
            "cross_session_persistence": cross_session,
            "exceptions": exceptions,
        }

    return shared_trends


def analyze_movement_records(
    records: Sequence[dict[str, Any]],
    *,
    min_actions_per_cell: int = 5,
    min_distinct_grades: int = 2,
    min_qualifying_batters_per_shot_type: int = 5,
    trajectory_metric: str = "cosine",
    bootstrap_samples: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Decompose movement features into batter baselines and within-batter deviations.

    Each input record must contain:
      `action_id`, `player_id`, `session_id`, `shot_type`, `view`, `grade` (0, 1, or 2),
      and `features` (dict mapping movement feature names -> float), plus optional
      `trajectory` (2D array of shape (T, D) for pre-cutoff latent/biomechanical DTW).
    """
    feature_names = [name for name, _ in MOVEMENT_FEATURES]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("grade") not in (0, 1, 2):
            continue
        key = (str(rec["player_id"]), str(rec["shot_type"]), str(rec["view"]))
        grouped[key].append(rec)

    enriched: list[dict[str, Any]] = []
    batter_baselines: list[dict[str, Any]] = []
    player_specific_trends: list[dict[str, Any]] = []

    for (player_id, shot_type, view), cell in sorted(grouped.items()):
        grades = np.array([float(r["grade"]) for r in cell], dtype=np.float64)
        sessions = sorted({str(r["session_id"]) for r in cell})
        distinct_grades = len(set(int(g) for g in grades))

        # Compute leave-one-out pre-cutoff DTW distance to batter's other trajectories in this cell
        trajs = [r.get("trajectory") for r in cell]
        valid_traj_idx = [i for i, tr in enumerate(trajs) if tr is not None and np.asarray(tr).ndim == 2 and len(tr) >= 2]
        cell_dtw: dict[int, float] = {}
        if len(valid_traj_idx) >= 2:
            for i in valid_traj_idx:
                dists = [
                    trajectory_dtw_distance(trajs[i], trajs[j], metric=trajectory_metric)
                    for j in valid_traj_idx
                    if j != i
                ]
                finite_d = [d for d in dists if math.isfinite(d)]
                if finite_d:
                    cell_dtw[i] = round(float(np.mean(finite_d)), 5)

        cell_with_dtw: list[dict[str, Any]] = []
        for idx_c, r in enumerate(cell):
            feats_copy = dict(r["features"])
            if idx_c in cell_dtw:
                feats_copy["trajectory_dtw_deviation"] = cell_dtw[idx_c]
            cell_with_dtw.append({**r, "features": feats_copy})
        cell = cell_with_dtw

        baseline_vec: dict[str, float] = {}
        for fname in feature_names:
            vals = [float(r["features"][fname]) for r in cell if fname in r["features"] and math.isfinite(float(r["features"][fname]))]
            if vals:
                baseline_vec[fname] = round(float(np.median(vals)), 5)

        batter_baselines.append(
            {
                "player_id": player_id,
                "shot_type": shot_type,
                "view": view,
                "count": len(cell),
                "sessions": len(sessions),
                "distinct_grades": distinct_grades,
                "baseline": baseline_vec,
            }
        )

        # Compute per-delivery deviations from batter's own (shot_type, view) baseline
        for r in cell:
            devs = {}
            for fname, bval in baseline_vec.items():
                if fname in r["features"] and math.isfinite(float(r["features"][fname])):
                    devs[fname] = round(float(r["features"][fname]) - bval, 5)
            enriched.append(
                {
                    "action_id": r["action_id"],
                    "player_id": player_id,
                    "session_id": str(r["session_id"]),
                    "shot_type": shot_type,
                    "view": view,
                    "grade": int(r["grade"]),
                    "features": dict(r["features"]),
                    "deviations": devs,
                }
            )

        # Individual (player-specific) association — flag sparse cells as inconclusive
        if len(cell) < min_actions_per_cell:
            player_specific_trends.append(
                {
                    "player_id": player_id,
                    "shot_type": shot_type,
                    "view": view,
                    "count": len(cell),
                    "sessions": len(sessions),
                    "distinct_grades": distinct_grades,
                    "status": "inconclusive",
                    "reason": f"sparse_support (n={len(cell)} < {min_actions_per_cell})",
                    "features": {},
                }
            )
            continue
        if distinct_grades < min_distinct_grades:
            player_specific_trends.append(
                {
                    "player_id": player_id,
                    "shot_type": shot_type,
                    "view": view,
                    "count": len(cell),
                    "sessions": len(sessions),
                    "distinct_grades": distinct_grades,
                    "status": "inconclusive",
                    "reason": f"single_grade_only (distinct_grades={distinct_grades} < {min_distinct_grades})",
                    "features": {},
                }
            )
            continue

        cell_feats: dict[str, Any] = {}
        for fname in feature_names:
            pairs = [
                (float(r["features"][fname]) - baseline_vec[fname], float(r["grade"]))
                for r in cell
                if fname in baseline_vec and fname in r["features"] and math.isfinite(float(r["features"][fname]))
            ]
            if len(pairs) < min_actions_per_cell:
                continue
            xs = np.array([p[0] for p in pairs], dtype=np.float64)
            ys = np.array([p[1] for p in pairs], dtype=np.float64)
            rho = _spearman_rho(xs, ys)
            r_val = _pearson_r(xs, ys)
            slope = _linear_slope(xs, ys)
            cell_feats[fname] = {
                "spearman_rho": round(rho, 4) if rho is not None else None,
                "pearson_r": round(r_val, 4) if r_val is not None else None,
                "slope": round(slope, 4) if slope is not None else None,
                "direction": ("positive" if (rho or 0.0) > 0.05 else ("negative" if (rho or 0.0) < -0.05 else "flat")),
            }

        player_specific_trends.append(
            {
                "player_id": player_id,
                "shot_type": shot_type,
                "view": view,
                "count": len(cell),
                "sessions": len(sessions),
                "distinct_grades": distinct_grades,
                "status": "estimated",
                "reason": None,
                "features": cell_feats,
            }
        )

    # Shared (across-batter) within-batter deviation trends, controlling for (player, shot_type, view)
    # Sparse cells remain visible in individual diagnostics only.
    eligible_cells = {(r["player_id"], r["shot_type"], r["view"])
                      for r in player_specific_trends if r["status"] == "estimated"}
    pool = [r for r in enriched if (r["player_id"], r["shot_type"], r["view"]) in eligible_cells]

    shared_trends = _shared_estimates(pool, player_specific_trends, bootstrap_samples, seed)
    for estimate in shared_trends.values():
        estimate["scope"] = "exploratory_pooled"

    # Track per-shot-type qualifying batter counts (each qualifying batter meets min_actions + min_distinct_grades)
    qualifying_by_shot: dict[str, set[str]] = defaultdict(set)
    for pt in player_specific_trends:
        if pt["status"] == "estimated":
            qualifying_by_shot[pt["shot_type"]].add(pt["player_id"])
    shot_family_eligibility = {
        st: {
            "qualifying_batters": len(qualifying_by_shot.get(st, set())),
            "min_required_batters": int(min_qualifying_batters_per_shot_type),
            "eligible_for_shared_claim": len(qualifying_by_shot.get(st, set())) >= int(min_qualifying_batters_per_shot_type),
            "status": (
                "eligible"
                if len(qualifying_by_shot.get(st, set())) >= int(min_qualifying_batters_per_shot_type)
                else "inconclusive_insufficient_batters"
            ),
        }
        for st in sorted({r["shot_type"] for r in enriched})
    }
    family_trends = {}
    for shot, gate in shot_family_eligibility.items():
        if not gate["eligible_for_shared_claim"]:
            continue
        estimates = _shared_estimates(
            [r for r in pool if r["shot_type"] == shot],
            [r for r in player_specific_trends if r["shot_type"] == shot],
            bootstrap_samples, seed,
        )
        for result in estimates.values():
            sessions = result.get("cross_session_persistence") or {}
            omitted = result.get("leave_one_batter_out") or {}
            result["robust_across_sessions_and_batters"] = bool(
                result["players"] >= min_qualifying_batters_per_shot_type
                and sessions.get("eligible_sessions", 0) >= 2
                and sessions.get("persistence_rate") == 1.0
                and omitted.get("sign_consistent")
            )
        family_trends[shot] = estimates
    total_qualifying_batters = len({pt["player_id"] for pt in player_specific_trends if pt["status"] == "estimated"})

    return {
        "schema_version": 2,
        "representation_metric": "pre_cutoff_latent_dtw" if trajectory_metric == "cosine" else f"pre_cutoff_{trajectory_metric}_dtw",
        "interpretation_note": (
            "Observational associations between within-batter pre-impact movement deviations and "
            "execution grades (0=poor, 1=acceptable, 2=good). Baseline stance differences carry no "
            "penalty, and associations do not establish causal coaching effects."
        ),
        "criteria": {
            "min_actions_per_cell": min_actions_per_cell,
            "min_distinct_grades": min_distinct_grades,
            "min_qualifying_batters_per_shot_type": min_qualifying_batters_per_shot_type,
        },
        "summary": {
            "total_records": len(enriched),
            "players": len({r["player_id"] for r in enriched}),
            "qualifying_batters": total_qualifying_batters,
            "meets_shared_batter_gate": any(v["eligible_for_shared_claim"] for v in shot_family_eligibility.values()),
            "sessions": len({r["session_id"] for r in enriched}),
            "shot_types": sorted({r["shot_type"] for r in enriched}),
            "views": sorted({r["view"] for r in enriched}),
            "estimated_player_cells": sum(1 for p in player_specific_trends if p["status"] == "estimated"),
            "inconclusive_player_cells": sum(1 for p in player_specific_trends if p["status"] == "inconclusive"),
        },
        "shot_family_eligibility": shot_family_eligibility,
        "shared_trends": shared_trends,
        "shared_trends_by_shot": family_trends,
        "player_specific_trends": player_specific_trends,
        "batter_baselines": batter_baselines,
        "deviations": enriched,
    }


def _save_movement_deviation_plot(report: dict[str, Any], output_path: Path) -> Path | None:
    """Plot within-batter movement deviations against execution grades (0/1/2) per batter."""
    rows = report.get("deviations") or []
    if not rows:
        return None

    # Pick up to 4 features with the largest absolute shared Spearman rho
    ranked = sorted(
        MOVEMENT_FEATURES,
        key=lambda item: abs(report["shared_trends"].get(item[0], {}).get("spearman_rho") or 0.0),
        reverse=True,
    )[:4]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=130)
    axes_flat = axes.ravel()
    players = sorted({r["player_id"] for r in rows})
    cmap = plt.get_cmap("tab10")
    color_map = {pid: cmap(i % 10) for i, pid in enumerate(players)}

    for ax, (fname, label) in zip(axes_flat, ranked):
        pts = [(r["deviations"][fname], r["grade"], r["player_id"]) for r in rows if fname in r["deviations"]]
        if not pts:
            ax.set_title(label)
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            continue
        for pid in players:
            sub = [p for p in pts if p[2] == pid]
            if not sub:
                continue
            ax.scatter(
                [p[0] for p in sub],
                [p[1] for p in sub],
                s=34,
                alpha=0.82,
                color=color_map[pid],
                label=pid if len(players) <= 8 else None,
            )
        ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=0.9)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["0 Poor", "1 Acceptable", "2 Good"])
        st = report["shared_trends"].get(fname, {})
        rho = st.get("spearman_rho")
        ci = st.get("spearman_rho_ci95") or {}
        rho_txt = f"rho={rho:+.2f}" if rho is not None else "inconclusive"
        if ci.get("low") is not None and ci.get("high") is not None:
            rho_txt += f" [{ci['low']:+.2f}, {ci['high']:+.2f}]"
        ax.set_title(f"{label}\n({rho_txt})", fontsize=9.5)
        ax.set_xlabel("Deviation from batter's own baseline (x - median)")
        ax.grid(alpha=0.22)

    if len(players) <= 8:
        handles, labels_l = axes_flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels_l, loc="lower center", ncol=min(len(players), 4), fontsize=8.5, frameon=False)
    fig.suptitle("Within-Batter Pre-Impact Movement Deviations vs. Execution Grade (Associational)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def run_movement_analysis(
    actions: Sequence[ActionRecord],
    output_dir: str | Path,
    *,
    base_dir: Path | None = None,
    backend: str = "mock",
    horizon_ms: int = 200,
    feature_cache_dir: Path | None = None,
    yolo_weights: str | Path | None = None,
    bundle_path: str | Path | None = None,
    fps_options: dict | None = None,
    min_actions_per_cell: int = 5,
    min_distinct_grades: int = 2,
    min_qualifying_batters_per_shot_type: int = 5,
    bootstrap_samples: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract strictly pre-cutoff biomechanics & trajectories for development actions and run RQ2 analysis."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = None
    if bundle_path is not None:
        if not Path(bundle_path).is_file():
            raise ValueError("Movement analysis bundle was not found")
        from .inference import CricketPredictor

        predictor = CricketPredictor(bundle_path)
        extractor = predictor.extractor
        backend = extractor.backend
    else:
        extractor = CricketFeatureExtractor(backend=backend, enable_dino=False, yolo_weights=yolo_weights)
    cache = FeatureCache(feature_cache_dir) if feature_cache_dir is not None else None

    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for action in actions:
        if fps_options and not action.fps_eligible_for_horizon(horizon_ms, **fps_options):
            skipped.append({"action_id": action.action_id, "reason": "below_protocol_fps"})
            continue
        if action.labels.shot_type == "unknown":
            skipped.append({"action_id": action.action_id, "reason": "unknown_shot_family"})
            continue
        if action.labels.technique.overall not in (0, 1, 2):
            skipped.append({"action_id": action.action_id, "reason": "unknown_technique_grade"})
            continue
        if action.earliest_contact_time_ms() is None:
            skipped.append({"action_id": action.action_id, "reason": "missing_contact_reference"})
            continue
        try:
            seq = (
                cache.get_or_extract(action, extractor, base_dir=base_dir, horizon_ms=horizon_ms)
                if cache is not None
                else extractor.extract(action, base_dir=base_dir, horizon_ms=horizon_ms, include_post_contact=False)
            )
        except (ExtractionError, OSError, ValueError) as error:
            skipped.append({"action_id": action.action_id, "reason": str(error)})
            continue

        latent_traj = None
        if predictor is not None:
            try:
                latent_traj = predictor._run_sequence_tensors(seq)["embedding"]
            except (ValueError, RuntimeError, KeyError) as exc:
                skipped.append({"action_id": action.action_id, "reason": f"latent extraction failed: {exc}"})
                continue

        # Record each available camera view separately tagged with its effective camera_angle
        extracted_any = False
        for view in ("side", "front"):
            asset = action.cameras.get(view)
            if asset is None:
                continue
            feats = summarize_sequence_movement(seq, view)
            if feats is None:
                continue
            pose_traj = extract_precutoff_pose_trajectory(seq, view)
            extracted_any = True
            records.append(
                {
                    "action_id": action.action_id,
                    "player_id": action.player.player_id,
                    "session_id": action.session_id,
                    "shot_type": action.labels.shot_type,
                    "view": asset.effective_camera_angle(),
                    "grade": int(action.labels.technique.overall),
                    "features": feats,
                    "trajectory": latent_traj if latent_traj is not None else pose_traj,
                }
            )
        if not extracted_any:
            skipped.append({"action_id": action.action_id, "reason": "insufficient_pose_frames"})

    report = analyze_movement_records(
        records,
        min_actions_per_cell=min_actions_per_cell,
        min_distinct_grades=min_distinct_grades,
        min_qualifying_batters_per_shot_type=min_qualifying_batters_per_shot_type,
        trajectory_metric="cosine" if predictor is not None else "euclidean",
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    report["horizon_ms"] = int(horizon_ms)
    report["backend"] = backend
    report["trajectory_source"] = "tcn_precutoff_latent" if predictor is not None else "causal_biomechanics"
    report["skipped"] = skipped
    plot_path = _save_movement_deviation_plot(report, out_dir / "movement_deviations.png")
    report["plot_path"] = str(plot_path) if plot_path is not None else None
    write_json(out_dir / "movement_analysis.json", report)
    return report
