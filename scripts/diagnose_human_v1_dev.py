"""Development-only diagnostic on human_v1 cached real GPU features (NEVER reads test.jsonl).

Part A: Diagnoses overfitting, temperature scaling, and per-class recall on the saved
        validation-only ablation bundles (`runs/human_v1/ablations_val/*.joblib`).
Part B: Probes true pre-contact signal strength across each modality (SAM 3D Body pose,
        DINOv3 visual embeddings, YOLO bat/ball tracks) using strictly player-grouped
        inner CV on `train` (19 players) + evaluation on `validation` (12 unseen players).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cricketlab.features import CricketFeatureExtractor, FeatureCache
from cricketlab.schemas import SHOT_TYPES, CONTACT_CLASSES
from cricketlab.splits import player_group_folds
from cricketlab.storage import read_actions
from cricketlab.training import load_bundle

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "runs" / "human_v1" / "feature_cache"
TRAIN_PATH = ROOT / "data" / "human_v1" / "splits" / "train.jsonl"
VAL_PATH = ROOT / "data" / "human_v1" / "splits" / "validation.jsonl"
ABL_DIR = ROOT / "runs" / "human_v1" / "ablations_val"


def load_cached_sequences(actions, horizon_ms: int, enable_dino: bool = True):
    cache = FeatureCache(CACHE_DIR)
    extractor = CricketFeatureExtractor(
        backend="real",
        enable_dino=enable_dino,
        yolo_weights=".models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt",
    )
    items = []
    for action in actions:
        target = cache._cache_path(action, extractor, horizon_ms)
        if not target.is_file():
            continue
        seq = cache._load(target, action, horizon_ms)
        if seq is None:
            continue
        items.append((action, seq))
    return items


def summarize_sequence(seq, modalities: tuple[str, ...]) -> np.ndarray:
    """Strictly causal temporal summary of pre-cutoff frames (mean, std, last, last-first)."""
    parts = []
    for mod in modalities:
        arr = np.asarray(seq.modalities[mod], dtype=np.float32)  # (T, D)
        q = np.asarray(seq.masks[mod], dtype=np.float32)  # (T,)
        valid = q > 0.05
        if valid.any():
            sub = arr[valid]
            mean = sub.mean(axis=0)
            std = sub.std(axis=0)
            last = sub[-1]
            delta = sub[-1] - sub[0]
            cov = np.array([valid.mean()], dtype=np.float32)
        else:
            d = arr.shape[1]
            mean = np.zeros(d, dtype=np.float32)
            std = np.zeros(d, dtype=np.float32)
            last = np.zeros(d, dtype=np.float32)
            delta = np.zeros(d, dtype=np.float32)
            cov = np.array([0.0], dtype=np.float32)
        if mod == "side_dino":
            # High-dim visual embedding: keep mean + last + delta (avoid noisy std on 768D)
            parts.extend([mean, last, delta, cov])
        else:
            parts.extend([mean, std, last, delta, cov])
    return np.concatenate(parts, axis=0)


def eval_probs(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    exp_grade = probs[:, 1] + 2.0 * probs[:, 2]
    pred = probs.argmax(axis=1)
    mae = float(np.mean(np.abs(y - exp_grade)))
    amae = float(np.mean(np.abs(y - pred)))
    f1 = float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))
    kw = float(cohen_kappa_score(y, pred, weights="quadratic")) if len(set(pred)) > 1 else 0.0
    onehot = np.eye(3)[y]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    rec = {
        f"r{c}": round(float(np.mean(pred[y == c] == c)) if (y == c).any() else 0.0, 3)
        for c in (0, 1, 2)
    }
    return {
        "exp_mae": round(mae, 4),
        "arg_mae": round(amae, 4),
        "macro_f1": round(f1, 4),
        "kappa_w": round(kw, 4),
        "brier": round(brier, 4),
        **rec,
    }


def fit_ordinal_logreg(X_tr, y_tr, X_ev, C: float = 0.1, n_pca: int | None = 32):
    """Simple regularized 2-threshold CORAL-style ordinal logistic regression (P(y>=1), P(y>=2))."""
    steps = [("scaler", StandardScaler())]
    if n_pca is not None and X_tr.shape[1] > n_pca:
        steps.append(("pca", PCA(n_components=min(n_pca, X_tr.shape[0] - 2), random_state=42)))
    pipe = Pipeline(steps)
    Z_tr = pipe.fit_transform(X_tr)
    Z_ev = pipe.transform(X_ev)

    clf1 = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
    clf2 = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
    clf1.fit(Z_tr, (y_tr >= 1).astype(int))
    clf2.fit(Z_tr, (y_tr >= 2).astype(int))
    p_ge1 = clf1.predict_proba(Z_ev)[:, 1]
    p_ge2 = np.minimum(p_ge1, clf2.predict_proba(Z_ev)[:, 1])
    p0 = np.clip(1.0 - p_ge1, 1e-6, 1.0)
    p1 = np.clip(p_ge1 - p_ge2, 1e-6, 1.0)
    p2 = np.clip(p_ge2, 1e-6, 1.0)
    probs = np.stack([p0, p1, p2], axis=1)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def fit_multinomial_logreg(X_tr, y_tr, X_ev, C: float = 0.1, n_pca: int | None = 32, balanced: bool = False):
    steps = [("scaler", StandardScaler())]
    if n_pca is not None and X_tr.shape[1] > n_pca:
        steps.append(("pca", PCA(n_components=min(n_pca, X_tr.shape[0] - 2), random_state=42)))
    steps.append(("clf", LogisticRegression(C=C, max_iter=1000, class_weight="balanced" if balanced else None)))
    pipe = Pipeline(steps)
    pipe.fit(X_tr, y_tr)
    return pipe.predict_proba(X_ev)


def fit_ridge_reg(X_tr, y_tr, X_ev, alpha: float = 100.0, n_pca: int | None = 32):
    steps = [("scaler", StandardScaler())]
    if n_pca is not None and X_tr.shape[1] > n_pca:
        steps.append(("pca", PCA(n_components=min(n_pca, X_tr.shape[0] - 2), random_state=42)))
    steps.append(("reg", Ridge(alpha=alpha)))
    pipe = Pipeline(steps)
    pipe.fit(X_tr, y_tr.astype(np.float32))
    return np.clip(pipe.predict(X_ev), 0.0, 2.0)


def main():
    print("=== PART A: SAVED ABLATION BUNDLES INSPECTION ===")
    for name in ["baseline_1", "baseline_2", "baseline_3", "baseline_4", "baseline_5", "full_model", "full_model_aux_dynamics"]:
        p = ABL_DIR / f"{name}.joblib"
        if not p.is_file():
            continue
        b = load_bundle(p)
        cal = b.get("calibrators", {})
        hist = b.get("training_history", [])
        ep0 = hist[0] if hist else {}
        ep_last = hist[-1] if hist else {}
        enc = str(b.get("temporal_encoder") or b.get("model_config", {}).get("temporal_encoder") or "")
        mods = b.get("active_modalities") or b.get("model_config", {}).get("active_modalities") or []
        print(
            f"{name:25s} | enc={enc:10s} | mods={len(mods)} "
            f"| tech_T={cal.get('technique_temperature')} | ep1_loss={ep0.get('train_loss')} -> ep{len(hist)}_loss={ep_last.get('train_loss')} "
            f"| ood_thr={b.get('ood_threshold')}"
        )

    train_actions = read_actions(TRAIN_PATH)
    val_actions = read_actions(VAL_PATH)

    print("\n=== PART B: MODALITY SIGNAL PROBE (5-FOLD PLAYER-GROUPED TRAIN CV + UNSEEN VAL) ===")
    mod_sets = {
        "pose_only": ("side_pose", "context"),
        "bat_ball_only": ("side_bat", "side_ball", "context"),
        "pose+bat+ball": ("side_pose", "side_bat", "side_ball", "context"),
        "dino_only": ("side_dino", "context"),
        "pose+dino": ("side_pose", "side_dino", "context"),
        "all_modalities": ("side_pose", "side_bat", "side_ball", "side_dino", "context"),
    }

    for horizon in (200, 300, 500):
        tr_items = load_cached_sequences(train_actions, horizon, enable_dino=True)
        va_items = load_cached_sequences(val_actions, horizon, enable_dino=True)
        y_tr = np.array([a.labels.technique.overall for a, _ in tr_items], dtype=int)
        p_tr = [a.player.player_id for a, _ in tr_items]
        y_va = np.array([a.labels.technique.overall for a, _ in va_items], dtype=int)
        med = float(np.median(y_tr))
        med_cv_mae = float(np.mean(np.abs(y_tr - med)))
        med_va_mae = float(np.mean(np.abs(y_va - med)))
        print(f"\n--- HORIZON {horizon} ms (train={len(tr_items)}, val={len(va_items)}, median={med}, med_tr_MAE={med_cv_mae:.4f}, med_val_MAE={med_va_mae:.4f}) ---")
        folds = player_group_folds(y_tr.tolist(), p_tr, seed=42, max_splits=5)

        for mname, mods in mod_sets.items():
            X_tr = np.stack([summarize_sequence(seq, mods) for _, seq in tr_items], axis=0)
            X_va = np.stack([summarize_sequence(seq, mods) for _, seq in va_items], axis=0)

            # 1) Regularized Ridge (direct 0-2 expected grade) via inner player-CV + val
            best_alpha, best_cv_ridge = None, 999.0
            for alpha in (1.0, 10.0, 50.0, 200.0, 1000.0):
                oof = np.zeros(len(y_tr), dtype=np.float32)
                for idx_tr, idx_va in folds:
                    oof[idx_va] = fit_ridge_reg(X_tr[idx_tr], y_tr[idx_tr], X_tr[idx_va], alpha=alpha, n_pca=24)
                mae_cv = float(np.mean(np.abs(y_tr - oof)))
                if mae_cv < best_cv_ridge:
                    best_cv_ridge, best_alpha = mae_cv, alpha
            va_pred_ridge = fit_ridge_reg(X_tr, y_tr, X_va, alpha=best_alpha, n_pca=24)
            va_ridge_mae = float(np.mean(np.abs(y_va - va_pred_ridge)))

            # 2) Regularized Multinomial LogReg (unbalanced, natural priors) via inner player-CV + val
            best_c, best_cv_lr = None, 999.0
            for C in (0.01, 0.05, 0.2, 1.0):
                oof_p = np.zeros((len(y_tr), 3), dtype=np.float32)
                for idx_tr, idx_va in folds:
                    oof_p[idx_va] = fit_multinomial_logreg(X_tr[idx_tr], y_tr[idx_tr], X_tr[idx_va], C=C, n_pca=24, balanced=False)
                mae_cv = eval_probs(oof_p, y_tr)["exp_mae"]
                if mae_cv < best_cv_lr:
                    best_cv_lr, best_c = mae_cv, C
            va_probs_lr = fit_multinomial_logreg(X_tr, y_tr, X_va, C=best_c, n_pca=24, balanced=False)
            va_lr = eval_probs(va_probs_lr, y_va)

            # 3) Regularized Ordinal LogReg (balanced)
            oof_ord = np.zeros((len(y_tr), 3), dtype=np.float32)
            for idx_tr, idx_va in folds:
                oof_ord[idx_va] = fit_ordinal_logreg(X_tr[idx_tr], y_tr[idx_tr], X_tr[idx_va], C=0.05, n_pca=24)
            cv_ord = eval_probs(oof_ord, y_tr)
            va_ord = eval_probs(fit_ordinal_logreg(X_tr, y_tr, X_va, C=0.05, n_pca=24), y_va)

            print(
                f"  {mname:15s} (D={X_tr.shape[1]:4d}) | "
                f"Ridge(a={best_alpha:>5}) CV={best_cv_ridge:.4f} Val={va_ridge_mae:.4f} | "
                f"LogReg(C={best_c:<4}) CV={best_cv_lr:.4f} Val={va_lr['exp_mae']:.4f} (arg={va_lr['arg_mae']:.4f}, F1={va_lr['macro_f1']:.3f}, kw={va_lr['kappa_w']:.3f}, B={va_lr['brier']:.3f}) | "
                f"OrdBal CV={cv_ord['exp_mae']:.4f} Val={va_ord['exp_mae']:.4f} (kw={va_ord['kappa_w']:.3f})"
            )

        # Also check Shot Type (7-class) & Contact Success (4-class) signal on pose+dino!
        X_tr_pd = np.stack([summarize_sequence(seq, ("side_pose", "side_dino", "context")) for _, seq in tr_items], axis=0)
        X_va_pd = np.stack([summarize_sequence(seq, ("side_pose", "side_dino", "context")) for _, seq in va_items], axis=0)
        shot_map = {s: i for i, s in enumerate(SHOT_TYPES)}
        ys_tr = np.array([shot_map[a.labels.shot_type] for a, _ in tr_items])
        ys_va = np.array([shot_map[a.labels.shot_type] for a, _ in va_items])
        pipe_s = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=32, random_state=42)), ("c", LogisticRegression(C=0.2, max_iter=1000))])
        pipe_s.fit(X_tr_pd, ys_tr)
        ps_va = pipe_s.predict(X_va_pd)
        print(f"  [Bonus Shot-Type 7-class on pose+dino] Val acc={np.mean(ps_va == ys_va):.3f}, macro_F1={f1_score(ys_va, ps_va, average='macro', zero_division=0):.3f}")

        cmap = {c: i for i, c in enumerate(CONTACT_CLASSES)}
        c_tr_mask = [i for i, (a, _) in enumerate(tr_items) if a.labels.contact.contact_class in cmap]
        c_va_mask = [i for i, (a, _) in enumerate(va_items) if a.labels.contact.contact_class in cmap]
        yc_tr = np.array([cmap[tr_items[i][0].labels.contact.contact_class] for i in c_tr_mask])
        yc_va = np.array([cmap[va_items[i][0].labels.contact.contact_class] for i in c_va_mask])
        pipe_c = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=24, random_state=42)), ("c", LogisticRegression(C=0.1, max_iter=1000))])
        pipe_c.fit(X_tr_pd[c_tr_mask], yc_tr)
        pc_va = pipe_c.predict(X_va_pd[c_va_mask])
        print(f"  [Bonus Contact 4-class on pose+dino]   Val acc={np.mean(pc_va == yc_va):.3f}, macro_F1={f1_score(yc_va, pc_va, average='macro', zero_division=0):.3f}")


if __name__ == "__main__":
    main()
