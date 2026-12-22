"""Fast development-only audit of context vs pure pose/bat/ball signal on human_v1 (NEVER reads test.jsonl)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cricketlab.splits import player_group_folds
from cricketlab.storage import read_actions
from scripts.diagnose_human_v1_dev import eval_probs, load_cached_sequences, summarize_sequence

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "human_v1" / "splits" / "train.jsonl"
VAL_PATH = ROOT / "data" / "human_v1" / "splits" / "validation.jsonl"


def main() -> None:
    train = read_actions(TRAIN_PATH)
    val = read_actions(VAL_PATH)

    tr200 = load_cached_sequences(train, 200, True)
    seq0 = tr200[0][1]
    print("Modality shapes:", {k: tuple(v.shape) for k, v in seq0.modalities.items()})
    print("Sample context[0]:", np.round(seq0.modalities["context"][0], 4))
    print("Sample context[-1]:", np.round(seq0.modalities["context"][-1], 4))

    for h in (200, 300, 500):
        tr = load_cached_sequences(train, h, True)
        va = load_cached_sequences(val, h, True)
        y_tr = np.array([a.labels.technique.overall for a, _ in tr], dtype=int)
        p_tr = [a.player.player_id for a, _ in tr]
        y_va = np.array([a.labels.technique.overall for a, _ in va], dtype=int)
        folds = player_group_folds(y_tr.tolist(), p_tr, seed=42, max_splits=5)
        med = float(np.median(y_tr))
        print(f"\n=== HORIZON {h} ms (med={med}, tr_med_MAE={np.mean(np.abs(y_tr - med)):.4f}, val_med_MAE={np.mean(np.abs(y_va - med)):.4f}) ===")

        mod_groups = [
            ("context_only", ("context",)),
            ("bat_only_nocx", ("side_bat",)),
            ("ball_only_nocx", ("side_ball",)),
            ("bat+ball_nocx", ("side_bat", "side_ball")),
            ("pose_only_nocx", ("side_pose",)),
            ("pose+bat_nocx", ("side_pose", "side_bat")),
            ("pose+bat+ball_nocx", ("side_pose", "side_bat", "side_ball")),
            ("pose+bat+ball+cx", ("side_pose", "side_bat", "side_ball", "context")),
        ]
        for name, mods in mod_groups:
            X_tr = np.stack([summarize_sequence(s, mods) for _, s in tr], axis=0)
            X_va = np.stack([summarize_sequence(s, mods) for _, s in va], axis=0)
            oof = np.zeros((len(y_tr), 3))
            oof_r = np.zeros(len(y_tr))
            for itr, iva in folds:
                pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.05, max_iter=1000))])
                pipe.fit(X_tr[itr], y_tr[itr])
                oof[iva] = pipe.predict_proba(X_tr[iva])
                rpipe = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=100.0))])
                rpipe.fit(X_tr[itr], y_tr[itr].astype(float))
                oof_r[iva] = np.clip(rpipe.predict(X_tr[iva]), 0.0, 2.0)

            pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.05, max_iter=1000))])
            pipe.fit(X_tr, y_tr)
            pv = pipe.predict_proba(X_va)

            rpipe = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=100.0))])
            rpipe.fit(X_tr, y_tr.astype(float))
            rv = np.clip(rpipe.predict(X_va), 0.0, 2.0)

            cv_m = eval_probs(oof, y_tr)
            va_m = eval_probs(pv, y_va)
            cv_rmae = float(np.mean(np.abs(y_tr - oof_r)))
            va_rmae = float(np.mean(np.abs(y_va - rv)))
            print(
                f"  {name:20s} (D={X_tr.shape[1]:3d}) | "
                f"LR CV={cv_m['exp_mae']:.4f} (kw={cv_m['kappa_w']:+.3f}) Val={va_m['exp_mae']:.4f} "
                f"(arg={va_m['arg_mae']:.4f} F1={va_m['macro_f1']:.3f} kw={va_m['kappa_w']:+.3f} B={va_m['brier']:.3f}) | "
                f"Ridge CV={cv_rmae:.4f} Val={va_rmae:.4f}"
            )


if __name__ == "__main__":
    main()
