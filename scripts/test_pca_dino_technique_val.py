"""Development-only test of train-fitted PCA-compressed DINOv3 + Pose + Bat/Ball for Technique Quality.

Strictly NEVER reads `test.jsonl`. Reuses already-cached real GPU features in `runs/human_v1/feature_cache`,
fits PCA strictly on valid `train.jsonl` DINOv3 frames, replaces `side_dino` (3840-D -> k-D) in-memory,
and runs a 3-seed regularized TCN comparison on `validation.jsonl` against `C01` (no DINO).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from cricketlab.evaluation import _median_prior_rows, compare_models_paired, summarize_horizon_predictions
from cricketlab.features import BASE_MODALITIES, DINO_MODALITIES, MultimodalSequence
from cricketlab.model import (
    CricketMultiTaskNet,
    EMBEDDING_DIM,
    ModalityScalerState,
    coral_logits_to_probs,
    coral_ordinal_loss,
    hierarchical_loss,
    hierarchical_probs,
    supervised_contrastive_loss,
)
from cricketlab.schemas import CONTACT_CLASSES, SHOT_TYPES
from cricketlab.storage import read_actions, write_json
from cricketlab.training import (
    DEFAULT_LOSS_WEIGHTS,
    PreparedSample,
    _class_weights,
    _encode_targets,
    _fit_calibrators,
    collate_sequences,
    expected_grade_loss,
    training_ood_threshold,
)
from scripts.diagnose_human_v1_dev import load_cached_sequences

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/human_v1/splits/train.jsonl"
VAL_PATH = ROOT / "data/human_v1/splits/validation.jsonl"
OUT_PATH = ROOT / "runs/human_v1/val_tuning/pca_dino_technique_summary.json"
HORIZONS = (500, 300, 200)
SEEDS = (42, 43, 44)


def _compress_sequences(
    tr_by_h: dict[int, list[tuple[Any, MultimodalSequence]]],
    va_by_h: dict[int, list[tuple[Any, MultimodalSequence]]],
    n_components: int,
) -> tuple[list[PreparedSample], list[PreparedSample]]:
    # Fit StandardScaler + PCA strictly on valid train side_dino frames only
    frames = []
    for h in HORIZONS:
        for _, seq in tr_by_h[h]:
            arr = seq.modalities["side_dino"]
            m = seq.masks["side_dino"] > 0.05
            if m.any():
                frames.append(arr[m])
    X_all = np.concatenate(frames, axis=0)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_all)
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_std)

    def _transform_seq(seq: MultimodalSequence) -> MultimodalSequence:
        mods = {k: v.copy() for k, v in seq.modalities.items()}
        masks = {k: v.copy() for k, v in seq.masks.items()}
        arr = mods["side_dino"]
        m = masks["side_dino"] > 0.05
        proj = np.zeros((arr.shape[0], n_components), dtype=np.float32)
        if m.any():
            proj[m] = pca.transform(scaler.transform(arr[m])).astype(np.float32)
        mods["side_dino"] = proj
        mods["front_dino"] = np.zeros((arr.shape[0], n_components), dtype=np.float32)
        return MultimodalSequence(
            action_id=seq.action_id,
            timestamps_ms=seq.timestamps_ms,
            frame_ends_ms=seq.frame_ends_ms,
            modalities=mods,
            masks=masks,
            input_quality=seq.input_quality,
            nominal_horizon_ms=seq.nominal_horizon_ms,
            effective_lead_time_ms=seq.effective_lead_time_ms,
            contact_ms=seq.contact_ms,
        )

    def _to_samples(by_h):
        out = []
        for h in HORIZONS:
            for action, seq in by_h[h]:
                tech_t, attr_t, contact_t, shot_t, outcome_t = _encode_targets(action)
                out.append(
                    PreparedSample(
                        action=action,
                        horizon_ms=h,
                        sequence=_transform_seq(seq),
                        technique_target=tech_t,
                        attribute_targets=attr_t,
                        contact_target=contact_t,
                        shot_type_target=shot_t,
                        outcome_target=outcome_t,
                    )
                )
        return out

    return _to_samples(tr_by_h), _to_samples(va_by_h)


def _eval_config(tr_samples: list[PreparedSample], va_samples: list[PreparedSample], train_actions, val_actions, *, hierarchical: bool, mae_w: float) -> dict[str, Any]:
    selected_mods = tuple(BASE_MODALITIES) + tuple(DINO_MODALITIES)
    med_by_h = {h: _median_prior_rows(train_actions, val_actions, h) for h in HORIZONS}
    scaler = ModalityScalerState.fit([(s.sequence.modalities, s.sequence.masks) for s in tr_samples], selected_mods)
    seed_rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(1)
        net = CricketMultiTaskNet(
            scaler.dims,
            hidden_dim=48,
            embedding_dim=EMBEDDING_DIM,
            temporal_encoder="tcn",
            fusion_mode="gated",
            dropout=0.35,
            enable_outcome_head=False,
            enable_dynamics_aux_head=False,
        )
        lw = {**DEFAULT_LOSS_WEIGHTS, "expected_grade_mae": mae_w, "attributes": 0.0, "contact": 0.3, "shot_type": 0.2, "contrastive": 0.1}
        contact_w = _class_weights([s.contact_target for s in tr_samples], len(CONTACT_CLASSES), "cpu")
        shot_w = _class_weights([s.shot_type_target for s in tr_samples], len(SHOT_TYPES), "cpu")
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=3e-2)
        rng = np.random.default_rng(seed)
        for _ in range(12):
            net.train()
            order = rng.permutation(len(tr_samples))
            for start in range(0, len(order), 32):
                batch = [tr_samples[int(i)] for i in order[start : start + 32]]
                mods, masks, last_idx = collate_sequences(batch, scaler, "cpu")
                out = net(mods, masks)
                rows = torch.arange(len(batch))
                tech_logits = out["technique_logits"][rows, last_idx]
                contact_logits = out["contact_logits"][rows, last_idx]
                shot_logits = out["shot_type_logits"][rows, last_idx]
                emb = out["embedding"][rows, last_idx]
                tech_t = torch.tensor([s.technique_target for s in batch], dtype=torch.long)
                contact_t = torch.tensor([s.contact_target for s in batch], dtype=torch.long)
                shot_t = torch.tensor([s.shot_type_target for s in batch], dtype=torch.long)
                loss = lw["technique"] * (hierarchical_loss(tech_logits, tech_t) if hierarchical else coral_ordinal_loss(tech_logits, tech_t, tech_t >= 0))
                if mae_w > 0:
                    loss = loss + mae_w * expected_grade_loss(tech_logits, tech_t, hierarchical=hierarchical)
                if (contact_t >= 0).any():
                    loss = loss + lw["contact"] * F.cross_entropy(contact_logits[contact_t >= 0], contact_t[contact_t >= 0], weight=contact_w)
                if (shot_t >= 0).any():
                    loss = loss + lw["shot_type"] * F.cross_entropy(shot_logits[shot_t >= 0], shot_t[shot_t >= 0], weight=shot_w)
                if (tech_t >= 0).sum() >= 2:
                    loss = loss + lw["contrastive"] * supervised_contrastive_loss(emb[tech_t >= 0], tech_t[tech_t >= 0])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()

        net.eval()
        cal = _fit_calibrators(net, scaler, va_samples, "cpu", hierarchical=hierarchical)
        # Build OOD threshold from train
        nearest = {}
        for s in tr_samples:
            aid = s.action.action_id
            if aid not in nearest or s.horizon_ms < nearest[aid].horizon_ms:
                nearest[aid] = s
        canon = list(nearest.values())
        with torch.inference_mode():
            m_tr, k_tr, l_tr = collate_sequences(canon, scaler, "cpu")
            o_tr = net(m_tr, k_tr)
            ref_emb = o_tr["embedding"][torch.arange(len(canon)), l_tr].numpy()
            m_va, k_va, l_va = collate_sequences(va_samples, scaler, "cpu")
            o_va = net(m_va, k_va)
            va_emb = o_va["embedding"][torch.arange(len(va_samples)), l_va].numpy()
            va_tlog = o_va["technique_logits"][torch.arange(len(va_samples)), l_va]
        ood_thr = training_ood_threshold(ref_emb, k=3, percentile=95.0, query_embeddings=va_emb)

        by_h_rows: dict[int, list[dict[str, Any]]] = {h: [] for h in HORIZONS}
        for i, s in enumerate(va_samples):
            sims = ref_emb @ va_emb[i]
            kth = float(np.partition(sims, -3)[-3])
            ood_d = float(np.clip(1.0 - kth, 0.0, 2.0))
            T = float(cal["by_horizon"].get(str(s.horizon_ms), cal["global"])["technique"])
            probs_t = (hierarchical_probs if hierarchical else coral_logits_to_probs)(va_tlog[i : i + 1] / T)[0].numpy()
            tech_probs = {"poor": float(probs_t[0]), "acceptable": float(probs_t[1]), "good": float(probs_t[2])}
            status = "out_of_distribution" if ood_d > ood_thr else "prediction_available"
            by_h_rows[s.horizon_ms].append(
                {
                    "action_id": s.action.action_id,
                    "player_id": s.action.player.player_id,
                    "session_id": s.action.session_id,
                    "horizon_ms": s.horizon_ms,
                    "status": status,
                    "truth": {
                        "technique": s.action.labels.technique.overall,
                        "contact": s.action.labels.contact.contact_class,
                        "shot_type": s.action.labels.shot_type,
                        "outcome": s.action.labels.outcome.outcome_class,
                    },
                    "prediction": {
                        "status": status,
                        "technique": tech_probs,
                        "expected_grade": tech_probs["acceptable"] + 2.0 * tech_probs["good"],
                        "contact": None,
                        "shot_type": {},
                    },
                }
            )
        res_h = {}
        for h in HORIZONS:
            sm = summarize_horizon_predictions(by_h_rows[h], bootstrap_samples=100, seed=seed)
            pm = compare_models_paired(by_h_rows[h], med_by_h[h], bootstrap_samples=200, seed=seed)
            t = sm["technique"]
            res_h[str(h)] = {
                "exp_mae": t["expected_grade_mae"],
                "arg_mae": t["argmax_mae"],
                "macro_f1": t["macro_f1"],
                "kappa": t["weighted_kappa"],
                "brier": t["brier"],
                "ece": t["ece"],
                "cov": sm["coverage"],
                "diff_med": pm["expected_grade_mae"]["diff_model_minus_baseline"],
            }
        seed_rows.append(res_h)

    agg = {}
    for h in HORIZONS:
        hs = str(h)
        agg[hs] = {
            k: round(float(np.mean([sr[hs][k] for sr in seed_rows if sr[hs][k] is not None])), 4)
            for k in ("exp_mae", "arg_mae", "macro_f1", "kappa", "brier", "ece", "cov", "diff_med")
        }
    return agg


def main() -> None:
    train_actions = read_actions(TRAIN_PATH)
    val_actions = read_actions(VAL_PATH)
    tr_by_h = {h: load_cached_sequences(train_actions, h, enable_dino=True) for h in HORIZONS}
    va_by_h = {h: load_cached_sequences(val_actions, h, enable_dino=True) for h in HORIZONS}

    summary = {}
    for k in (8, 16, 32):
        tr_s, va_s = _compress_sequences(tr_by_h, va_by_h, n_components=k)
        for label, hier, mae_w in [("ord", False, 0.0), ("hier_mae", True, 0.5)]:
            name = f"pose_bat_ball_pca{k}dino_{label}"
            agg = _eval_config(tr_s, va_s, train_actions, val_actions, hierarchical=hier, mae_w=mae_w)
            summary[name] = agg
            m2, m3, m5 = agg["200"], agg["300"], agg["500"]
            print(
                f"{name:32s} | "
                f"200ms: MAE={m2['exp_mae']:.4f} (diff={m2['diff_med']:+.4f}, arg={m2['arg_mae']:.3f}, F1={m2['macro_f1']:.3f}, kw={m2['kappa']:+.3f}) | "
                f"300ms: MAE={m3['exp_mae']:.4f} (kw={m3['kappa']:+.3f}) | "
                f"500ms: MAE={m5['exp_mae']:.4f} (kw={m5['kappa']:+.3f})",
                flush=True,
            )
    write_json(OUT_PATH, summary)
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
