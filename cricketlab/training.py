"""Multi-horizon causal training, masked multi-task losses, calibration, and bundle persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import torch
import torch.nn.functional as F

from .features import BASE_MODALITIES, CricketFeatureExtractor, DINO_MODALITIES, ExtractionError, FeatureCache, MultimodalSequence
from .model import (
    CricketMultiTaskNet,
    DYNAMICS_AUX_DIM,
    EMBEDDING_DIM,
    ModalityScalerState,
    coral_logits_to_probs,
    coral_ordinal_loss,
    hierarchical_loss,
    hierarchical_probs,
    supervised_contrastive_loss,
)
from .schemas import ActionRecord, CONTACT_CLASSES, HORIZONS_MS, OUTCOME_CLASSES, SHOT_TYPES, TECHNIQUE_ATTRIBUTES, TECHNIQUE_LABELS
from .splits import check_dataset_readiness, reserved_identities
from .storage import atomic_write


DEFAULT_LOSS_WEIGHTS = {
    "technique": 1.0,
    "expected_grade_mae": 0.0,
    "attributes": 0.4,
    "contact": 1.0,
    "shot_type": 0.5,
    "outcome": 0.0,
    "contrastive": 0.25,
    "dynamics_aux": 0.25,
}


def expected_grade_loss(logits: torch.Tensor, targets: torch.Tensor, *, hierarchical=False) -> torch.Tensor:
    """Optional absolute error term on ordinal expectations, excluding ungraded actions."""
    known = targets >= 0
    probs = (hierarchical_probs if hierarchical else coral_logits_to_probs)(logits[known])
    expected = probs[:, 1] + 2 * probs[:, 2]
    if not expected.numel():
        return expected.sum()
    return F.l1_loss(expected, targets[known].float())


@dataclass
class PreparedSample:
    action: ActionRecord
    horizon_ms: int
    sequence: MultimodalSequence
    technique_target: int          # -1 if unknown
    attribute_targets: dict[str, int]  # -1 if unknown
    contact_target: int            # -1 if unknown
    shot_type_target: int          # -1 for unknown, otherwise 0..len(SHOT_TYPES)-1
    outcome_target: int            # -1 if other_unknown
    dynamics_aux_target: np.ndarray | None = None  # training-only full-video swing dynamics target (DYNAMICS_AUX_DIM,)


def _extract_full_video_dynamics_targets(
    train_actions: Sequence[ActionRecord],
    extractor: CricketFeatureExtractor,
    *,
    base_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Extract standardized 8D full-swing biomechanics targets strictly from TRAINING clips only.

    Used purely as a training-time auxiliary regression target (Learning Using Privileged Information);
    no post-contact frames ever enter pre-contact model inputs, scalers, trackers, or inference.
    """
    raw: dict[str, np.ndarray] = {}
    for action in train_actions:
        if action.earliest_contact_time_ms() is None:
            continue
        try:
            full_seq = extractor.extract(
                action,
                base_dir=base_dir,
                horizon_ms=None,
                include_post_contact=True,
                collect_telemetry=False,
            )
        except (ExtractionError, OSError, ValueError):
            continue

        # Aggregate valid pose dynamics across available views (side preferred, averaged if dual)
        view_vecs: list[np.ndarray] = []
        for view in ("side", "front"):
            key = f"{view}_pose"
            if key not in full_seq.modalities or key not in full_seq.masks:
                continue
            mask = full_seq.masks[key] > 0.0
            if int(mask.sum()) < 3:
                continue
            f = full_seq.modalities[key][mask]
            if f.shape[1] < 24 or not np.isfinite(f).all():
                continue
            v = np.array(
                [
                    float(np.median(f[:, 11])),                         # head displacement median
                    float(np.max(f[:, 11])),                            # head displacement peak
                    float(np.median(f[:, 22])),                         # stride span median
                    float(np.median(np.abs(f[:, 23]))),                 # lateral balance offset
                    float(np.median(f[:, 12])),                         # shoulder-hip coil
                    float(np.max(np.abs(f[:, 13]))),                    # peak shoulder yaw
                    float(np.median(0.5 * (f[:, 15] + f[:, 18]))),      # wrist vertical height
                    float(np.max(np.maximum(f[:, 20], f[:, 21]))),      # peak swing wrist speed
                ],
                dtype=np.float32,
            )
            if np.isfinite(v).all():
                view_vecs.append(v)
        if view_vecs:
            raw[action.action_id] = np.mean(np.stack(view_vecs, axis=0), axis=0).astype(np.float32)

    if len(raw) < 2:
        return {}
    mat = np.stack(list(raw.values()), axis=0).astype(np.float64)
    mean = mat.mean(axis=0).astype(np.float32)
    std = mat.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-5, 1.0, std).astype(np.float32)
    return {
        aid: np.clip((vec - mean) / std, -5.0, 5.0).astype(np.float32)
        for aid, vec in raw.items()
    }


def _encode_targets(action: ActionRecord) -> tuple[int, dict[str, int], int, int, int]:
    tech_raw = action.labels.technique.overall
    tech_t = int(tech_raw) if tech_raw in (0, 1, 2) else -1
    attr_t = {
        name: (int(val) if (val := action.labels.technique.attributes.get(name, "unknown")) in (0, 1, 2) else -1)
        for name in TECHNIQUE_ATTRIBUTES
    }
    if action.labels.technique.coach_id.startswith("auto_sam3d"):
        tech_t = -1
        attr_t = dict.fromkeys(attr_t, -1)
    contact_raw = action.labels.contact.contact_class
    if action.labels.contact.evidence_source == "auto_sam3d_motion_draft":
        contact_raw = "unknown"
    contact_t = CONTACT_CLASSES.index(contact_raw) if contact_raw in CONTACT_CLASSES else -1
    shot_raw = action.labels.shot_type
    shot_t = SHOT_TYPES.index(shot_raw) if shot_raw in SHOT_TYPES else -1
    outcome_raw = action.labels.outcome.outcome_class
    outcome_t = OUTCOME_CLASSES.index(outcome_raw) if outcome_raw in OUTCOME_CLASSES and outcome_raw != "other_unknown" else -1
    return tech_t, attr_t, contact_t, shot_t, outcome_t


def prepare_multi_horizon_samples(
    actions: Sequence[ActionRecord],
    extractor: CricketFeatureExtractor,
    *,
    base_dir: Path | None = None,
    horizons_ms: Sequence[int] = HORIZONS_MS,
    feature_cache: FeatureCache | None = None,
    fps_options: dict | None = None,
) -> tuple[list[PreparedSample], list[dict[str, str]]]:
    """Extract strictly pre-contact samples for every action across configured horizons."""
    samples: list[PreparedSample] = []
    failures: list[dict[str, str]] = []

    for action in actions:
        if action.earliest_contact_time_ms() is None:
            reason = (
                "Excluded miss without reliable timing reference"
                if action.is_unreferenced_miss()
                else "Missing bat_ball_contact timestamp"
            )
            failures.append({"action_id": action.action_id, "error": reason})
            continue
        tech_t, attr_t, contact_t, shot_t, outcome_t = _encode_targets(action)
        for horizon in horizons_ms:
            if fps_options and not action.fps_eligible_for_horizon(horizon, **fps_options):
                failures.append({"action_id": action.action_id, "horizon_ms": str(horizon), "error": "Below protocol frame rate"})
                continue
            try:
                seq = (
                    feature_cache.get_or_extract(action, extractor, base_dir=base_dir, horizon_ms=int(horizon))
                    if feature_cache is not None
                    else extractor.extract(action, base_dir=base_dir, horizon_ms=int(horizon), include_post_contact=False)
                )
            except (ExtractionError, OSError, ValueError) as error:
                failures.append({"action_id": action.action_id, "horizon_ms": str(horizon), "error": str(error)})
                continue
            samples.append(
                PreparedSample(
                    action=action,
                    horizon_ms=int(horizon),
                    sequence=seq,
                    technique_target=tech_t,
                    attribute_targets=attr_t,
                    contact_target=contact_t,
                    shot_type_target=shot_t,
                    outcome_target=outcome_t,
                )
            )
    return samples, failures


def collate_sequences(
    samples: Sequence[PreparedSample],
    scaler: ModalityScalerState,
    device: str | torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    """Left-align variable-length causal sequences into padded tensors and return last-valid indices."""
    batch_size = len(samples)
    max_t = max(s.sequence.num_steps for s in samples)
    lengths = torch.tensor([s.sequence.num_steps for s in samples], dtype=torch.long, device=device)

    mod_tensors: dict[str, torch.Tensor] = {}
    mask_tensors: dict[str, torch.Tensor] = {}
    for name, dim in scaler.dims.items():
        mod_tensors[name] = torch.zeros((batch_size, max_t, dim), dtype=torch.float32, device=device)
        mask_tensors[name] = torch.zeros((batch_size, max_t), dtype=torch.float32, device=device)

    for b_idx, sample in enumerate(samples):
        scaled_mods, scaled_masks = scaler.transform(sample.sequence.modalities, sample.sequence.masks)
        t = sample.sequence.num_steps
        for name in scaler.dims:
            mod_tensors[name][b_idx, :t] = torch.from_numpy(scaled_mods[name])
            mask_tensors[name][b_idx, :t] = torch.from_numpy(scaled_masks[name])

    return mod_tensors, mask_tensors, lengths - 1


def _class_weights(targets: list[int], num_classes: int, device: str | torch.device) -> torch.Tensor:
    valid = [t for t in targets if 0 <= t < num_classes]
    counts = np.bincount(valid, minlength=num_classes).astype(np.float64)
    total = counts.sum()
    weights = np.ones(num_classes, dtype=np.float32)
    if total > 0:
        present = counts > 0
        weights[present] = (total / (present.sum() * counts[present])).astype(np.float32)
        weights = np.clip(weights, 0.35, 3.5)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def training_ood_threshold(
    embeddings: np.ndarray,
    k: int,
    percentile: float = 95.0,
    *,
    query_embeddings: np.ndarray | None = None,
) -> float:
    """Compute k-NN cosine distance OOD threshold using train LOO and held-out validation queries."""
    n = len(embeddings)
    if n < 2:
        return 1.0
    k_eff = min(max(1, k), n - 1)
    sims = embeddings @ embeddings.T
    np.fill_diagonal(sims, -np.inf)
    kth = np.partition(sims, -k_eff, axis=1)[:, -k_eff]
    distances = np.clip(1.0 - kth, 0.0, 2.0)
    thresh = float(np.percentile(distances, percentile))
    if query_embeddings is not None and len(query_embeddings) >= 4:
        k_val = min(max(1, k), n)
        val_sims = query_embeddings @ embeddings.T
        val_kth = np.partition(val_sims, -k_val, axis=1)[:, -k_val]
        val_dist = np.clip(1.0 - val_kth, 0.0, 2.0)
        thresh = max(thresh, float(np.percentile(val_dist, percentile)))
    return thresh


def fit_temperature(logits: np.ndarray, targets: np.ndarray, *, ordinal: bool = False) -> float:
    """Fit scalar temperature > 0 minimizing NLL on player-disjoint validation logits."""
    if len(logits) < 3:
        return 1.0
    t_logits = torch.tensor(logits, dtype=torch.float32)
    t_targets = torch.tensor(targets, dtype=torch.long)
    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=40)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.25, 5.0)
        scaled = t_logits / temp
        if ordinal:
            levels = torch.stack([(t_targets >= 1).float(), (t_targets >= 2).float()], dim=-1)
            loss = F.binary_cross_entropy_with_logits(scaled, levels)
        else:
            loss = F.cross_entropy(scaled, t_targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(0.25, 5.0).item())


def _fit_calibrators(
    net: CricketMultiTaskNet,
    scaler: ModalityScalerState,
    val_samples: Sequence[PreparedSample],
    device: str | torch.device,
    hierarchical: bool = False,
) -> dict[str, Any]:
    """Fit per-task (and per-horizon where enough samples exist) temperature calibrators."""
    if not val_samples:
        return {"global": {"technique": 1.0, "contact": 1.0, "shot_type": 1.0, "outcome": 1.0}, "by_horizon": {}}

    net.eval()
    with torch.inference_mode():
        mods, masks, last_idx = collate_sequences(val_samples, scaler, device)
        out = net(mods, masks)
        rows = torch.arange(len(val_samples), device=device)
        tech_logits = out["technique_logits"][rows, last_idx].cpu().numpy()
        contact_logits = out["contact_logits"][rows, last_idx].cpu().numpy()
        shot_logits = out["shot_type_logits"][rows, last_idx].cpu().numpy()
        outcome_logits = (
            out["outcome_logits"][rows, last_idx].cpu().numpy() if out["outcome_logits"] is not None else None
        )

    tech_y = np.array([s.technique_target for s in val_samples], dtype=np.int64)
    contact_y = np.array([s.contact_target for s in val_samples], dtype=np.int64)
    shot_y = np.array([s.shot_type_target for s in val_samples], dtype=np.int64)
    outcome_y = np.array([s.outcome_target for s in val_samples], dtype=np.int64)

    def _fit_subset(indices: np.ndarray) -> dict[str, float]:
        temps = {"technique": 1.0, "contact": 1.0, "shot_type": 1.0, "outcome": 1.0}
        t_mask = tech_y[indices] >= 0
        if hierarchical:
            y = tech_y[indices]
            for col, key, mask in ((0, "technique", t_mask), (1, "conditional", t_mask & (y < 2))):
                labels = (y[mask] == (2 if col == 0 else 1)).astype(np.int64)
                temps[key] = 1.0
                if len(labels) >= 4 and len(np.unique(labels)) == 2:
                    scores = tech_logits[indices[mask], col]
                    temps[key] = fit_temperature(np.column_stack((np.zeros_like(scores), scores)), labels)
        elif t_mask.sum() >= 4 and len(set(tech_y[indices][t_mask].tolist())) >= 2:
            temps["technique"] = fit_temperature(tech_logits[indices][t_mask], tech_y[indices][t_mask], ordinal=True)
        c_mask = contact_y[indices] >= 0
        if c_mask.sum() >= 4 and len(set(contact_y[indices][c_mask].tolist())) >= 2:
            temps["contact"] = fit_temperature(contact_logits[indices][c_mask], contact_y[indices][c_mask], ordinal=False)
        s_mask = shot_y[indices] >= 0
        if s_mask.sum() >= 4 and len(set(shot_y[indices][s_mask].tolist())) >= 2:
            temps["shot_type"] = fit_temperature(shot_logits[indices][s_mask], shot_y[indices][s_mask], ordinal=False)
        if outcome_logits is not None:
            o_mask = outcome_y[indices] >= 0
            if o_mask.sum() >= 4 and len(set(outcome_y[indices][o_mask].tolist())) >= 2:
                temps["outcome"] = fit_temperature(outcome_logits[indices][o_mask], outcome_y[indices][o_mask], ordinal=False)
        return {k: round(v, 4) for k, v in temps.items()}

    all_idx = np.arange(len(val_samples))
    global_temps = _fit_subset(all_idx)
    by_horizon: dict[str, dict[str, float]] = {}
    for horizon in sorted({s.horizon_ms for s in val_samples}):
        h_idx = np.array([i for i, s in enumerate(val_samples) if s.horizon_ms == horizon], dtype=np.int64)
        by_horizon[str(horizon)] = _fit_subset(h_idx) if len(h_idx) >= 6 else dict(global_temps)

    return {"global": global_temps, "by_horizon": by_horizon}


def fit_cricket_bundle(
    train_actions: Sequence[ActionRecord],
    val_actions: Sequence[ActionRecord] = (),
    test_actions: Sequence[ActionRecord] = (),
    *,
    base_dir: Path | None = None,
    backend: str = "mock",
    enable_dino: bool = False,
    active_modalities: tuple[str, ...] | None = None,
    temporal_encoder: str = "tcn",
    fusion_mode: str = "gated",
    enable_outcome_head: bool = False,
    enable_dynamics_aux_head: bool = False,
    hierarchical: bool = False,
    horizons_ms: Sequence[int] = HORIZONS_MS,
    sample_fps: float = 30.0,
    max_prefix_frames: int = 24,
    hidden_dim: int = 96,
    epochs: int = 28,
    batch_size: int = 32,
    learning_rate: float = 0.0025,
    weight_decay: float = 1e-4,
    dropout: float = 0.15,
    loss_weights: dict[str, float] | None = None,
    ood_k: int = 3,
    seed: int = 42,
    device: str = "cpu",
    feature_cache_dir: Path | None = None,
    yolo_weights: str | Path | None = None,
    dino_size: str = "vitb16",
    dino_device: str = "auto",
    fps_options: dict | None = None,
) -> dict[str, Any]:
    """Train a strictly causal multimodal PitchLab model bundle on player-disjoint splits."""
    readiness = check_dataset_readiness(train_actions, val_actions, test_actions, ood_k=ood_k, min_training_actions=4)
    if not readiness["training_ready"]:
        raise ValueError("; ".join(readiness["blockers"]))

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and len(train_actions) >= 64 else "cpu"

    extractor = CricketFeatureExtractor(
        backend=backend,
        enable_dino=enable_dino,
        sample_fps=sample_fps,
        max_prefix_frames=max_prefix_frames,
        dino_size=dino_size,
        dino_device=dino_device,
        yolo_weights=yolo_weights,
    )
    cache = FeatureCache(feature_cache_dir) if feature_cache_dir is not None else None

    train_samples, train_failures = prepare_multi_horizon_samples(
        train_actions, extractor, base_dir=base_dir, horizons_ms=horizons_ms, feature_cache=cache, fps_options=fps_options
    )
    val_samples, val_failures = prepare_multi_horizon_samples(
        val_actions, extractor, base_dir=base_dir, horizons_ms=horizons_ms, feature_cache=cache, fps_options=fps_options
    )
    if len(train_samples) < 4:
        raise ValueError(f"Insufficient valid pre-contact training samples ({len(train_samples)})")

    if enable_dynamics_aux_head:
        aux_targets = _extract_full_video_dynamics_targets(train_actions, extractor, base_dir=base_dir)
        for sample in train_samples:
            sample.dynamics_aux_target = aux_targets.get(sample.action.action_id)

    if active_modalities is None:
        selected_mods = tuple(BASE_MODALITIES) + (tuple(DINO_MODALITIES) if enable_dino else ())
    else:
        selected_mods = tuple(active_modalities)

    # Fit per-modality scalers strictly on training data only
    scaler = ModalityScalerState.fit(
        [(s.sequence.modalities, s.sequence.masks) for s in train_samples],
        selected_mods,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    net = CricketMultiTaskNet(
        scaler.dims,
        hidden_dim=hidden_dim,
        embedding_dim=EMBEDDING_DIM,
        temporal_encoder=temporal_encoder,
        fusion_mode=fusion_mode,
        dropout=dropout,
        enable_outcome_head=enable_outcome_head,
        enable_dynamics_aux_head=enable_dynamics_aux_head,
    ).to(device)

    lw = {**DEFAULT_LOSS_WEIGHTS, **(loss_weights or {})}
    if enable_outcome_head and lw.get("outcome", 0.0) <= 0.0:
        lw["outcome"] = 0.4

    contact_w = _class_weights([s.contact_target for s in train_samples], len(CONTACT_CLASSES), device)
    shot_w = _class_weights([s.shot_type_target for s in train_samples], len(SHOT_TYPES), device)
    outcome_w = _class_weights([s.outcome_target for s in train_samples], len(OUTCOME_CLASSES), device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(train_samples))
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch = [train_samples[int(i)] for i in batch_idx]
            mods, masks, last_idx = collate_sequences(batch, scaler, device)
            out = net(mods, masks)
            rows = torch.arange(len(batch), device=device)

            tech_logits = out["technique_logits"][rows, last_idx]
            contact_logits = out["contact_logits"][rows, last_idx]
            shot_logits = out["shot_type_logits"][rows, last_idx]
            embeddings = out["embedding"][rows, last_idx]

            tech_t = torch.tensor([s.technique_target for s in batch], dtype=torch.long, device=device)
            contact_t = torch.tensor([s.contact_target for s in batch], dtype=torch.long, device=device)
            shot_t = torch.tensor([s.shot_type_target for s in batch], dtype=torch.long, device=device)
            outcome_t = torch.tensor([s.outcome_target for s in batch], dtype=torch.long, device=device)

            loss = lw["technique"] * (hierarchical_loss(tech_logits, tech_t) if hierarchical
                                      else coral_ordinal_loss(tech_logits, tech_t, tech_t >= 0))
            if lw["expected_grade_mae"] > 0:
                loss = loss + lw["expected_grade_mae"] * expected_grade_loss(tech_logits, tech_t, hierarchical=hierarchical)

            attr_loss = tech_logits.sum() * 0.0
            for attr_name in TECHNIQUE_ATTRIBUTES:
                a_logits = out["attribute_logits"][attr_name][rows, last_idx]
                a_t = torch.tensor([s.attribute_targets[attr_name] for s in batch], dtype=torch.long, device=device)
                attr_loss = attr_loss + coral_ordinal_loss(a_logits, a_t, a_t >= 0)
            loss = loss + lw["attributes"] * (attr_loss / len(TECHNIQUE_ATTRIBUTES))

            c_mask = contact_t >= 0
            if c_mask.any():
                loss = loss + lw["contact"] * F.cross_entropy(contact_logits[c_mask], contact_t[c_mask], weight=contact_w)

            s_mask = shot_t >= 0
            if s_mask.any():
                loss = loss + lw["shot_type"] * F.cross_entropy(shot_logits[s_mask], shot_t[s_mask], weight=shot_w)

            if enable_outcome_head and out["outcome_logits"] is not None:
                o_mask = outcome_t >= 0
                if o_mask.any():
                    loss = loss + lw["outcome"] * F.cross_entropy(
                        out["outcome_logits"][rows, last_idx][o_mask], outcome_t[o_mask], weight=outcome_w
                    )

            t_valid = tech_t >= 0
            if lw["contrastive"] > 0 and t_valid.sum() >= 2:
                loss = loss + lw["contrastive"] * supervised_contrastive_loss(embeddings[t_valid], tech_t[t_valid])

            if enable_dynamics_aux_head and out["dynamics_aux_pred"] is not None and lw.get("dynamics_aux", 0.0) > 0:
                d_idxs = [idx_b for idx_b, s in enumerate(batch) if s.dynamics_aux_target is not None]
                if d_idxs:
                    d_rows = torch.tensor(d_idxs, dtype=torch.long, device=device)
                    d_pred = out["dynamics_aux_pred"][d_rows, last_idx[d_rows]]
                    d_true = torch.tensor(
                        np.stack([batch[i].dynamics_aux_target for i in d_idxs], axis=0),
                        dtype=torch.float32,
                        device=device,
                    )
                    loss = loss + lw["dynamics_aux"] * F.smooth_l1_loss(d_pred, d_true)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        history.append({"epoch": epoch, "train_loss": round(epoch_loss / max(n_batches, 1), 5)})

    net.eval()
    # Fit calibration strictly on player-disjoint validation samples (or fall back to neutral T=1.0)
    calibrators = _fit_calibrators(net, scaler, val_samples, device, hierarchical=hierarchical)

    # Build training-only 128D reference gallery for Deep k-NN OOD and comparable action retrieval
    # Use one canonical pre-contact reference per training action (nearest pre-contact horizon)
    # Different cameras can qualify at different horizons. Keep each action once.
    nearest = {}
    for sample in train_samples:
        aid = sample.action.action_id
        if aid not in nearest or sample.horizon_ms < nearest[aid].horizon_ms:
            nearest[aid] = sample
    canonical_train = list(nearest.values())
    with torch.inference_mode():
        mods, masks, last_idx = collate_sequences(canonical_train, scaler, device)
        out = net(mods, masks)
        rows = torch.arange(len(canonical_train), device=device)
        ref_embeddings = np.ascontiguousarray(out["embedding"][rows, last_idx].cpu().numpy(), dtype=np.float32)

    val_embeddings: np.ndarray | None = None
    if len(val_samples) >= 4:
        with torch.inference_mode():
            v_mods, v_masks, v_last_idx = collate_sequences(val_samples, scaler, device)
            v_out = net(v_mods, v_masks)
            v_rows = torch.arange(len(val_samples), device=device)
            val_embeddings = np.ascontiguousarray(v_out["embedding"][v_rows, v_last_idx].cpu().numpy(), dtype=np.float32)

    ood_thresh = training_ood_threshold(ref_embeddings, k=ood_k, percentile=95.0, query_embeddings=val_embeddings)

    # Fit training-only 2D UMAP for visualization (never used for scoring)
    umap_model = None
    if len(ref_embeddings) >= 4:
        try:
            from umap import UMAP

            umap_model = UMAP(
                n_components=2,
                n_neighbors=min(12, len(ref_embeddings) - 1),
                metric="cosine",
                random_state=seed,
                transform_seed=seed,
                init="random",
                n_jobs=1,
            ).fit(ref_embeddings)
        except Exception:
            umap_model = None

    references = [
        {
            "action_id": s.action.action_id,
            "reviewed": s.action.review_status.value in ("approved", "adjudicated")
            and not s.action.labels.technique.coach_id.startswith("auto_")
            and not s.action.labels.contact.evidence_source.startswith("auto_"),
            "player_id": s.action.player.player_id,
            "session_id": s.action.session_id,
            "shot_type": s.action.labels.shot_type,
            "technique_label": TECHNIQUE_LABELS[s.technique_target] if s.technique_target >= 0 else "unknown",
            "contact_label": CONTACT_CLASSES[s.contact_target] if s.contact_target >= 0 else "unknown",
            "horizon_ms": s.horizon_ms,
            "camera_sha256": {k: v.sha256 for k, v in s.action.cameras.items()},
        }
        for s in canonical_train
    ]

    net_cpu = net.cpu().eval()
    return {
        "format": "cricketlab_bundle_v1",
        "technique_mode": "hierarchical" if hierarchical else "ordinal",
        "technique_supervised": any(s.technique_target >= 0 for s in train_samples),
        "contact_supervised": any(s.contact_target >= 0 for s in train_samples),
        "model_version": f"pitchlab-{temporal_encoder}-1.0.0",
        "rubric_version": "1.0",
        "seed": seed,
        "extractor_settings": extractor.settings,
        "active_modalities": list(selected_mods),
        "horizons_ms": [int(h) for h in horizons_ms],
        "fps_options": fps_options,
        "architecture": {
            "modality_dims": dict(scaler.dims),
            "hidden_dim": hidden_dim,
            "embedding_dim": EMBEDDING_DIM,
            "temporal_encoder": temporal_encoder,
            "fusion_mode": fusion_mode,
            "dropout": dropout,
            "enable_outcome_head": enable_outcome_head,
            "enable_dynamics_aux_head": enable_dynamics_aux_head,
        },
        "scaler": {
            "means": {k: v.astype(np.float32) for k, v in scaler.means.items()},
            "stds": {k: v.astype(np.float32) for k, v in scaler.stds.items()},
            "dims": dict(scaler.dims),
        },
        "state_dict": {k: v.cpu() for k, v in net_cpu.state_dict().items()},
        "calibrators": calibrators,
        "ood_k": int(ood_k),
        "ood_threshold": float(ood_thresh),
        "reference_embeddings": ref_embeddings,
        "references": references,
        "reserved_identities": reserved_identities(train_actions, val_actions),
        "umap": umap_model,
        "training_history": history,
        "loss_weights": lw,
        "extraction_failures": {"train": train_failures, "validation": val_failures},
    }


def save_bundle(path: str | Path, bundle: dict[str, Any], *, overwrite: bool = False) -> Path:
    target = Path(path)
    if target.exists() and not overwrite:
        raise ValueError(f"Bundle {target} already exists. Pass --overwrite or pick a new filename.")
    return atomic_write(target, lambda temp: joblib.dump(bundle, temp, compress=3))


def load_bundle(path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, dict) or bundle.get("format") not in ("cricketlab_bundle_v1", "pitchlab_bundle_v1"):
        raise ValueError(f"Incompatible PitchLab bundle format at {path}")
    return bundle


def reconstruct_network(bundle: dict[str, Any]) -> tuple[CricketMultiTaskNet, ModalityScalerState]:
    arch = bundle["architecture"]
    net = CricketMultiTaskNet(
        arch["modality_dims"],
        hidden_dim=arch["hidden_dim"],
        embedding_dim=arch["embedding_dim"],
        temporal_encoder=arch["temporal_encoder"],
        fusion_mode=arch["fusion_mode"],
        dropout=arch["dropout"],
        enable_outcome_head=arch["enable_outcome_head"],
        enable_dynamics_aux_head=bool(arch.get("enable_dynamics_aux_head", False)),
    )
    net.load_state_dict(bundle["state_dict"])
    net.eval()
    scaler = ModalityScalerState(
        means=bundle["scaler"]["means"],
        stds=bundle["scaler"]["stds"],
        dims=bundle["scaler"]["dims"],
    )
    return net, scaler
