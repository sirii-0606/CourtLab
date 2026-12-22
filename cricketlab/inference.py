"""Rolling causal streaming inference, pre-contact prediction timelines, and video telemetry."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .batting import shot_call, player_forecast
from .features import CricketFeatureExtractor, ExtractionError, MultimodalSequence
from .model import coral_logits_to_probs, hierarchical_probs
from .schemas import (
    ActionRecord,
    CONTACT_CLASSES,
    ComparableAction,
    InputQualityReport,
    OUTCOME_CLASSES,
    PredictionRecord,
    PredictionStatus,
    SHOT_TYPES,
    TECHNIQUE_ATTRIBUTES,
    TECHNIQUE_LABELS,
)
from .storage import atomic_write
from .training import load_bundle, reconstruct_network


def _soft_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(float(temperature), 1e-4)
    shifted = scaled - scaled.max()
    exps = np.exp(shifted)
    return exps / exps.sum()


def _ordinal_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t_logits = torch.tensor(logits / max(float(temperature), 1e-4), dtype=torch.float32)
    return coral_logits_to_probs(t_logits).numpy()


def _verdict_from_probs(tech_probs: dict[str, float]) -> tuple[str, float]:
    p_poor = tech_probs["poor"]
    p_acc = tech_probs["acceptable"]
    p_good = tech_probs["good"]
    good_vs_bad = float(np.clip(p_good + 0.5 * p_acc, 0.0, 1.0))
    best = max(tech_probs.items(), key=lambda kv: kv[1])[0]
    verdict = {
        "good": "GOOD_TECHNIQUE",
        "acceptable": "ACCEPTABLE_TECHNIQUE",
        "poor": "POOR_TECHNIQUE",
    }[best]
    return verdict, round(good_vs_bad, 4)


def _derive_cues(
    tech_probs: dict[str, float],
    attr_probs: dict[str, dict[str, float]],
    input_quality: InputQualityReport,
    ood_distance: float,
    ood_threshold: float,
) -> tuple[list[str], list[str]]:
    """Build transparent model-evidence cues and counter-evidence (Spec §12.4)."""
    cues: list[str] = []
    counter: list[str] = []
    for attr_name, dist in attr_probs.items():
        label = attr_name.replace("_", " ")
        if dist["good"] >= 0.50:
            cues.append(f"Pre-contact {label} scored strong (P(good)={dist['good']:.0%}).")
        elif dist["poor"] >= 0.45:
            counter.append(f"Model flagged possible {label} issue (P(poor)={dist['poor']:.0%}).")
    if input_quality.missing_modalities:
        counter.append(f"Missing/unavailable streams: {', '.join(input_quality.missing_modalities)}.")
    if input_quality.sync_warning:
        counter.append(input_quality.sync_warning)
    if ood_distance > 0.85 * ood_threshold:
        counter.append(
            f"Feature embedding approaches training support boundary (OOD {ood_distance:.3f} vs cutoff {ood_threshold:.3f})."
        )
    if not cues:
        cues.append(
            f"Overall pre-contact technique leans {max(tech_probs, key=tech_probs.get)} based on fused pose and bat/ball prefix."
        )
    return cues, counter


def _summarize_dino_prefix(vecs: np.ndarray, masks: np.ndarray) -> np.ndarray | None:
    """Strictly causal L2-block-normalized DINOv3 prefix summary matching `shot_specialist` v1."""
    arr = np.asarray(vecs, dtype=np.float32)
    valid = np.asarray(masks, dtype=np.float32) > 0.05
    if arr.ndim != 2 or arr.shape[1] != 3840 or not valid.any():
        return None
    sub = arr[valid]

    def _l2(x: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(x))
        return (x / n).astype(np.float32) if n > 1e-8 else np.zeros_like(x, dtype=np.float32)

    mean_v = _l2(sub.mean(axis=0))
    last_v = _l2(sub[-1])
    delta_cls = _l2(sub[-1, -768:] - sub[0, -768:])
    return np.concatenate([mean_v, last_v, delta_cls], axis=0)


class CricketPredictor:
    """Loads a frozen PitchLab bundle and runs strictly causal pre-contact video analysis."""

    def __init__(self, bundle_path: str | Path) -> None:
        self.bundle_path = Path(bundle_path)
        self.bundle = load_bundle(self.bundle_path)
        self.net, self.scaler = reconstruct_network(self.bundle)
        self.shot_specialist: dict[str, Any] | None = self.bundle.get("shot_specialist")
        ext_cfg = self.bundle["extractor_settings"]
        self.extractor = CricketFeatureExtractor(
            backend=ext_cfg["backend"],
            enable_dino=bool(ext_cfg.get("enable_dino", False)) or (self.shot_specialist is not None),
            sample_fps=float(ext_cfg.get("sample_fps", 30.0)),
            max_prefix_frames=int(ext_cfg.get("max_prefix_frames", 24)),
            dino_size=ext_cfg.get("dino_size") or "vitb16",
            yolo_weights=ext_cfg.get("yolo_weights"),
        )
        self.reference_embeddings = np.asarray(self.bundle["reference_embeddings"], dtype=np.float32)
        self.references: list[dict[str, Any]] = self.bundle["references"]
        self.ood_k: int = int(self.bundle["ood_k"])
        self.ood_threshold: float = float(self.bundle["ood_threshold"])
        self.calibrators: dict[str, Any] = self.bundle["calibrators"]
        self.umap_model = self.bundle.get("umap")

    def _temperatures(self, horizon_ms: int | None) -> dict[str, float]:
        if horizon_ms is not None and str(horizon_ms) in self.calibrators.get("by_horizon", {}):
            return self.calibrators["by_horizon"][str(horizon_ms)]
        return self.calibrators.get("global", {"technique": 1.0, "contact": 1.0, "shot_type": 1.0, "outcome": 1.0})

    def _run_sequence_tensors(self, sequence: MultimodalSequence) -> dict[str, Any]:
        scaled_mods, scaled_masks = self.scaler.transform(sequence.modalities, sequence.masks)
        mods = {name: torch.from_numpy(arr).unsqueeze(0) for name, arr in scaled_mods.items()}
        masks = {name: torch.from_numpy(arr).unsqueeze(0) for name, arr in scaled_masks.items()}
        with torch.inference_mode():
            out = self.net(mods, masks)
        return {
            "technique_logits": out["technique_logits"][0].numpy(),
            "attribute_logits": {k: v[0].numpy() for k, v in out["attribute_logits"].items()},
            "contact_logits": out["contact_logits"][0].numpy(),
            "shot_type_logits": out["shot_type_logits"][0].numpy(),
            "outcome_logits": out["outcome_logits"][0].numpy() if out["outcome_logits"] is not None else None,
            "embedding": out["embedding"][0].numpy(),
            "modality_weights": {k: v[0].numpy() for k, v in out["modality_weights"].items()},
        }

    def _predict_shot_specialist(
        self,
        sequence: MultimodalSequence,
        step_index: int,
    ) -> tuple[dict[str, float], np.ndarray] | None:
        spec = self.shot_specialist
        if not isinstance(spec, dict) or spec.get("model") is None:
            return None
        feat = None
        for mod_key in ("side_dino", "front_dino"):
            if mod_key in sequence.modalities and mod_key in sequence.masks:
                feat = _summarize_dino_prefix(
                    sequence.modalities[mod_key][: step_index + 1],
                    sequence.masks[mod_key][: step_index + 1],
                )
                if feat is not None:
                    break
        if feat is None:
            return None
        X = feat[None, :]
        if spec.get("uses_pca"):
            if spec.get("scaler") is not None:
                X = spec["scaler"].transform(X)
            if spec.get("pca") is not None:
                X = spec["pca"].transform(X)
        model = spec["model"]
        if hasattr(model, "decision_function"):
            logits = np.asarray(model.decision_function(X)[0], dtype=np.float32)
        else:
            probs_raw = np.clip(np.asarray(model.predict_proba(X)[0], dtype=np.float32), 1e-6, 1.0)
            logits = np.log(probs_raw).astype(np.float32)
        temp = float(spec.get("temperature", 1.0))
        probs = _soft_probs(logits, temp)
        labels = tuple(spec.get("shot_types") or SHOT_TYPES)
        return dict(zip(labels, [round(float(v), 4) for v in probs], strict=True)), logits

    def _build_record_at_step(
        self,
        *,
        sequence: MultimodalSequence,
        outputs: dict[str, Any],
        step_index: int,
        horizon_ms: int | None = None,
        estimated_ttc_ms: float | None = None,
    ) -> PredictionRecord:
        temps = self._temperatures(horizon_ms)
        tech_raw = outputs["technique_logits"][step_index]
        contact_raw = outputs["contact_logits"][step_index]
        shot_raw = outputs["shot_type_logits"][step_index]
        outcome_raw = outputs["outcome_logits"][step_index] if outputs["outcome_logits"] is not None else None
        emb = outputs["embedding"][step_index]

        if self.bundle.get("technique_mode", "ordinal") == "hierarchical":
            scale = torch.tensor([temps["technique"], temps.get("conditional", 1.0)])
            distribution = hierarchical_probs(torch.as_tensor(tech_raw) / scale).numpy()
        else:
            distribution = _ordinal_probs(tech_raw, temps["technique"])
        tech_probs = dict(zip(TECHNIQUE_LABELS, [round(float(v), 4) for v in distribution], strict=True))
        attr_probs = {
            name: dict(
                zip(
                    TECHNIQUE_LABELS,
                    [round(float(v), 4) for v in _ordinal_probs(outputs["attribute_logits"][name][step_index], temps["technique"])],
                    strict=True,
                )
            )
            for name in TECHNIQUE_ATTRIBUTES
        }
        contact_probs = dict(zip(CONTACT_CLASSES, [round(float(v), 4) for v in _soft_probs(contact_raw, temps["contact"])], strict=True))
        sp_result = self._predict_shot_specialist(sequence, step_index)
        if sp_result is not None:
            shot_probs, shot_raw = sp_result
        else:
            shot_probs = dict(zip(SHOT_TYPES, [round(float(v), 4) for v in _soft_probs(shot_raw, temps["shot_type"])], strict=True))
        outcome_probs = (
            dict(zip(OUTCOME_CLASSES, [round(float(v), 4) for v in _soft_probs(outcome_raw, temps["outcome"])], strict=True))
            if outcome_raw is not None
            else None
        )

        # Exact NumPy cosine search for Deep k-NN OOD & top-5 comparable training actions
        if len(self.reference_embeddings) == 0:
            ood_dist = 1.0
            neighbors: list[ComparableAction] = []
        else:
            sims = self.reference_embeddings @ emb
            k_eff = min(self.ood_k, len(sims))
            kth_sim = float(np.partition(sims, -k_eff)[-k_eff])
            ood_dist = float(np.clip(1.0 - kth_sim, 0.0, 2.0))
            top_idx = np.argsort(-sims, kind="stable")[:5]
            neighbors = [
                ComparableAction(
                    action_id=self.references[int(i)]["action_id"],
                    player_id=self.references[int(i)]["player_id"],
                    shot_type=self.references[int(i)]["shot_type"],
                    technique_label=self.references[int(i)]["technique_label"],
                    contact_label=self.references[int(i)]["contact_label"],
                    cosine=round(float(np.clip(sims[int(i)], -1.0, 1.0)), 4),
                )
                for i in top_idx
            ]

        umap_xy: list[float] | None = None
        if self.umap_model is not None:
            try:
                coords = self.umap_model.transform(emb[None, :])[0]
                if np.isfinite(coords).all():
                    umap_xy = [round(float(coords[0]), 4), round(float(coords[1]), 4)]
            except Exception:
                umap_xy = None

        # Input-quality & OOD abstention gate
        prefix = sequence if step_index == sequence.num_steps - 1 else sequence.prefix(step_index + 1)
        iq = prefix.input_quality
        verdict, good_vs_bad = _verdict_from_probs(tech_probs)
        status = PredictionStatus.AVAILABLE
        status_reason: str | None = None

        if not self.bundle.get("technique_supervised", True):
            status = PredictionStatus.INSUFFICIENT_EVIDENCE
            verdict = "INSUFFICIENT_EVIDENCE"
            status_reason = "This bundle has no supervised technique examples."
        elif iq.pose_coverage < 0.35:
            status = PredictionStatus.INSUFFICIENT_EVIDENCE
            verdict = "INSUFFICIENT_EVIDENCE"
            status_reason = f"Pose coverage ({iq.pose_coverage:.0%}) is below the minimum reliability floor."
        elif ood_dist > self.ood_threshold:
            status = PredictionStatus.OUT_OF_DISTRIBUTION
            verdict = "OUT_OF_DISTRIBUTION"
            status_reason = f"Embedding OOD distance ({ood_dist:.3f}) exceeds training 95th-percentile cutoff ({self.ood_threshold:.3f})."

        cues, counter = _derive_cues(tech_probs, attr_probs, iq, ood_dist, self.ood_threshold)

        raw_logits = {
            "technique": [round(float(v), 5) for v in tech_raw],
            "contact": [round(float(v), 5) for v in contact_raw],
            "shot_type": [round(float(v), 5) for v in shot_raw],
        }
        if outcome_raw is not None:
            raw_logits["outcome"] = [round(float(v), 5) for v in outcome_raw]

        expected_grade = round(float(np.clip(tech_probs["acceptable"] + 2.0 * tech_probs["good"], 0.0, 2.0)), 4)

        return PredictionRecord(
            prediction_id=f"PR_{uuid4().hex[:10].upper()}",
            action_id=sequence.action_id,
            prediction_time_ms=float(sequence.timestamps_ms[step_index]),
            estimated_time_to_contact_ms=round(float(estimated_ttc_ms), 1) if estimated_ttc_ms is not None else None,
            nominal_horizon_ms=horizon_ms,
            effective_lead_time_ms=prefix.effective_lead_time_ms,
            model_version=self.bundle["model_version"],
            rubric_version=self.bundle["rubric_version"],
            status=status,
            status_reason=status_reason,
            shot_verdict=verdict,
            good_vs_bad_score=good_vs_bad,
            expected_grade=expected_grade,
            shot_result=("good" if good_vs_bad >= 0.5 else "bad")
            if status == PredictionStatus.AVAILABLE else None,
            technique=tech_probs,
            technique_attributes=attr_probs,
            contact=contact_probs if self.bundle.get("contact_supervised", True) else None,
            shot_type=shot_probs,
            shot_call=shot_call(shot_probs) if status == PredictionStatus.AVAILABLE else None,
            outcome=outcome_probs,
            raw_logits=raw_logits,
            ood_distance=round(ood_dist, 4),
            ood_threshold=round(self.ood_threshold, 4),
            ood_k=self.ood_k,
            umap_coordinates=umap_xy,
            neighbors=neighbors,
            input_quality=iq,
            cues=cues,
            counter_evidence=counter,
        )

    def predict_sequence(
        self,
        sequence: MultimodalSequence,
        *,
        horizon_ms: int | None = None,
    ) -> PredictionRecord:
        """Predict at the final causal step of a strictly pre-contact MultimodalSequence."""
        horizon = horizon_ms if horizon_ms is not None else sequence.nominal_horizon_ms
        if sequence.contact_ms is None or not np.isfinite(sequence.contact_ms):
            raise ExtractionError("A contact time is required for pre-contact prediction.")
        if horizon is not None and horizon <= 0:
            raise ExtractionError("Prediction horizons must be positive.")
        if not sequence.num_steps or not np.all(sequence.timestamps_ms < sequence.contact_ms - (horizon or 0)):
            raise ExtractionError("Sequence is empty or reaches the prediction cutoff.")
        if sequence.frame_ends_ms is not None and not np.all(sequence.frame_ends_ms < sequence.contact_ms - (horizon or 0)):
            raise ExtractionError("Camera exposure reaches the prediction cutoff.")
        outputs = self._run_sequence_tensors(sequence)
        return self._build_record_at_step(
            sequence=sequence,
            outputs=outputs,
            step_index=sequence.num_steps - 1,
            horizon_ms=horizon,
            estimated_ttc_ms=sequence.effective_lead_time_ms,
        )

    def analyze_action(
        self,
        action: ActionRecord,
        *,
        base_dir: Path | None = None,
        collect_telemetry: bool = True,
        frames_output_dir: Path | None = None,
        frames_url_prefix: str = "",
        plot_path: Path | None = None,
    ) -> dict[str, Any]:
        """Run rolling inference with the contact boundary applied before tracking."""
        contact_ms = action.earliest_contact_time_ms()
        if contact_ms is None or not np.isfinite(contact_ms) or contact_ms <= 0:
            raise ExtractionError("A valid contact time is required for pre-contact prediction.")
        pre_seq = self.extractor.extract(
            action,
            base_dir=base_dir,
            horizon_ms=None,
            include_post_contact=False,
            collect_telemetry=collect_telemetry,
            frames_output_dir=frames_output_dir,
            frames_url_prefix=frames_url_prefix,
        )
        outputs = self._run_sequence_tensors(pre_seq)

        # Rolling timeline of causal predictions at every pre-contact step
        timeline: list[dict[str, Any]] = []
        frames_tel = pre_seq.telemetry.get("frames", [])
        for step_idx in range(pre_seq.num_steps):
            # Pull causal TTC proxy from side or front ball tracker if detected
            ttc_proxy = None
            if step_idx < len(frames_tel):
                ft = frames_tel[step_idx]
                for view in ("side", "front"):
                    v_ttc = ft.get(view, {}).get("ball", {}).get("ttc_proxy_ms")
                    if v_ttc is not None:
                        ttc_proxy = float(v_ttc)
                        break
            rec = self._build_record_at_step(
                sequence=pre_seq,
                outputs=outputs,
                step_index=step_idx,
                estimated_ttc_ms=ttc_proxy,
            )
            mod_weights = {
                name: round(float(arr[step_idx]), 4)
                for name, arr in outputs["modality_weights"].items()
            }
            timeline.append(
                {
                    "step_index": step_idx,
                    "timestamp_ms": rec.prediction_time_ms,
                    "estimated_time_to_contact_ms": rec.estimated_time_to_contact_ms,
                    "shot_verdict": rec.shot_verdict,
                    "good_vs_bad_score": rec.good_vs_bad_score,
                    "expected_grade": rec.expected_grade,
                    "technique": rec.technique,
                    "contact": rec.contact,
                    "shot_type": rec.shot_type,
                    "ood_distance": rec.ood_distance,
                    "status": rec.status.value,
                    "modality_weights": mod_weights,
                }
            )

        # Final pre-contact headline prediction (strictly before contact)
        headline = self._build_record_at_step(
            sequence=pre_seq,
            outputs=outputs,
            step_index=pre_seq.num_steps - 1,
            estimated_ttc_ms=pre_seq.effective_lead_time_ms,
        )

        if headline.status == PredictionStatus.AVAILABLE:
            headline.player_forecast = player_forecast(
                action, self.references, self.reference_embeddings @ outputs["embedding"][-1], self.ood_threshold
            )
        horizon_predictions: dict[str, dict[str, Any]] = {}
        for h_ms in self.bundle["horizons_ms"]:
            cutoff = float(contact_ms) - float(h_ms)
            if pre_seq.frame_ends_ms is None:
                raise ExtractionError("Rolling forecasts require camera exposure times")
            floor = self.bundle.get("fps_options")
            if floor and not action.fps_eligible_for_horizon(h_ms, **floor):
                continue
            end = int(np.searchsorted(pre_seq.frame_ends_ms, cutoff, side="left"))
            if end:
                prefix = pre_seq.prefix(end)
                h_rec = self.predict_sequence(prefix, horizon_ms=int(h_ms))
                horizon_predictions[str(h_ms)] = h_rec.model_dump(mode="json")

        if plot_path is not None and headline.umap_coordinates is not None and self.umap_model is not None:
            self._plot_umap(plot_path, headline.umap_coordinates, headline.shot_verdict)

        telemetry = dict(pre_seq.telemetry)
        if telemetry:
            telemetry["bundle_name"] = self.bundle_path.name
            telemetry["contact_supervised"] = self.bundle.get("contact_supervised")
            telemetry["training_extractor_version"] = self.bundle["extractor_settings"].get("version")
            telemetry["fusion_mode"] = self.bundle["architecture"]["fusion_mode"]
            telemetry["prediction_timeline"] = timeline
            telemetry["headline_prediction"] = headline.model_dump(mode="json")
            telemetry["horizon_predictions"] = horizon_predictions
            telemetry["pre_contact_last_step"] = pre_seq.num_steps - 1
            telemetry["total_steps"] = pre_seq.num_steps

        return {
            "action_id": action.action_id,
            "prediction": headline.model_dump(mode="json"),
            "horizon_predictions": horizon_predictions,
            "timeline": timeline,
            "ground_truth": action.labels.model_dump(mode="json"),
            "telemetry": telemetry,
        }

    def _plot_umap(self, path: Path, query_xy: list[float], verdict: str) -> None:
        figure, axes = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
        try:
            points = self.umap_model.embedding_
            labels = np.array([row["technique_label"] for row in self.references])
            palette = {"poor": "#C2410C", "acceptable": "#B45309", "good": "#006633"}
            for label, color in palette.items():
                mask = labels == label
                if mask.any():
                    axes.scatter(*points[mask].T, s=28, alpha=0.7, color=color, label=f"Train: {label}")
            axes.scatter(*query_xy, marker="*", s=220, color="#111827", label="Pre-contact query", zorder=5)
            axes.set(xlabel="UMAP 1", ylabel="UMAP 2", title=f"PitchLab Pre-Contact Space · {verdict}")
            axes.legend(frameon=False, fontsize=8)
            atomic_write(path, lambda temp: figure.savefig(temp, dpi=130))
        finally:
            plt.close(figure)
