"""Single shared entry point for analysing one batting video (used by the API and batch test runner).

Given only a video, it locates the bat-ball impact automatically (unless a contact time is supplied),
then scores the batsman strictly on frames *before* that impact. No annotation is required.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .features import CricketFeatureExtractor, ExtractionError
from .ingest import ingest_action
from .schemas import ActionRecord


def estimate_contact_ms(predictor: Any, action: ActionRecord, *, observation=None) -> float | None:
    """Estimate impact time from wrist/bat motion energy over the clip (offline scouting pass)."""
    from .auto_annotate import _estimate_contact_step

    base = predictor.extractor
    scout = CricketFeatureExtractor(
        backend=base.backend,
        enable_dino=False,
        sample_fps=25.0,
        max_prefix_frames=64,
        yolo_weights=base.yolo_weights,
    )
    # Reuse the already-loaded GPU detector and pose estimator instead of reloading weights.
    scout._detector = base._get_detector()
    scout._pose = base._get_pose()
    seq = scout.extract(
        action,
        horizon_ms=None,
        include_post_contact=True,
        collect_telemetry=True,
        collect_silhouette=False,  # motion numbers only; skip costly 3D mesh silhouettes
    )
    frames = seq.telemetry.get("frames", [])
    if len(frames) < 5:
        return None
    idx, energy = _estimate_contact_step(frames)
    if idx < 3 or not math.isfinite(energy) or energy <= 0:
        return None
    impact = round(float(frames[idx]["timestamp_ms"]), 1)
    if observation is not None:
        from .batting import impact_evidence
        observation.update(impact_evidence(frames, impact))
    return impact


def analyze_video_clip(
    predictor: Any,
    *,
    action_id: str,
    front_video: str | Path | None = None,
    side_video: str | Path | None = None,
    player_id: str = "P_UPLOAD",
    session_id: str = "S_UPLOAD",
    handedness: str = "right",
    offset_ms: float = 0.0,
    uncertainty_ms: float = 4.0,
    shot_type: str = "other",
    contact_ms: float | None = None,
    collect_telemetry: bool = True,
    frames_output_dir: Path | None = None,
    frames_url_prefix: str = "",
    plot_path: Path | None = None,
) -> dict[str, Any]:
    """Analyse one clip. Returns the analysis dict plus `contact_ms` and `contact_source`."""

    def _ingest(contact: float | None) -> ActionRecord:
        return ingest_action(
            action_id=action_id,
            player_id=player_id,
            session_id=session_id,
            front_video=front_video,
            side_video=side_video,
            handedness=handedness,
            offset_ms=float(offset_ms),
            uncertainty_ms=float(uncertainty_ms),
            shot_type=shot_type,
            contact_ms=contact,
        )

    if contact_ms is not None and (not math.isfinite(float(contact_ms)) or float(contact_ms) <= 0):
        raise ExtractionError("contact_ms must be a positive finite number in milliseconds.")

    observation = {"status": "unresolved"}
    action = _ingest(contact_ms)
    contact_source = "user_supplied"
    if contact_ms is None:
        message = "Could not locate impact automatically. Try a clip showing the batter from setup through follow-through."
        try:
            auto_ms = estimate_contact_ms(predictor, action, observation=observation)
        except Exception as exc:
            raise ExtractionError(message) from exc
        if auto_ms is None or not math.isfinite(auto_ms) or auto_ms <= 0:
            raise ExtractionError(message)
        action = _ingest(auto_ms)
        contact_source = "auto_estimated"

    analysis = predictor.analyze_action(
        action,
        collect_telemetry=collect_telemetry,
        frames_output_dir=frames_output_dir,
        frames_url_prefix=frames_url_prefix,
        plot_path=plot_path,
    )
    analysis["contact_ms"] = action.contact_time_ms()
    analysis["contact_source"] = contact_source
    if analysis.get("telemetry"):
        analysis["telemetry"]["contact_source"] = contact_source
        analysis["telemetry"]["impact_observation"] = observation
        # This is deliberately a separate replay after all causal predictions are frozen.
        if (side_video and predictor.extractor.backend == "real" and predictor.extractor.enable_dino
                and predictor.extractor.dino_size == "vitb16"
                and analysis["prediction"]["status"] == "prediction_available"):
            from .followthrough import replay_candidates
            bank = predictor.bundle_path.with_suffix(".replay.npz")
            if bank.is_file():
                analysis["telemetry"]["replay_candidates"] = replay_candidates(
                    side_video, analysis["contact_ms"] - offset_ms, predictor.extractor, bank
                )
    return analysis
