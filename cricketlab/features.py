"""Strictly causal pre-contact multimodal feature sequence builder and content-addressed cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2b, sha256
import json
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import cv2
import numpy as np

from .detection import MockCricketDetector, RealCricketDetector
from .pose import BIOMECH_FEATURE_DIM, CausalBiomechanicsTracker, MockPoseEstimator, Sam3DBodyAdapter
from .schemas import ActionRecord, InputQualityReport, QualityGrade
from .storage import atomic_write
from .sync import AlignedStep, align_action_timeline, check_sync_quality, frame_end_timestamps_ms
from .tracking import BALL_FEATURE_DIM, BAT_FEATURE_DIM, CausalCricketTracker
from .visual import DinoV3Adapter, MOCK_DINO_DIM, MockVisualEncoder


CONTEXT_FEATURE_DIM = 8

BASE_MODALITIES = (
    "front_pose",
    "side_pose",
    "front_bat",
    "side_bat",
    "front_ball",
    "side_ball",
    "context",
)

DINO_MODALITIES = ("front_dino", "side_dino")


class ExtractionError(ValueError):
    """Raised when an input action cannot yield any usable frames."""


class InsufficientFPSError(ExtractionError):
    """Raised when a clip's frame rate is below the minimum FPS required for a target horizon."""


@dataclass
class MultimodalSequence:
    """Strictly causal sequence of per-modality feature matrices and explicit quality masks."""

    action_id: str
    timestamps_ms: np.ndarray                 # shape (T,)
    modalities: dict[str, np.ndarray]         # each shape (T, D_m), float32
    masks: dict[str, np.ndarray]              # each shape (T,), float32 in [0, 1]
    input_quality: InputQualityReport
    nominal_horizon_ms: int | None = None
    effective_lead_time_ms: float | None = None
    contact_ms: float | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)
    frame_ends_ms: np.ndarray | None = None

    @property
    def num_steps(self) -> int:
        return int(len(self.timestamps_ms))

    def prefix(self, end_step_exclusive: int) -> "MultimodalSequence":
        """Slice strictly causal prefix [0 : end_step_exclusive]."""
        n = max(1, min(end_step_exclusive, self.num_steps))
        masks = {k: v[:n].copy() for k, v in self.masks.items()}
        return MultimodalSequence(
            action_id=self.action_id,
            timestamps_ms=self.timestamps_ms[:n].copy(),
            frame_ends_ms=self.frame_ends_ms[:n].copy() if self.frame_ends_ms is not None else None,
            modalities={k: v[:n].copy() for k, v in self.modalities.items()},
            masks=masks,
            input_quality=_input_quality(masks, self.input_quality.sync_warning),
            nominal_horizon_ms=self.nominal_horizon_ms,
            effective_lead_time_ms=round(float(self.contact_ms - self.timestamps_ms[n - 1]), 2) if self.contact_ms is not None else None,
            contact_ms=self.contact_ms,
        )


def _input_quality(masks: dict[str, np.ndarray], sync_warning: str | None) -> InputQualityReport:
    """Compute coverage only over the frames available at the prediction step."""
    pose_cov = float(np.maximum(masks["front_pose"] > 0, masks["side_pose"] > 0).mean())
    bat_cov = float(np.maximum(masks["front_bat"] > 0, masks["side_bat"] > 0).mean())
    ball_cov = float(np.maximum(masks["front_ball"] > 0, masks["side_ball"] > 0).mean())

    missing_mods = [
        name for name, m in masks.items() if name != "context" and float((m > 0).mean()) == 0.0
    ]
    return InputQualityReport(
        front_view=_grade_coverage(float((masks["front_pose"] > 0).mean())),
        side_view=_grade_coverage(float((masks["side_pose"] > 0).mean())),
        pose=_grade_coverage(pose_cov, True),
        bat_track=_grade_coverage(bat_cov, True),
        ball_track=_grade_coverage(ball_cov, True),
        sync_warning=sync_warning,
        missing_modalities=missing_mods,
        pose_coverage=round(pose_cov, 3),
        bat_coverage=round(bat_cov, 3),
        ball_coverage=round(ball_cov, 3),
    )


def _exposure_ends(action, steps):
    """Latest camera exposure consumed at or before each step, including past tracker state."""
    sync = action.synchronization
    ends = np.array([s.timestamp_ms for s in steps], dtype=np.float64)
    for view, asset in action.cameras.items():
        times = frame_end_timestamps_ms(asset, sync.offset_ms if view == "side" else 0.,
                                       sync.drift_ms_per_sec if view == "side" else 0.)
        for i, step in enumerate(steps):
            idx = getattr(step, view + "_frame_idx")
            if idx is not None:
                ends[i] = max(ends[i], times[idx])
    return np.maximum.accumulate(ends)


def slice_precontact_steps(
    action: ActionRecord,
    *,
    horizon_ms: int | None = None,
    sample_fps: float = 30.0,
    max_prefix_frames: int = 24,
    include_post_contact: bool = False,
    enforce_fps_floor: bool = False,
    min_fps_100ms: float = 50.0,
    min_fps_default: float = 25.0,
) -> tuple[list[AlignedStep], float | None]:
    """Compute aligned timeline steps, enforcing strict pre-contact frame-end causality by default.

    When include_post_contact=False and bat_ball_contact exists:
      - If horizon_ms is provided: frame_end_ms < t_earliest_contact - horizon_ms.
      - If horizon_ms is None: frame_end_ms < t_earliest_contact (all pre-contact frames).
    Returns (steps, effective_lead_time_ms).
    """
    contact_ms = action.earliest_contact_time_ms()
    if horizon_ms is not None and (contact_ms is None or include_post_contact):
        raise ExtractionError("Horizon extraction requires a known contact and pre-contact frames only.")
    if enforce_fps_floor and not action.fps_eligible_for_horizon(
        horizon_ms, min_fps_100ms=min_fps_100ms, min_fps_default=min_fps_default
    ):
        req = min_fps_100ms if (horizon_ms is not None and int(horizon_ms) <= 100) else min_fps_default
        raise InsufficientFPSError(
            f"Action {action.action_id!r} FPS ({action.max_camera_fps():.1f}) is below minimum {req:.0f} fps "
            f"required for horizon={horizon_ms}ms."
        )
    strict_before_ms: float | None = None

    if not include_post_contact and contact_ms is not None:
        # A timestamp beyond the recording would silently admit the entire clip.
        sync = action.synchronization
        ends = []
        for view, asset in action.cameras.items():
            end = 1000.0 * asset.frame_count / asset.fps
            if view == "side":
                end += sync.offset_ms + end * sync.drift_ms_per_sec / 1000.0
            ends.append(end)
        if not 0 < contact_ms < max(ends):
            raise ExtractionError("Contact time must be inside the recorded clip.")
        strict_before_ms = float(contact_ms)
        if horizon_ms is not None:
            if horizon_ms <= 0:
                raise ValueError("Pre-contact horizon_ms must be strictly positive")
            strict_before_ms = float(contact_ms) - float(horizon_ms)
            if strict_before_ms <= 0:
                return [], None

    steps = align_action_timeline(
        action,
        sample_fps=sample_fps,
        strict_before_ms=strict_before_ms,
        use_frame_end_cutoff=True,
    )
    if not steps:
        return [], None

    # Use original frame indices. Rounded display times can differ by a fraction of a millisecond.
    if strict_before_ms is not None:
        steps = [step for step in steps if step.timestamp_ms < strict_before_ms]
        if not steps:
            return [], None
        if np.any(_exposure_ends(action, steps) >= strict_before_ms):
            raise ExtractionError("Camera exposure reaches the forecast boundary")

    if len(steps) > max_prefix_frames:
        if include_post_contact and contact_ms is not None:
            pre_all = [s for s in steps if float(s.timestamp_ms) < float(contact_ms)]
            post_all = [s for s in steps if float(s.timestamp_ms) >= float(contact_ms)]
            post_keep = min(len(post_all), max(4, max_prefix_frames // 4))
            pre_keep = min(len(pre_all), max_prefix_frames - post_keep)
            post_keep = min(len(post_all), max_prefix_frames - pre_keep)
            steps = (pre_all[-pre_keep:] if pre_keep > 0 else []) + post_all[:post_keep]
        else:
            steps = steps[-max_prefix_frames:]
        steps = [
            AlignedStep(
                step_index=i,
                timestamp_ms=s.timestamp_ms,
                front_frame_idx=s.front_frame_idx,
                side_frame_idx=s.side_frame_idx,
                front_time_ms=s.front_time_ms,
                side_time_ms=s.side_time_ms,
                sync_delta_ms=s.sync_delta_ms,
            )
            for i, s in enumerate(steps)
        ]

    effective_lead = (
        round(float(contact_ms - steps[-1].timestamp_ms), 2)
        if (contact_ms is not None and not include_post_contact)
        else None
    )
    return steps, effective_lead


def _decode_needed_frames(video_path: Path, frame_indices: set[int]) -> dict[int, np.ndarray]:
    """Sequentially decode ONLY the requested frame indices (never touching later frames)."""
    if not frame_indices:
        return {}
    max_needed = max(frame_indices)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ExtractionError(f"Could not open video {video_path}")
    decoded: dict[int, np.ndarray] = {}
    try:
        for idx in range(max_needed + 1):
            if not capture.grab():
                break
            if idx in frame_indices:
                ok, frame = capture.retrieve()
                if ok and frame is not None:
                    decoded[idx] = frame
    finally:
        capture.release()
    return decoded


def _grade_coverage(coverage: float, present: bool = True) -> QualityGrade:
    if not present or coverage <= 0.0:
        return QualityGrade.MISSING
    if coverage >= 0.75:
        return QualityGrade.GOOD
    if coverage >= 0.40:
        return QualityGrade.MEDIUM
    return QualityGrade.POOR


class CricketFeatureExtractor:
    """Extracts strictly causal multimodal sequences from paired front + side cricket videos."""

    version = 4

    def __init__(
        self,
        *,
        backend: str = "mock",
        enable_dino: bool = False,
        sample_fps: float = 30.0,
        max_prefix_frames: int = 24,
        dino_size: str = "vitb16",
        dino_device: str = "auto",
        yolo_weights: str | Path | None = None,
    ) -> None:
        if backend not in ("mock", "real"):
            raise ValueError(f"Unsupported backend {backend!r}; choose 'mock' or 'real'")
        self.backend = backend
        self.enable_dino = bool(enable_dino)
        self.sample_fps = float(sample_fps)
        self.max_prefix_frames = int(max_prefix_frames)
        self.dino_size = dino_size
        self.dino_device = dino_device
        self.yolo_weights = str(yolo_weights) if yolo_weights else None

        self._detector = None
        self._pose = None
        self._visual = None
        self._frame_memo: OrderedDict[tuple[bytes, bytes, bool], tuple[Any, Any, Any]] = OrderedDict()
        self._frame_memo_limit = 64

    @property
    def settings(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "version": self.version,
            "enable_dino": self.enable_dino,
            "sample_fps": self.sample_fps,
            "max_prefix_frames": self.max_prefix_frames,
            "dino_size": self.dino_size if self.enable_dino else None,
            "yolo_weights": self.yolo_weights,
        }

    def _get_detector(self):
        if self._detector is None:
            self._detector = (
                MockCricketDetector()
                if self.backend == "mock"
                else RealCricketDetector(yolo_weights=self.yolo_weights)
            )
        return self._detector

    def _get_pose(self):
        if self._pose is None:
            self._pose = MockPoseEstimator() if self.backend == "mock" else Sam3DBodyAdapter()
        return self._pose

    def _get_visual(self):
        if not self.enable_dino:
            return None
        if self._visual is None:
            self._visual = (
                MockVisualEncoder()
                if self.backend == "mock"
                else DinoV3Adapter(dino_size=self.dino_size, dino_device=self.dino_device)
            )
        return self._visual

    def extract(
        self,
        action: ActionRecord,
        *,
        base_dir: Path | None = None,
        horizon_ms: int | None = None,
        include_post_contact: bool = False,
        collect_telemetry: bool = False,
        collect_silhouette: bool | None = None,
        frames_output_dir: Path | None = None,
        frames_url_prefix: str = "",
    ) -> MultimodalSequence:
        """Run strictly causal multimodal extraction on one action.

        Full-clip extraction is reserved for offline annotation and review.
        """
        steps, effective_lead = slice_precontact_steps(
            action,
            horizon_ms=horizon_ms,
            sample_fps=self.sample_fps,
            max_prefix_frames=self.max_prefix_frames,
            include_post_contact=include_post_contact,
        )
        if not steps:
            raise ExtractionError(
                f"No valid frames available for action {action.action_id!r} at horizon={horizon_ms}ms"
            )

        front_path = action.resolve_camera_path("front", base_dir)
        side_path = action.resolve_camera_path("side", base_dir)
        front_needed = {s.front_frame_idx for s in steps if s.front_frame_idx is not None}
        side_needed = {s.side_frame_idx for s in steps if s.side_frame_idx is not None}

        front_frames = (
            _decode_needed_frames(front_path, front_needed)
            if (front_path is not None and front_path.is_file())
            else {}
        )
        side_frames = (
            _decode_needed_frames(side_path, side_needed)
            if (side_path is not None and side_path.is_file())
            else {}
        )
        if not front_frames and not side_frames:
            raise ExtractionError(f"Could not decode any frames for action {action.action_id!r}")

        detector = self._get_detector()
        pose_est = self._get_pose()
        visual_enc = self._get_visual()

        front_asset = action.cameras.get("front")
        side_asset = action.cameras.get("side")
        front_tracker = CausalCricketTracker(front_asset.width, front_asset.height) if front_asset else None
        side_tracker = CausalCricketTracker(side_asset.width, side_asset.height) if side_asset else None
        front_bio = CausalBiomechanicsTracker()
        side_bio = CausalBiomechanicsTracker()

        num_steps = len(steps)
        timestamps = np.zeros(num_steps, dtype=np.float64)
        mod_names = list(BASE_MODALITIES) + (list(DINO_MODALITIES) if self.enable_dino else [])
        modalities: dict[str, list[np.ndarray]] = {name: [] for name in mod_names}
        masks: dict[str, list[float]] = {name: [] for name in mod_names}

        handed_val = {"right": 1.0, "left": -1.0}.get(action.player.handedness.value, 0.0)
        sync_info = check_sync_quality(action)

        telemetry_frames: list[dict[str, Any]] = []
        dino_vectors = {"front": {}, "side": {}}
        dino_dim: int | None = MOCK_DINO_DIM if self.backend == "mock" else None

        for step in steps:
            timestamps[step.step_index] = step.timestamp_ms
            step_tel: dict[str, Any] = {
                "step_index": step.step_index,
                "timestamp_ms": step.timestamp_ms,
                "front_frame_idx": step.front_frame_idx,
                "side_frame_idx": step.side_frame_idx,
                "sync_delta_ms": step.sync_delta_ms,
                "is_pre_contact": (
                    True if action.earliest_contact_time_ms() is None else step.timestamp_ms < float(action.earliest_contact_time_ms())
                ),
            }

            for view, frame_map, f_idx, tracker, bio in (
                ("front", front_frames, step.front_frame_idx, front_tracker, front_bio),
                ("side", side_frames, step.side_frame_idx, side_tracker, side_bio),
            ):
                frame = frame_map.get(f_idx) if f_idx is not None else None
                if frame is None or tracker is None:
                    modalities[f"{view}_pose"].append(np.zeros(BIOMECH_FEATURE_DIM, dtype=np.float32))
                    masks[f"{view}_pose"].append(0.0)
                    modalities[f"{view}_bat"].append(np.zeros(BAT_FEATURE_DIM, dtype=np.float32))
                    masks[f"{view}_bat"].append(0.0)
                    modalities[f"{view}_ball"].append(np.zeros(BALL_FEATURE_DIM, dtype=np.float32))
                    masks[f"{view}_ball"].append(0.0)
                    if self.enable_dino:
                        modalities[f"{view}_dino"].append(None)  # padded once dim is known
                        masks[f"{view}_dino"].append(0.0)
                    if collect_telemetry:
                        step_tel[view] = {"present": False}
                    continue

                prev_box = tracker.last_batter_box
                frame_key = (
                    blake2b(np.ascontiguousarray(frame).data, digest_size=16).digest(),
                    prev_box.tobytes() if prev_box is not None else b"",
                    bool(collect_telemetry if collect_silhouette is None else collect_silhouette),
                )
                cached_step = self._frame_memo.get(frame_key)
                if cached_step is not None:
                    self._frame_memo.move_to_end(frame_key)
                    dets, pose, vis = cached_step
                else:
                    dets = detector.detect(frame, previous_batter_box=prev_box)
                    if self.backend == "real":
                        pose = pose_est.estimate(
                            frame,
                            dets,
                            collect_silhouette=collect_telemetry if collect_silhouette is None else collect_silhouette,
                        )
                    else:
                        pose = pose_est.estimate(frame, dets)
                    if self.enable_dino and visual_enc is not None and dets.batter is not None:
                        vis = visual_enc.encode(frame, dets.batter.bbox_xyxy)
                    else:
                        vis = None
                    self._frame_memo[frame_key] = (dets, pose, vis)
                    if len(self._frame_memo) > self._frame_memo_limit:
                        self._frame_memo.popitem(last=False)

                bat_vec, bat_mask, ball_vec, ball_mask, trk_tel = tracker.update(step.timestamp_ms, dets)
                pose_vec, pose_mask, bio_tel = bio.update(step.timestamp_ms, pose)

                modalities[f"{view}_pose"].append(pose_vec)
                masks[f"{view}_pose"].append(pose_mask)
                modalities[f"{view}_bat"].append(bat_vec)
                masks[f"{view}_bat"].append(bat_mask)
                modalities[f"{view}_ball"].append(ball_vec)
                masks[f"{view}_ball"].append(ball_mask)

                dino_tel = None
                if self.enable_dino and vis is not None:
                    dino_dim = int(vis.vector.size)
                    modalities[f"{view}_dino"].append(vis.vector)
                    masks[f"{view}_dino"].append(1.0)
                    if collect_telemetry:
                        vectors = dino_vectors[view]
                        current = vis.cls_vector / max(float(np.linalg.norm(vis.cls_vector)), 1e-8)
                        previous = vectors.get(step.step_index - 1)
                        vectors[step.step_index] = current
                        dino_tel = {
                            "region": "batter",
                            "previous_cosine": (
                                round(float(np.clip(current @ previous, -1, 1)), 5)
                                if previous is not None else None
                            ),
                            "layer": vis.layer,
                            "crop_bbox_xyxy": vis.crop_bbox_xyxy,
                            "grid_hw": [int(vis.patch_norms.shape[0]), int(vis.patch_norms.shape[1])],
                            "patch_l2_norms": np.round(vis.patch_norms, 3).tolist(),
                            "pooled_2x2_norms": np.round(vis.pooled_2x2, 3).tolist(),
                        }

                elif self.enable_dino:
                    modalities[f"{view}_dino"].append(None)
                    masks[f"{view}_dino"].append(0.0)

                if collect_telemetry:
                    frame_url = None
                    if frames_output_dir is not None:
                        view_dir = frames_output_dir / view
                        h_f, w_f = frame.shape[:2]
                        ratio = min(1.0, 480.0 / max(h_f, w_f))
                        resized = (
                            cv2.resize(frame, (round(w_f * ratio), round(h_f * ratio)), interpolation=cv2.INTER_AREA)
                            if ratio < 1.0
                            else frame
                        )
                        ok, blob = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        if ok:
                            fname = f"{step.step_index:03d}.jpg"
                            atomic_write(view_dir / fname, lambda temp: temp.write_bytes(blob.tobytes()))
                            frame_url = f"{frames_url_prefix}/{view}/{fname}" if frames_url_prefix else fname
                    step_tel[view] = {
                        "present": True,
                        "width": int(frame.shape[1]),
                        "height": int(frame.shape[0]),
                        "frame_image": frame_url,
                        "batter_bbox_xyxy": [round(float(v), 1) for v in dets.batter.bbox_xyxy]
                        if dets.batter is not None
                        else None,
                        "other_person_bboxes": [
                            {"bbox_xyxy": [round(float(v), 1) for v in o.bbox_xyxy], "score": round(o.score, 3)}
                            for o in dets.other_people
                        ],
                        "pose": bio_tel,
                        "bat": trk_tel["bat"],
                        "ball": trk_tel["ball"],
                        "dino": dino_tel,
                    }

            # Context vector (strictly causal: uses ONLY current/past elapsed time & camera/sync metadata)
            elapsed_sec = float((step.timestamp_ms - steps[0].timestamp_ms) / 1000.0)
            ctx_vec = np.array(
                [
                    1.0 if step.front_frame_idx is not None else 0.0,
                    1.0 if step.side_frame_idx is not None else 0.0,
                    handed_val,
                    float(np.clip(action.synchronization.uncertainty_ms / 50.0, 0.0, 2.0)),
                    float(np.clip((step.sync_delta_ms or 0.0) / 50.0, 0.0, 2.0)),
                    float(np.clip(elapsed_sec, 0.0, 5.0)),
                    float(masks["front_pose"][-1]),
                    float(masks["side_pose"][-1]),
                ],
                dtype=np.float32,
            )
            modalities["context"].append(ctx_vec)
            masks["context"].append(1.0)
            if collect_telemetry:
                telemetry_frames.append(step_tel)

        # Finalize arrays, filling missing DINOv3 rows with zeros strictly paired with mask=0.0
        final_modalities: dict[str, np.ndarray] = {}
        final_masks: dict[str, np.ndarray] = {}
        resolved_dino_dim = dino_dim or (5 * (768 if self.dino_size == "vitb16" else 1024))
        for name in mod_names:
            rows = modalities[name]
            if name in DINO_MODALITIES:
                rows = [
                    np.zeros(resolved_dino_dim, dtype=np.float32) if r is None else r
                    for r in rows
                ]
            final_modalities[name] = np.stack(rows).astype(np.float32)
            final_masks[name] = np.asarray(masks[name], dtype=np.float32)

        input_quality = _input_quality(final_masks, "; ".join(sync_info["warnings"]) or None)

        telemetry: dict[str, Any] = {}
        if collect_telemetry:
            # Preserve timeline indices across camera gaps. Missing pairs have no similarity.
            similarity = {}
            for view, vectors in dino_vectors.items():
                if not vectors:
                    similarity[view] = None
                    continue
                matrix = np.stack(list(vectors.values()))
                cosine = np.round(np.clip(matrix @ matrix.T, -1, 1), 4)
                aligned = [[None] * num_steps for _ in steps]
                for i, row in enumerate(vectors):
                    for j, col in enumerate(vectors):
                        aligned[row][col] = float(cosine[i, j])
                similarity[view] = aligned
            telemetry = {
                "schema_version": 2,
                "extractor_version": self.version,
                "action_id": action.action_id,
                "backend": self.backend,
                "enable_dino": self.enable_dino,
                "contact_ms": action.earliest_contact_time_ms(),
                "contact_interval_ms": list(action.contact_interval_ms()) if action.contact_interval_ms() is not None else None,
                "events": {k: v.model_dump(mode="json") for k, v in action.events.items()},
                "synchronization": sync_info,
                "input_quality": input_quality.model_dump(mode="json"),
                "frames": telemetry_frames,
                "dinov3_similarity": similarity,
                "dino_size": self.dino_size if self.enable_dino and self.backend == "real" else None,
            }

        return MultimodalSequence(
            action_id=action.action_id,
            timestamps_ms=timestamps,
            frame_ends_ms=_exposure_ends(action, steps),
            modalities=final_modalities,
            masks=final_masks,
            input_quality=input_quality,
            nominal_horizon_ms=horizon_ms,
            effective_lead_time_ms=effective_lead,
            contact_ms=action.earliest_contact_time_ms(),
            telemetry=telemetry,
        )


class FeatureCache:
    """Content-addressed cache for causal multimodal sequences isolated by split and config."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _cache_path(
        self,
        action: ActionRecord,
        extractor: CricketFeatureExtractor,
        horizon_ms: int | None,
    ) -> Path:
        identity = json.dumps(
            {
                "action_id": action.action_id,
                "split": action.split,
                "cameras": {k: v.sha256 for k, v in sorted(action.cameras.items())},
                "sync": action.synchronization.model_dump(mode="json"),
                "contact_ms": action.earliest_contact_time_ms(),
                "horizon_ms": horizon_ms,
                "settings": extractor.settings,
                "frame_end_cache": 1,
            },
            sort_keys=True,
        ).encode("utf-8")
        return self.directory / f"{sha256(identity).hexdigest()}.npz"

    def get_or_extract(
        self,
        action: ActionRecord,
        extractor: CricketFeatureExtractor,
        *,
        base_dir: Path | None = None,
        horizon_ms: int | None = None,
    ) -> MultimodalSequence:
        target = self._cache_path(action, extractor, horizon_ms)
        if target.is_file():
            loaded = self._load(target, action, horizon_ms)
            if loaded is not None:
                return loaded
        seq = extractor.extract(action, base_dir=base_dir, horizon_ms=horizon_ms, include_post_contact=False)
        self._save(target, seq)
        return seq

    def _save(self, path: Path, seq: MultimodalSequence) -> None:
        arrays: dict[str, np.ndarray] = {
            "timestamps_ms": seq.timestamps_ms,
            "frame_ends_ms": seq.frame_ends_ms,
            "meta_json": np.array(
                json.dumps(
                    {
                        "action_id": seq.action_id,
                        "nominal_horizon_ms": seq.nominal_horizon_ms,
                        "effective_lead_time_ms": seq.effective_lead_time_ms,
                        "contact_ms": seq.contact_ms,
                        "input_quality": seq.input_quality.model_dump(mode="json"),
                        "modality_names": list(seq.modalities.keys()),
                    }
                )
            ),
        }
        for name, arr in seq.modalities.items():
            arrays[f"mod__{name}"] = arr
            arrays[f"mask__{name}"] = seq.masks[name]
        atomic_write(path, lambda temp: np.savez_compressed(temp, **arrays))

    def _load(self, path: Path, action: ActionRecord, horizon_ms: int | None) -> MultimodalSequence | None:
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta_json"]))
                if meta["action_id"] != action.action_id or meta["nominal_horizon_ms"] != horizon_ms:
                    return None
                mod_names = meta["modality_names"]
                modalities = {name: np.asarray(data[f"mod__{name}"], dtype=np.float32) for name in mod_names}
                masks = {name: np.asarray(data[f"mask__{name}"], dtype=np.float32) for name in mod_names}
                return MultimodalSequence(
                    action_id=action.action_id,
                    timestamps_ms=np.asarray(data["timestamps_ms"], dtype=np.float64),
                    frame_ends_ms=np.asarray(data["frame_ends_ms"], dtype=np.float64),
                    modalities=modalities,
                    masks=masks,
                    input_quality=InputQualityReport.model_validate(meta["input_quality"]),
                    nominal_horizon_ms=meta["nominal_horizon_ms"],
                    effective_lead_time_ms=meta["effective_lead_time_ms"],
                    contact_ms=meta["contact_ms"],
                )
        except (OSError, ValueError, KeyError, BadZipFile, EOFError):
            return None
