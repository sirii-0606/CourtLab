"""Frozen SAM 3D Body and DINOv3 backends for the real-video pilot."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from .extractor import ExtractionError, PHASES, ShotFeatures
from .motion import (
    Detection, box_metrics, fill_single_sample_gaps, mechanics, sample_video, stroke_phases,
    swing_excursion, track_activity, track_image_motion, track_people,
)


SAM_REPO = "facebook/sam-3d-body-dinov3"
SAM_REVISION = "11aaa346c7204874a1cbafe3d39a979080b2c55a"
DINO_MODELS = {
    "vitb16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", "5931719e67bbdb9737e363e781fb0c67687896bc"),
    "vitl16": ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
}
SAM_FILES = ("model.ckpt", "model_config.yaml", "assets/mhr_model.pt")


def snapshot(repo, revision, files):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        return Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=list(files)))
    except (HfHubHTTPError, OSError) as error:
        raise ValueError(f"Cannot fetch {repo}. Request access to the model and authenticate with hf auth login.") from error


class PersonDetector:
    """A lightweight CPU detector keeps the GPU available for body recovery."""

    def __init__(self):
        try:
            import torch
            from torchvision.models.detection import (
                SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large,
            )
            torch.set_num_threads(min(4, torch.get_num_threads()))
            weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
            self.detector = ssdlite320_mobilenet_v3_large(weights=weights, progress=False)
        except (ImportError, RuntimeError, OSError) as error:
            raise ValueError(f"Could not load the TorchVision person detector: {error}") from error
        self.detector.eval().requires_grad_(False)
        self.torch = torch

    def detect_batch(self, frames, min_score=0.35, batch_size=4):
        if not frames:
            return []
        results = []
        with self.torch.inference_mode():
            for start in range(0, len(frames), batch_size):
                chunk = frames[start:start + batch_size]
                scales, tensors = [], []
                for frame in chunk:
                    h, w = frame.shape[:2]
                    scale = min(1.0, 960.0 / max(h, w))
                    resized = (
                        cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                                   interpolation=cv2.INTER_AREA)
                        if scale < 1.0 else frame
                    )
                    scales.append(scale)
                    tensors.append(
                        self.torch.from_numpy(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
                    )
                for frame, scale, detections in zip(chunk, scales, self.detector(tensors), strict=True):
                    min_height = np.clip(round(frame.shape[0] * 0.06), 8, 24)
                    boxes = []
                    for box, label, score in zip(
                        detections["boxes"].numpy(), detections["labels"].numpy(),
                        detections["scores"].numpy(), strict=True
                    ):
                        box = box / scale if scale < 1.0 else box
                        if label == 1 and score >= min_score and box[3] - box[1] >= min_height:
                            boxes.append(Detection(box, float(score)))
                    results.append(boxes)
        return results

    def __call__(self, frame, min_score=0.35):
        return self.detect_batch([frame], min_score=min_score)[0]


def _nms_detections(candidates):
    selected = []
    for detection in sorted(candidates, key=lambda item: item.score, reverse=True):
        box = detection.box
        area = max(float((box[2] - box[0]) * (box[3] - box[1])), 1.0)
        duplicate = False
        for other in selected:
            o = other.box
            ix = max(0.0, float(min(box[2], o[2]) - max(box[0], o[0])))
            iy = max(0.0, float(min(box[3], o[3]) - max(box[1], o[1])))
            inter = ix * iy
            other_area = max(float((o[2] - o[0]) * (o[3] - o[1])), 1.0)
            iom = inter / min(area, other_area)
            if box_metrics(box, o)[0] >= 0.25 or iom >= 0.50:
                duplicate = True
                break
        if not duplicate:
            selected.append(detection)
    return selected


def tiled_detections(detector, frame, initial):
    """Retry small or steep-angle players using overlapping crops."""
    return tiled_detections_batch(detector, [frame], [initial])[0]


def tiled_detections_batch(detector, frames, initials):
    """Batch overlapping crop detections across sampled frames."""
    if not frames:
        return []
    crops, meta = [], []
    per_frame = [list(initial) for initial in initials]
    for frame_index, (frame, initial) in enumerate(zip(frames, initials, strict=True)):
        if not initial:
            crops.append(frame)
            meta.append((frame_index, 0, 0))
        height, width = frame.shape[:2]
        tile_width, tile_height = max(1, int(width * 0.55)), max(1, int(height * 0.55))
        offsets_y = (0, (height - tile_height) // 2, height - tile_height)
        offsets_x = (0, (width - tile_width) // 2, width - tile_width)
        for y in offsets_y:
            for x in offsets_x:
                crops.append(frame[y:y + tile_height, x:x + tile_width])
                meta.append((frame_index, x, y))
    if hasattr(detector, "detect_batch"):
        batch_outputs = detector.detect_batch(crops, min_score=0.20)
    else:
        batch_outputs = [detector(crop, min_score=0.20) for crop in crops]
    for (frame_index, x, y), detections in zip(meta, batch_outputs, strict=True):
        offset = (x, y, x, y) if (x or y) else (0, 0, 0, 0)
        for detection in detections:
            per_frame[frame_index].append(Detection(detection.box + offset, detection.score))
    return [_nms_detections(candidates) for candidates in per_frame]


def spans_stroke(track, count):
    return len(track) >= 6 and min(track) <= count // 4 and max(track) >= 3 * count // 4


def _track_score(track):
    return float(np.mean([detection.score for detection in track.values()]))


def spans_motion(track, count):
    return len(track) >= max(6, count // 2) and min(track) <= count // 3 and max(track) >= 2 * count // 3


def active_hitter_tracks(tracks, samples):
    eligible = [(track_activity(track, samples), _track_score(track), index)
                for index, track in enumerate(tracks)
                if spans_stroke(track, len(samples))]
    if not eligible:
        return []
    max_score = max(score for _, score, _ in eligible)
    score_floor = min(0.25, max_score * 0.5)
    filtered = [item for item in eligible if item[1] >= score_floor] or eligible
    filtered.sort(key=lambda item: item[0] * (0.5 + item[1]), reverse=True)
    top_activity = max(item[0] for item in filtered)
    minimum = max(0.75, top_activity * 0.40)
    return [index for activity, _, index in filtered[:2] if activity >= minimum]


def motion_hitter_tracks(tracks, samples):
    eligible = {i: track for i, track in enumerate(tracks) if spans_motion(track, len(samples))}
    if not eligible:
        return {}
    motion = dict(zip(eligible, track_image_motion(list(eligible.values()), samples), strict=True))
    minimum = max(.18, .25 * max(motion.values()))
    chosen = sorted((i for i in eligible if motion[i] >= minimum),
                    key=lambda i: motion[i] * (.5 + _track_score(eligible[i])), reverse=True)
    return {i: motion[i] for i in chosen[:3]}


def foreground_detections(detector, frames, initials):
    """Search overlapping lower crops for players clipped at the video edge."""
    height, width = frames[0].shape[:2]
    top, tile = round(.37 * height), round(.53 * width)
    lefts = (0, (width - tile) // 2, width - tile)
    pad = max(1, round(.12 * height))
    crops = [cv2.copyMakeBorder(frame[top:, left:left + tile], 0, pad, 0, 0, cv2.BORDER_CONSTANT,
                                value=tuple(float(c) for c in frame[-1, left:left + tile].mean(axis=0)))
             for frame in frames for left in lefts]
    output = detector.detect_batch(crops, min_score=.16)
    per_frame = [list(items) for items in initials]
    for crop_index, detections in enumerate(output):
        frame_index, column = divmod(crop_index, len(lefts))
        for detection in detections:
            box = detection.box + (lefts[column], top, lefts[column], top)
            box[3] = min(box[3], height)
            if box[3] - box[1] >= .08 * height:
                per_frame[frame_index].append(Detection(box, detection.score))
    return [_nms_detections(items) for items in per_frame]


def has_foreground_track(tracks, count, height):
    return any(spans_motion(track, count) and np.median([d.box[3] - d.box[1] for d in track.values()]) >= .19 * height
               and np.median([d.box[3] for d in track.values()]) >= .58 * height for track in tracks)


def needs_tiled_detection(tracks, samples):
    candidates = [track for track in tracks if spans_stroke(track, len(samples))]
    if not candidates:
        return True
    if len(candidates) > 1:
        return False
    frame_height = samples[0].frame.shape[0]
    heights = [item.box[3] - item.box[1] for item in candidates[0].values()]
    return bool(np.median(heights) < 0.32 * frame_height)


def mesh_frame(frame, pose, faces):
    """Project SAM camera-space mesh vertices into the source image."""
    camera_vertices = np.asarray(pose["pred_vertices"]) + np.asarray(pose["pred_cam_t"]).reshape(1, 3)
    focal = float(np.asarray(pose["focal_length"]).reshape(-1)[0])
    if not np.isfinite(focal) or focal <= 0:
        raise ExtractionError("SAM 3D Body returned an invalid focal length")
    height, width = frame.shape[:2]
    usable = np.isfinite(camera_vertices).all(axis=1) & (camera_vertices[:, 2] > 1e-4)
    faces = faces[usable[faces].all(axis=1)]
    if not len(faces):
        raise ExtractionError("SAM 3D Body returned no projectable mesh faces")
    pixels = np.zeros((len(camera_vertices), 2), dtype=np.float32)
    pixels[usable] = (
        focal * camera_vertices[usable, :2] / camera_vertices[usable, 2:3] + (width / 2, height / 2)
    )
    triangles = np.rint(pixels.clip(-32768, 32767)).astype(np.int32)[faces]
    overlay = frame.copy()
    cv2.polylines(overlay, triangles, True, (45, 230, 160), 1, cv2.LINE_AA)
    return cv2.addWeighted(frame, 0.52, overlay, 0.48, 0)


def crop_player(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    margin = 0.15 * max(x2 - x1, y2 - y1)
    left, top = np.maximum(0, np.floor([x1 - margin, y1 - margin])).astype(int)
    right, bottom = np.minimum([width, height], np.ceil([x2 + margin, y2 + margin])).astype(int)
    if left >= right or top >= bottom:
        raise ExtractionError("Tracked hitter's crop is empty")
    return cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB)


def dino_features(hidden_states, final, pixels, *, patch_size, register_count, middle_layer):
    import torch

    height, width = (side // patch_size for side in pixels.shape[-2:])
    patches = hidden_states[middle_layer][:, 1 + register_count:]
    if patches.shape[1] != height * width:
        raise ExtractionError("DINOv3 patch count does not match its input grid")
    grid = patches.transpose(1, 2).reshape(len(patches), -1, height, width)
    spatial = torch.nn.functional.adaptive_avg_pool2d(grid.float(), (2, 2)).permute(0, 2, 3, 1)
    return spatial.cpu().numpy(), final[:, 0].float().cpu().numpy()


def encode_dino(processor, model, crops):
    import torch

    device = next(model.parameters()).device
    inputs = processor(images=crops, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
        return dino_features(
            outputs.hidden_states, outputs.last_hidden_state, inputs["pixel_values"],
            patch_size=model.config.patch_size, register_count=model.config.num_register_tokens,
            middle_layer=model.config.num_hidden_layers // 2,
        )


@dataclass
class Tracking:
    samples: list
    fps: float
    tracks: list
    active_tracks: list | dict
    image_motion: dict
    tiled_detection: bool
    foreground_search: bool


@dataclass
class Analysis:
    samples: list
    fps: float
    poses: dict
    phases: tuple
    body: np.ndarray
    swing_score: float
    runner_up_score: float | None
    interpolated_frames: list
    tiled_detection: bool
    hitter_image_motion: float | None = None
    arm_excursion: float | None = None
    foreground_search: bool = False

    def diagnostics(self, expected_contact=None):
        numbers = {phase: self.samples[index].number for phase, index in zip(PHASES, self.phases, strict=True)}
        result = {
            "fps": self.fps,
            "sampled_frames": [sample.number for sample in self.samples],
            "tracked_pose_frames": [self.samples[index].number for index in sorted(self.poses)],
            "interpolated_box_frames": self.interpolated_frames,
            "tiled_detection": self.tiled_detection,
            "phase_frames": numbers,
            "phase_boxes_xyxy": {phase: self.poses[index]["bbox"].tolist()
                                 for phase, index in zip(PHASES, self.phases, strict=True)},
            "contact_method": "sustained_torso_normalized_wrist_motion",
            "swing_score": self.swing_score,
            "runner_up_swing_score": self.runner_up_score,
            "hitter_image_motion": self.hitter_image_motion,
            "arm_excursion": self.arm_excursion,
            "foreground_search": self.foreground_search,
        }
        if expected_contact is not None:
            if not 0 <= expected_contact <= self.samples[-1].number:
                raise ValueError("Known contact frame falls outside the sampled clip")
            error = numbers["contact"] - expected_contact
            result.update(expected_contact_frame=expected_contact, contact_error_frames=error,
                          contact_error_seconds=error / self.fps)
        return result


class RealExtractor:
    name = "real"
    version = 5

    def __init__(self, dino_size="vitb16", samples=17, dino_device="cpu", tracking="stroke"):
        if dino_size not in DINO_MODELS or samples < 6:
            raise ValueError("Use a supported DINOv3 size and at least six requested samples")
        if dino_device not in ("auto", "cuda", "cpu"):
            raise ValueError("DINOv3 device must be auto, cuda, or cpu")
        if tracking not in ("legacy", "motion", "stroke"):
            raise ValueError("Hitter tracking must be legacy, motion, or stroke")
        self.settings = {"dino_size": dino_size, "samples": samples, "dino_device": dino_device}
        self.tracking = tracking
        if tracking == "legacy":
            self.version = 3
        else:
            self.settings["tracking"] = tracking
            if tracking == "motion":
                self.version = 4

    @cached_property
    def detector(self):
        return PersonDetector()

    @cached_property
    def sam(self):
        import gc

        try:
            import torch
            from sam_3d_body import SAM3DBodyEstimator
            from sam_3d_body.models.meta_arch import SAM3DBody
            from sam_3d_body.utils.checkpoint import load_state_dict
            from sam_3d_body.utils.config import get_config
        except (ImportError, OSError, RuntimeError) as error:
            raise ValueError(f"Install the Meta SAM 3D Body runtime before using --backend real: {error}") from error
        if not torch.cuda.is_available():
            raise ValueError("Meta's SAM 3D Body estimator requires a CUDA-enabled PyTorch runtime")
        directory = snapshot(SAM_REPO, SAM_REVISION, SAM_FILES)
        for name in SAM_FILES:
            if not (directory / name).is_file():
                raise ValueError(f"Missing SAM 3D Body snapshot file {name}")
        config = get_config(str(directory / "model_config.yaml"))
        config.defrost()
        config.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(directory / "assets/mhr_model.pt")
        config.freeze()
        model = SAM3DBody(config)
        # Body-only inference never calls these branches. Drop them before loading
        # checkpoint tensors and memory-map the checkpoint to keep host RAM low.
        model.head_pose_hand = None
        model.decoder_hand = None
        gc.collect()
        checkpoint = torch.load(str(directory / "model.ckpt"), map_location="cpu", weights_only=False, mmap=True)
        load_state_dict(model, checkpoint.get("state_dict", checkpoint), strict=False)
        del checkpoint
        gc.collect()
        model.eval().requires_grad_(False).to("cuda")
        return SAM3DBodyEstimator(model, config)

    @cached_property
    def dino(self):
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except (ImportError, OSError, RuntimeError) as error:
            raise ValueError(f"Install Transformers with DINOv3 support: {error}") from error
        repo, revision = DINO_MODELS[self.settings["dino_size"]]
        directory = snapshot(repo, revision, ("config.json", "preprocessor_config.json", "*.safetensors"))
        processor = AutoImageProcessor.from_pretrained(directory)
        model = AutoModel.from_pretrained(directory).eval().requires_grad_(False)
        preference = self.settings["dino_device"]
        if preference == "cuda" and not torch.cuda.is_available():
            raise ValueError("DINOv3 was configured for CUDA but CUDA is unavailable")
        if preference != "cpu" and torch.cuda.is_available():
            try:
                model.to("cuda")
            except torch.cuda.OutOfMemoryError:
                if preference == "cuda":
                    raise
                model.to("cpu")
                torch.cuda.empty_cache()
        return processor, model

    def detections(self, path, hitter_roi=None):
        samples, fps = sample_video(path, self.settings["samples"])
        frames = [sample.frame for sample in samples]
        offset = None
        if hitter_roi is not None:
            left, top, right, bottom = hitter_roi
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("Hitter region must be left top right bottom in normalized video coordinates")
            height, width = frames[0].shape[:2]
            x0, y0, x1, y1 = (round(left * width), round(top * height), round(right * width), round(bottom * height))
            if min(x1 - x0, y1 - y0) < 8:
                raise ValueError("Hitter region must be at least eight pixels wide and high")
            frames = [frame[y0:y1, x0:x1] for frame in frames]
            offset = np.array([x0, y0, x0, y0])
        initial = (self.detector.detect_batch(frames, min_score=.20)
                   if offset is not None and self.tracking == "stroke" else self.detector.detect_batch(frames))
        gap = 3 if self.tracking == "legacy" else 5
        tracks = track_people(initial, max_gap=gap)
        tiled = (needs_tiled_detection(tracks, samples) if offset is None else
                 not any(spans_motion(track, len(samples)) for track in tracks))
        if tiled:
            tracks = track_people(tiled_detections_batch(self.detector, frames, initial), max_gap=gap)
        if offset is not None:
            tracks = [{i: Detection(d.box + offset, d.score) for i, d in track.items()} for track in tracks]
        return samples, fps, tracks, tiled

    def prepare_tracking(self, path, hitter_roi=None):
        samples, fps, tracks, tiled = self.detections(path, hitter_roi)
        image_motion = {}
        foreground_search = False
        if self.tracking == "legacy":
            active_tracks = active_hitter_tracks(tracks, samples)
        else:
            image_motion = motion_hitter_tracks(tracks, samples)
            frame_height = samples[0].frame.shape[0]
            if hitter_roi is None and not tiled and not any(
                np.median([d.box[3] - d.box[1] for d in tracks[i].values()]) >= .16 * frame_height
                for i in image_motion
            ):
                frames = [sample.frame for sample in samples]
                initials = [[] for _ in samples]
                for track in tracks:
                    for index, detection in track.items():
                        initials[index].append(detection)
                tracks = track_people(tiled_detections_batch(self.detector, frames, initials), max_gap=5)
                image_motion = motion_hitter_tracks(tracks, samples)
                tiled = True
            if self.tracking == "stroke" and hitter_roi is None and not has_foreground_track(
                [tracks[i] for i in image_motion], len(samples), frame_height
            ):
                frames = [sample.frame for sample in samples]
                initials = [[] for _ in samples]
                for track in tracks:
                    for index, detection in track.items():
                        initials[index].append(detection)
                tracks = track_people(foreground_detections(self.detector, frames, initials), max_gap=5)
                image_motion = motion_hitter_tracks(tracks, samples)
                foreground_search = True
            active_tracks = image_motion
        if not active_tracks:
            raise ExtractionError("Could not track an active hitter across the stroke")
        return Tracking(samples, fps, tracks, active_tracks, image_motion, tiled, foreground_search)

    def analyze(self, path, hitter_roi=None):
        observer = getattr(self, 'analysis_observer', None)
        if observer:
            observer.stage('Tracking the hitter')
        analysis = self.analyze_tracking(self.prepare_tracking(path, hitter_roi))
        if observer:
            observer.contact(analysis, self.sam.faces)
        return analysis

    def analyze_tracking(self, tracking):
        import torch

        samples, fps, tracks = tracking.samples, tracking.fps, tracking.tracks
        active_tracks, image_motion = tracking.active_tracks, tracking.image_motion
        sam = self.sam
        poses_by_track = {track_id: {} for track_id in active_tracks}
        frame_boxes = {}
        max_missing = 1 if self.tracking == "legacy" else 4
        for track_id in active_tracks:
            for index, box in fill_single_sample_gaps(tracks[track_id], max_missing=max_missing):
                frame_boxes.setdefault(index, []).append((track_id, box))
        observer = getattr(self, 'analysis_observer', None)
        for count, (index, items) in enumerate(sorted(frame_boxes.items()), start=1):
            rgb = cv2.cvtColor(samples[index].frame, cv2.COLOR_BGR2RGB)
            boxes = np.stack([box for _, box in items])
            with torch.inference_mode():
                predictions = sam.process_one_image(rgb, bboxes=boxes, inference_type="body")
            if observer:
                observer.frame(count, len(frame_boxes), samples[index], predictions, sam.faces)
            for (track_id, box), pose in zip(items, predictions or (), strict=False):
                joints = pose["pred_keypoints_3d"]
                if np.isfinite(joints).all() and np.isfinite(pose["body_pose_params"]).all():
                    poses_by_track[track_id][index] = {**pose, "bbox": box}
        candidates = []
        for track_id in active_tracks:
            track = tracks[track_id]
            poses = poses_by_track[track_id]
            spans = spans_stroke if self.tracking == "legacy" else spans_motion
            if not spans(poses, len(samples)):
                continue
            try:
                phases, swing_score, speeds = stroke_phases(poses, samples, fps)
                by_index = dict(zip(sorted(poses), speeds, strict=True))
                body = np.stack([
                    np.r_[poses[index]["body_pose_params"].ravel(), mechanics(poses[index]["pred_keypoints_3d"]),
                          by_index[index]]
                    for index in phases
                ]).astype(np.float32)
            except ExtractionError:
                continue
            interpolated = [samples[index].number for index in sorted(poses) if index not in track]
            support = image_motion.get(track_id)
            excursion = (swing_excursion(poses, samples, phases[2], fps) if self.tracking == "stroke" else None)
            analysis = Analysis(samples, fps, poses, phases, body, swing_score, None, interpolated,
                                tracking.tiled_detection, support, excursion, tracking.foreground_search)
            if support is None:
                rank_score = swing_score * _track_score(track) * np.sqrt(max(track_activity(track, samples), 0.1))
            else:
                rank_score = np.sqrt(swing_score) * support * (.5 + _track_score(track))
                if excursion is not None:
                    rank_score *= .4 + min(excursion, 2.0)
            candidates.append((rank_score, analysis))
        if not candidates:
            raise ExtractionError("Could not recover a hitter across preparation, contact, and follow-through")
        candidates.sort(key=lambda item: item[0], reverse=True)
        winner = candidates[0][1]
        if len(candidates) > 1:
            winner.runner_up_score = candidates[1][1].swing_score
        return winner

    def extract(self, path, hitter_roi=None):
        analysis = self.analyze(path) if hitter_roi is None else self.analyze(path, hitter_roi)
        return self.encode_analysis(analysis)

    def extract_with_prior(self, path, prior):
        tracking = self.prepare_tracking(path)
        # Without the new crop search and with one candidate, v4 and v5 use
        # identical boxes and phases. The new wrist evidence only affects ranking.
        if len(tracking.active_tracks) == 1 and not tracking.foreground_search:
            return prior
        return self.encode_analysis(self.analyze_tracking(tracking)).fused()

    def encode_analysis(self, analysis):
        import torch

        processor, model = self.dino
        crops = [crop_player(analysis.samples[index].frame, analysis.poses[index]["bbox"])
                 for index in analysis.phases]
        try:
            spatial, semantic = encode_dino(processor, model, crops)
        except torch.cuda.OutOfMemoryError:
            if self.settings["dino_device"] != "auto":
                raise ExtractionError("CUDA ran out of memory during DINOv3 inference") from None
            model.to("cpu")
            torch.cuda.empty_cache()
            spatial, semantic = encode_dino(processor, model, crops)
        if not np.isfinite(spatial).all() or not np.isfinite(semantic).all():
            raise ExtractionError("DINOv3 returned nonfinite features")
        return ShotFeatures(analysis.body, spatial, semantic)

    def phase_images(self, analysis):
        return [mesh_frame(analysis.samples[index].frame, analysis.poses[index], self.sam.faces)
                for index in analysis.phases]
