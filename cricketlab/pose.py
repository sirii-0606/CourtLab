"""Frozen SAM 3D Body adapter, deterministic mock pose estimator, and causal cricket biomechanics."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import cached_property
import gc
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from .detection import FrameDetections


# Meta MHR70 keypoint indices (SAM 3D Body)
HEAD = 0
SHOULDERS = (5, 6)
ELBOWS = (7, 8)
HIPS = (9, 10)
KNEES = (11, 12)
ANKLES = (13, 14)
WRISTS = (62, 41)

JOINT_NAME_MAP = (
    ("head", HEAD),
    ("l_shoulder", SHOULDERS[0]),
    ("r_shoulder", SHOULDERS[1]),
    ("l_elbow", ELBOWS[0]),
    ("r_elbow", ELBOWS[1]),
    ("l_wrist", WRISTS[0]),
    ("r_wrist", WRISTS[1]),
    ("l_hip", HIPS[0]),
    ("r_hip", HIPS[1]),
    ("l_knee", KNEES[0]),
    ("r_knee", KNEES[1]),
    ("l_ankle", ANKLES[0]),
    ("r_ankle", ANKLES[1]),
)

SAM_REPO = "facebook/sam-3d-body-dinov3"
SAM_REVISION = "11aaa346c7204874a1cbafe3d39a979080b2c55a"
SAM_FILES = ("model.ckpt", "model_config.yaml", "assets/mhr_model.pt")

BIOMECH_FEATURE_DIM = 24


def angle_rad(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u = a - b
    v = c - b
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    cos_val = float(np.clip(np.dot(u, v) / max(denom, 1e-6), -1.0, 1.0))
    return float(math.acos(cos_val))


def vector_cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(np.dot(a, b) / max(denom, 1e-6), -1.0, 1.0))


def _snapshot(repo: str, revision: str, files: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        return Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=list(files)))
    except (HfHubHTTPError, OSError) as error:
        raise ValueError(
            f"Cannot fetch {repo}. Request model access and authenticate with `hf auth login`."
        ) from error


def _project_mesh(frame_shape: tuple[int, ...], pose: dict, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    camera_vertices = np.asarray(pose["pred_vertices"]) + np.asarray(pose["pred_cam_t"]).reshape(1, 3)
    focal = float(np.asarray(pose["focal_length"]).reshape(-1)[0])
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError("SAM 3D Body returned an invalid focal length")
    height, width = frame_shape[:2]
    usable = np.isfinite(camera_vertices).all(axis=1) & (camera_vertices[:, 2] > 1e-4)
    valid_faces = faces[usable[faces].all(axis=1)]
    if not len(valid_faces):
        raise ValueError("SAM 3D Body returned no projectable mesh faces")
    pixels = np.zeros((len(camera_vertices), 2), dtype=np.float32)
    pixels[usable] = (
        focal * camera_vertices[usable, :2] / camera_vertices[usable, 2:3] + (width / 2.0, height / 2.0)
    )
    return pixels, valid_faces


def mesh_frame(frame: np.ndarray, pose: dict, faces: np.ndarray) -> np.ndarray:
    pixels, valid_faces = _project_mesh(frame.shape, pose, faces)
    triangles = np.rint(pixels.clip(-32768, 32767)).astype(np.int32)[valid_faces]
    overlay = frame.copy()
    cv2.polylines(overlay, triangles, True, (45, 230, 160), 1, cv2.LINE_AA)
    return cv2.addWeighted(frame, 0.52, overlay, 0.48, 0)


def mesh_silhouette(
    frame_shape: tuple[int, ...], pose: dict, faces: np.ndarray, max_width: int = 480
) -> tuple[float, list[list[list[float]]], str | None]:
    height, width = frame_shape[:2]
    pixels, valid_faces = _project_mesh(frame_shape, pose, faces)
    scale = min(1.0, max_width / max(height, width))
    pw, ph = max(1, round(width * scale)), max(1, round(height * scale))
    scaled = np.rint((pixels * scale).clip(-32768, 32767)).astype(np.int32)[valid_faces]
    mask = np.zeros((ph, pw), dtype=np.uint8)
    for start in range(0, len(scaled), 512):
        cv2.fillPoly(mask, list(scaled[start : start + 512]), 255)
    coverage = float((mask > 0).mean())
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[float]]] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        if cv2.contourArea(contour) < 4:
            continue
        approx = cv2.approxPolyDP(contour, max(1.0, 0.008 * cv2.arcLength(contour, True)), True)
        pts = (approx.reshape(-1, 2) / scale).round(1).tolist()
        if len(pts) >= 3:
            polygons.append(pts)
    rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
    rgba[mask > 0] = (212, 182, 6, 165)
    rgba[cv2.Canny(mask, 80, 160) > 0] = (238, 211, 34, 240)
    ok, encoded = cv2.imencode(".png", rgba)
    uri = f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}" if ok else None
    return coverage, polygons, uri


@dataclass
class PoseEstimate:
    valid: bool
    confidence: float
    keypoints_3d: np.ndarray | None  # shape (70, 3)
    keypoints_2d: dict[str, list[float]]
    mesh_coverage: float = 0.0
    mesh_polygons: list[list[list[float]]] | None = None
    mesh_mask_uri: str | None = None
    raw_pose: dict | None = None


class MockPoseEstimator:
    """Deterministic single-frame pose estimator derived strictly from pixel evidence."""

    def estimate(self, frame: np.ndarray, detections: FrameDetections) -> PoseEstimate:
        if detections.batter is None:
            return PoseEstimate(valid=False, confidence=0.0, keypoints_3d=None, keypoints_2d={})

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in detections.batter.bbox_xyxy]
        bw = max(x2 - x1, 8.0)
        bh = max(y2 - y1, 16.0)

        # Locate helmet/head visor marker inside upper third of batter box for authentic head-sway evidence
        crop_head = frame[max(0, int(y1)) : min(h, int(y1 + 0.35 * bh)), max(0, int(x1)) : min(w, int(x2))]
        head_x, head_y = 0.5 * (x1 + x2), y1 + 0.12 * bh
        if crop_head.size:
            hsv_h = cv2.cvtColor(crop_head, cv2.COLOR_BGR2HSV)
            visor = cv2.inRange(hsv_h, np.array([20, 110, 150]), np.array([45, 255, 255]))
            vys, vxs = np.nonzero(visor)
            if len(vxs) >= 4:
                head_x = x1 + float(np.mean(vxs))
                head_y = y1 + float(np.mean(vys))

        # Locate lower pad stance spread from bright white pixels in lower third
        crop_feet = frame[max(0, int(y1 + 0.65 * bh)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))]
        l_ankle_x, r_ankle_x = x1 + 0.25 * bw, x1 + 0.75 * bw
        if crop_feet.size:
            gray_f = cv2.cvtColor(crop_feet, cv2.COLOR_BGR2GRAY)
            _, fxs = np.nonzero(gray_f > 225)
            if len(fxs) >= 6:
                l_ankle_x = x1 + float(np.percentile(fxs, 15))
                r_ankle_x = x1 + float(np.percentile(fxs, 85))

        shoulder_y = y1 + 0.26 * bh
        hip_y = y1 + 0.55 * bh
        knee_y = y1 + 0.77 * bh
        ankle_y = y2 - 0.03 * bh

        cx = 0.5 * (x1 + x2)
        shoulder_cx = 0.4 * cx + 0.6 * head_x

        # Wrist position anchored to bat handle endpoint if bat is detected
        if detections.bat is not None and detections.bat.endpoints is not None:
            p0, p1 = detections.bat.endpoints
            # Pick endpoint closer to shoulders as hands/wrists
            d0 = math.hypot(p0[0] - shoulder_cx, p0[1] - shoulder_y)
            d1 = math.hypot(p1[0] - shoulder_cx, p1[1] - shoulder_y)
            handle = p0 if d0 <= d1 else p1
            wrist_l = (handle[0] - 2.0, handle[1])
            wrist_r = (handle[0] + 2.0, handle[1])
        else:
            wrist_l = (shoulder_cx - 0.16 * bw, shoulder_y + 0.22 * bh)
            wrist_r = (shoulder_cx + 0.18 * bw, shoulder_y + 0.22 * bh)

        kpts_2d = {
            "head": [round(head_x, 1), round(head_y, 1)],
            "l_shoulder": [round(shoulder_cx - 0.18 * bw, 1), round(shoulder_y, 1)],
            "r_shoulder": [round(shoulder_cx + 0.18 * bw, 1), round(shoulder_y, 1)],
            "l_elbow": [round(0.5 * (shoulder_cx - 0.18 * bw + wrist_l[0]), 1), round(0.5 * (shoulder_y + wrist_l[1]) + 4.0, 1)],
            "r_elbow": [round(0.5 * (shoulder_cx + 0.18 * bw + wrist_r[0]), 1), round(0.5 * (shoulder_y + wrist_r[1]) + 4.0, 1)],
            "l_wrist": [round(wrist_l[0], 1), round(wrist_l[1], 1)],
            "r_wrist": [round(wrist_r[0], 1), round(wrist_r[1], 1)],
            "l_hip": [round(cx - 0.14 * bw, 1), round(hip_y, 1)],
            "r_hip": [round(cx + 0.14 * bw, 1), round(hip_y, 1)],
            "l_knee": [round(0.5 * (cx - 0.14 * bw + l_ankle_x), 1), round(knee_y, 1)],
            "r_knee": [round(0.5 * (cx + 0.14 * bw + r_ankle_x), 1), round(knee_y, 1)],
            "l_ankle": [round(l_ankle_x, 1), round(ankle_y, 1)],
            "r_ankle": [round(r_ankle_x, 1), round(ankle_y, 1)],
        }

        joints_3d = np.zeros((70, 3), dtype=np.float32)
        torso_px = max(hip_y - shoulder_y, 12.0)
        for name, jidx in JOINT_NAME_MAP:
            px, py = kpts_2d[name]
            # Depth cue encoded subtly from shoulder/wrist offset so 3D angles remain non-degenerate
            z_val = 0.08 * ((px - cx) / torso_px)
            if "wrist" in name and detections.bat is not None and detections.bat.angle_rad is not None:
                z_val += 0.25 * math.sin(detections.bat.angle_rad)
            joints_3d[jidx] = [(px - cx) / torso_px, (py - hip_y) / torso_px, z_val]

        coverage = float((bw * bh) / max(w * h, 1)) * 0.45
        poly = [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)], [round(x1, 1), round(y2, 1)]]
        return PoseEstimate(
            valid=True,
            confidence=detections.batter.score,
            keypoints_3d=joints_3d,
            keypoints_2d=kpts_2d,
            mesh_coverage=round(coverage, 5),
            mesh_polygons=[poly],
        )


class Sam3DBodyAdapter:
    """Frozen Meta SAM 3D Body wrapper using a verified CUDA body-only loader."""

    @cached_property
    def estimator(self):
        vendor_root = Path(__file__).resolve().parent.parent / ".vendor"
        if vendor_root.is_dir():
            for candidate in sorted(vendor_root.glob("sam-3d-body*")):
                if (candidate / "sam_3d_body").is_dir() and str(candidate) not in sys.path:
                    sys.path.insert(0, str(candidate))
        try:
            import torch
            from sam_3d_body import SAM3DBodyEstimator
            from sam_3d_body.models.meta_arch import SAM3DBody
            from sam_3d_body.utils.checkpoint import load_state_dict
            from sam_3d_body.utils.config import get_config
        except (ImportError, OSError, RuntimeError) as error:
            raise ValueError(
                f"Install Meta SAM 3D Body before using --backend real: {error}"
            ) from error
        if not torch.cuda.is_available():
            raise ValueError("SAM 3D Body requires a CUDA-enabled PyTorch runtime")
        directory = _snapshot(SAM_REPO, SAM_REVISION, SAM_FILES)
        for name in SAM_FILES:
            if not (directory / name).is_file():
                raise ValueError(f"Missing SAM 3D Body snapshot file {name}")
        config = get_config(str(directory / "model_config.yaml"))
        config.defrost()
        config.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(directory / "assets/mhr_model.pt")
        config.freeze()
        model = SAM3DBody(config)
        model.head_pose_hand = None
        model.decoder_hand = None
        gc.collect()
        checkpoint = torch.load(str(directory / "model.ckpt"), map_location="cpu", weights_only=False, mmap=True)
        load_state_dict(model, checkpoint.get("state_dict", checkpoint), strict=False)
        del checkpoint
        gc.collect()
        model.eval().requires_grad_(False).to("cuda")
        return SAM3DBodyEstimator(model, config)

    def estimate(
        self,
        frame: np.ndarray,
        detections: FrameDetections,
        *,
        collect_silhouette: bool = False,
    ) -> PoseEstimate:
        import torch

        if detections.batter is None:
            return PoseEstimate(valid=False, confidence=0.0, keypoints_3d=None, keypoints_2d={})
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = detections.batter.bbox_xyxy.reshape(1, 4)
        with torch.inference_mode():
            predictions = self.estimator.process_one_image(rgb, bboxes=boxes, inference_type="body")
        if not predictions:
            return PoseEstimate(valid=False, confidence=0.0, keypoints_3d=None, keypoints_2d={})
        pose = predictions[0]
        k3d = np.asarray(pose["pred_keypoints_3d"], dtype=np.float32)
        if not np.isfinite(k3d).all():
            return PoseEstimate(valid=False, confidence=0.0, keypoints_3d=None, keypoints_2d={})

        kpts_2d: dict[str, list[float]] = {}
        k2d = pose.get("pred_keypoints_2d")
        if k2d is not None and np.isfinite(k2d).all():
            for name, jidx in JOINT_NAME_MAP:
                kpts_2d[name] = [round(float(k2d[jidx, 0]), 1), round(float(k2d[jidx, 1]), 1)]

        cov, polys, uri = 0.0, None, None
        if collect_silhouette:
            try:
                cov, polys, uri = mesh_silhouette(frame.shape, pose, self.estimator.faces)
            except ValueError:
                pass
        return PoseEstimate(
            valid=True,
            confidence=detections.batter.score,
            keypoints_3d=k3d,
            keypoints_2d=kpts_2d,
            mesh_coverage=round(cov, 5),
            mesh_polygons=polys,
            mesh_mask_uri=uri,
            raw_pose=pose,
        )


class CausalBiomechanicsTracker:
    """Computes strictly causal cricket biomechanical features from sequential 3D poses.

    Uses backward differences ONLY (`(x(t) - x(t - dt)) / dt`) and causal stance baselines
    anchored to the first valid pose—never future frames.
    """

    def __init__(self) -> None:
        self._stance_head_rel: np.ndarray | None = None
        self._prev_t: float | None = None
        self._prev_angles: np.ndarray | None = None
        self._prev_wrists: np.ndarray | None = None

    def update(self, timestamp_ms: float, pose: PoseEstimate) -> tuple[np.ndarray, float, dict]:
        vec = np.zeros(BIOMECH_FEATURE_DIM, dtype=np.float32)
        if not pose.valid or pose.keypoints_3d is None:
            return vec, 0.0, {"valid": False}

        j = pose.keypoints_3d
        shoulder_mid = 0.5 * (j[SHOULDERS[0]] + j[SHOULDERS[1]])
        hip_mid = 0.5 * (j[HIPS[0]] + j[HIPS[1]])
        torso_len = float(np.linalg.norm(shoulder_mid - hip_mid))
        if not math.isfinite(torso_len) or torso_len < 1e-5:
            return vec, 0.0, {"valid": False}

        l_elbow = angle_rad(j[SHOULDERS[0]], j[ELBOWS[0]], j[WRISTS[0]])
        r_elbow = angle_rad(j[SHOULDERS[1]], j[ELBOWS[1]], j[WRISTS[1]])
        l_knee = angle_rad(j[HIPS[0]], j[KNEES[0]], j[ANKLES[0]])
        r_knee = angle_rad(j[HIPS[1]], j[KNEES[1]], j[ANKLES[1]])
        angles = np.array([l_elbow, r_elbow, l_knee, r_knee], dtype=np.float32)

        head_rel = (j[HEAD] - hip_mid) / torso_len
        if self._stance_head_rel is None:
            self._stance_head_rel = head_rel.copy()
        head_disp = head_rel - self._stance_head_rel
        head_disp_norm = float(np.linalg.norm(head_disp))

        shoulder_vec = j[SHOULDERS[1]] - j[SHOULDERS[0]]
        hip_vec = j[HIPS[1]] - j[HIPS[0]]
        shoulder_hip_sep = vector_cosine(shoulder_vec, hip_vec)
        shoulder_yaw = float(math.atan2(shoulder_vec[2], max(abs(shoulder_vec[0]), 1e-4)))

        wrists_rel = np.stack([(j[WRISTS[0]] - shoulder_mid) / torso_len, (j[WRISTS[1]] - shoulder_mid) / torso_len])

        ankle_mid = 0.5 * (j[ANKLES[0]] + j[ANKLES[1]])
        stride_span = float(np.linalg.norm(j[ANKLES[1]] - j[ANKLES[0]]) / torso_len)
        balance_offset = float((hip_mid[0] - ankle_mid[0]) / torso_len)

        omega = np.zeros(4, dtype=np.float32)
        wrist_speeds = np.zeros(2, dtype=np.float32)
        if self._prev_t is not None and self._prev_angles is not None and self._prev_wrists is not None:
            dt = max((timestamp_ms - self._prev_t) / 1000.0, 1e-3)
            omega = np.clip((angles - self._prev_angles) / dt, -30.0, 30.0)
            wrist_speeds = np.clip(np.linalg.norm((wrists_rel - self._prev_wrists) / dt, axis=1), 0.0, 30.0)

        self._prev_t = timestamp_ms
        self._prev_angles = angles.copy()
        self._prev_wrists = wrists_rel.copy()

        vec[:] = np.r_[
            angles,                          # 4: l_elbow, r_elbow, l_knee, r_knee (rad)
            omega,                           # 4: causal angular velocities (rad/s)
            head_disp,                       # 3: head displacement xyz (torso units)
            head_disp_norm,                  # 1: scalar head stability proxy
            shoulder_hip_sep,                # 1: torso coil / separation cosine
            shoulder_yaw,                    # 1: shoulder rotation proxy
            wrists_rel.ravel(),              # 6: torso-relative left & right wrist xyz
            wrist_speeds,                    # 2: causal left & right wrist speeds
            stride_span,                     # 1: footwork stride width proxy
            balance_offset,                  # 1: CoM balance offset relative to base
        ].astype(np.float32)

        telemetry = {
            "valid": True,
            "confidence": round(pose.confidence, 3),
            "keypoints_2d": pose.keypoints_2d,
            "mesh_coverage_ratio": pose.mesh_coverage,
            "mesh_polygons": pose.mesh_polygons or [],
            "mesh_silhouette_mask_png": pose.mesh_mask_uri,
            "l_elbow_deg": round(math.degrees(l_elbow), 1),
            "r_elbow_deg": round(math.degrees(r_elbow), 1),
            "l_knee_deg": round(math.degrees(l_knee), 1),
            "r_knee_deg": round(math.degrees(r_knee), 1),
            "head_displacement": round(head_disp_norm, 3),
            "shoulder_hip_cos": round(shoulder_hip_sep, 3),
            "stride_span": round(stride_span, 3),
            "balance_offset": round(balance_offset, 3),
            "wrist_speed_l": round(float(wrist_speeds[0]), 3),
            "wrist_speed_r": round(float(wrist_speeds[1]), 3),
        }
        return vec, float(np.clip(pose.confidence, 0.0, 1.0)), telemetry
