"""Pluggable batter, cricket bat, and cricket ball detectors (mock + real adapters)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class ObjectDetection:
    label: str  # "batter" | "bat" | "ball" | "other_person"
    bbox_xyxy: np.ndarray  # shape (4,), float32
    score: float
    center_xy: tuple[float, float]
    angle_rad: float | None = None
    endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None


@dataclass(frozen=True)
class FrameDetections:
    batter: ObjectDetection | None
    bat: ObjectDetection | None
    ball: ObjectDetection | None
    other_people: tuple[ObjectDetection, ...] = ()


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-6)


class PersonDetector:
    """Lightweight CPU SSDLite320 MobileNetV3 person detector (preserves GPU for SAM 3D Body)."""

    def __init__(self) -> None:
        try:
            import torch
            from torchvision.models.detection import (
                SSDLite320_MobileNet_V3_Large_Weights,
                ssdlite320_mobilenet_v3_large,
            )

            torch.set_num_threads(min(4, torch.get_num_threads()))
            weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
            self.detector = ssdlite320_mobilenet_v3_large(weights=weights, progress=False)
        except (ImportError, RuntimeError, OSError) as error:
            raise ValueError(f"Could not load TorchVision person detector: {error}") from error
        self.detector.eval().requires_grad_(False)
        self.torch = torch

    def detect_people(self, frame: np.ndarray, min_score: float = 0.30) -> list[ObjectDetection]:
        h, w = frame.shape[:2]
        scale = min(1.0, 960.0 / max(h, w))
        resized = (
            cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame
        )
        tensor = self.torch.from_numpy(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        with self.torch.inference_mode():
            output = self.detector([tensor])[0]
        min_height = float(np.clip(round(h * 0.08), 10, 32))
        people: list[ObjectDetection] = []
        for box, label, score in zip(
            output["boxes"].numpy(),
            output["labels"].numpy(),
            output["scores"].numpy(),
            strict=True,
        ):
            scaled = (box / scale if scale < 1.0 else box).astype(np.float32)
            if int(label) == 1 and float(score) >= min_score and (scaled[3] - scaled[1]) >= min_height:
                cx = 0.5 * float(scaled[0] + scaled[2])
                cy = 0.5 * float(scaled[1] + scaled[3])
                people.append(ObjectDetection("batter", scaled, float(score), (cx, cy)))
        people.sort(key=lambda item: item.score * float((item.bbox_xyxy[3] - item.bbox_xyxy[1])), reverse=True)
        return people


class MockCricketDetector:
    """Strictly single-frame pixel detector for synthetic & deterministic mock testing.

    Never reads labels or future frames. Segments batter silhouette, golden-ochre bat blade,
    and crimson cricket ball directly from BGR/HSV image evidence.
    """

    def detect(self, frame: np.ndarray, previous_batter_box: np.ndarray | None = None) -> FrameDetections:
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 1. Ball detection: vivid crimson red circular contour
        red_mask_1 = cv2.inRange(hsv, np.array([0, 145, 120]), np.array([10, 255, 255]))
        red_mask_2 = cv2.inRange(hsv, np.array([170, 145, 120]), np.array([180, 255, 255]))
        ball_mask = cv2.bitwise_or(red_mask_1, red_mask_2)
        ball_det = self._contour_to_ball(ball_mask)

        # 2. Bat detection: warm golden-ochre elongated blade
        bat_mask = cv2.inRange(hsv, np.array([15, 140, 150]), np.array([34, 255, 255]))
        bat_det = self._contour_to_bat(bat_mask)

        # 3. Batter detection: navy jersey + bright white pads below sky horizon
        navy_mask = cv2.inRange(hsv, np.array([95, 70, 40]), np.array([135, 255, 175]))
        pads_mask = cv2.inRange(hsv, np.array([0, 0, 225]), np.array([180, 35, 255]))
        # Mask out top sky band and thin crease line
        sky_cut = int(h * 0.25)
        navy_mask[:sky_cut, :] = 0
        pads_mask[:sky_cut, :] = 0
        # Keep pads inside active batter region around navy torso or image center
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        body_mask = cv2.morphologyEx(cv2.bitwise_or(navy_mask, pads_mask), cv2.MORPH_CLOSE, kernel)
        batter_det = self._mask_to_batter(body_mask, navy_mask, previous_batter_box, h, w)

        return FrameDetections(batter=batter_det, bat=bat_det, ball=ball_det)

    def _contour_to_ball(self, mask: np.ndarray) -> ObjectDetection | None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = 0.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 6.0 or area > 900.0:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            circularity = area / max(math.pi * radius * radius, 1.0)
            score = min(0.99, 0.5 + 0.5 * circularity)
            if score > best_score:
                best_score = score
                r = max(radius, 3.0)
                box = np.array([cx - r, cy - r, cx + r, cy + r], dtype=np.float32)
                best = ObjectDetection("ball", box, float(score), (float(cx), float(cy)))
        return best

    def _contour_to_bat(self, mask: np.ndarray) -> ObjectDetection | None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < 20.0:
            return None
        x, y, bw, bh = cv2.boundingRect(contour)
        box = np.array([x, y, x + bw, y + bh], dtype=np.float32)
        pts = contour.reshape(-1, 2).astype(np.float64)
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T) if len(centered) >= 3 else np.eye(2)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        # Orient principal axis consistently downward/rightward for deterministic angle
        if principal[1] < 0:
            principal = -principal
        proj = centered @ principal
        p_min = mean + principal * float(proj.min())
        p_max = mean + principal * float(proj.max())
        angle = float(math.atan2(principal[1], principal[0]))
        score = float(min(0.98, 0.55 + min(area / 600.0, 0.43)))
        return ObjectDetection(
            "bat",
            box,
            score,
            (float(mean[0]), float(mean[1])),
            angle_rad=angle,
            endpoints=((float(p_min[0]), float(p_min[1])), (float(p_max[0]), float(p_max[1]))),
        )

    def _mask_to_batter(
        self,
        body_mask: np.ndarray,
        navy_mask: np.ndarray,
        previous_box: np.ndarray | None,
        h: int,
        w: int,
    ) -> ObjectDetection | None:
        # Anchor around navy torso/helmet so crease lines don't pull the bounding box wide
        ys, xs = np.nonzero(navy_mask)
        if len(xs) < 12:
            ys, xs = np.nonzero(body_mask)
            if len(xs) < 20:
                return None
            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        else:
            cx_n = float(np.median(xs))
            half_span = max(36.0, 0.22 * w)
            local = body_mask.copy()
            local[:, : max(0, int(cx_n - half_span))] = 0
            local[:, min(w, int(cx_n + half_span)) :] = 0
            bys, bxs = np.nonzero(local)
            if len(bxs) < 16:
                bys, bxs = ys, xs
            x1 = max(0.0, float(bxs.min()) - 6.0)
            y1 = max(0.0, float(bys.min()) - 6.0)
            x2 = min(float(w), float(bxs.max()) + 6.0)
            y2 = min(float(h), float(bys.max()) + 6.0)

        box = np.array([x1, y1, x2, y2], dtype=np.float32)
        score = 0.92
        if previous_box is not None:
            iou = _box_iou(box, previous_box)
            score = float(0.75 + 0.22 * min(1.0, iou + 0.3))
        return ObjectDetection("batter", box, score, (0.5 * (x1 + x2), 0.5 * (y1 + y2)))


class RealCricketDetector:
    """Real-video cricket detector using SSDLite320 for people and optional YOLO weights for bat/ball."""

    def __init__(
        self,
        yolo_weights: str | Path | Sequence[str | Path] | None = None,
        *,
        yolo_conf: float = 0.12,
    ) -> None:
        self.yolo_models: list[Any] = []
        self.yolo_model: Any = None
        self.yolo_conf = float(yolo_conf)
        weight_paths: list[Path] = []
        if yolo_weights is not None:
            if isinstance(yolo_weights, (str, Path)):
                raw_items = [item.strip() for item in str(yolo_weights).split(",") if item.strip()]
            else:
                raw_items = [str(item).strip() for item in yolo_weights if str(item).strip()]
            for item in raw_items:
                weight_path = Path(item)
                if not weight_path.is_file():
                    raise FileNotFoundError(f"YOLO cricket weights not found: {weight_path}")
                weight_paths.append(weight_path)
        self.yolo_weights = ",".join(str(p) for p in weight_paths) if weight_paths else None
        self.person_detector = PersonDetector()
        if weight_paths:
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise ValueError(
                    "Install `ultralytics` to run custom YOLO bat/ball detection weights"
                ) from error
            self.yolo_models = [YOLO(str(p)) for p in weight_paths]
            self.yolo_model = self.yolo_models[0]

    @staticmethod
    def _obb_axis(corners: np.ndarray, fallback_xyxy: np.ndarray) -> tuple[float, tuple[tuple[float, float], tuple[float, float]]]:
        if corners.shape != (4, 2):
            angle = float(math.atan2(fallback_xyxy[3] - fallback_xyxy[1], fallback_xyxy[2] - fallback_xyxy[0]))
            return angle, (
                (float(fallback_xyxy[0]), float(fallback_xyxy[1])),
                (float(fallback_xyxy[2]), float(fallback_xyxy[3])),
            )
        e01 = float(np.linalg.norm(corners[1] - corners[0]))
        e12 = float(np.linalg.norm(corners[2] - corners[1]))
        if e01 >= e12:
            # Edges 0-1 and 2-3 are the long sides -> midpoints of 3-0 and 1-2 form the bat axis.
            p_start = 0.5 * (corners[0] + corners[3])
            p_end = 0.5 * (corners[1] + corners[2])
        else:
            p_start = 0.5 * (corners[0] + corners[1])
            p_end = 0.5 * (corners[2] + corners[3])
        if float(p_end[1]) < float(p_start[1]):
            p_start, p_end = p_end, p_start
        angle = float(math.atan2(p_end[1] - p_start[1], p_end[0] - p_start[0]))
        return angle, (
            (float(p_start[0]), float(p_start[1])),
            (float(p_end[0]), float(p_end[1])),
        )

    @staticmethod
    def _select_batter(
        people: Sequence[ObjectDetection],
        bat: ObjectDetection | None,
        previous: np.ndarray | None,
    ) -> ObjectDetection | None:
        """Associate either bat endpoint with the player's reach, then prefer track continuity."""
        if not people:
            return None
        if bat is None and previous is None:
            # Without a bat or a track, a large foreground bowler is ambiguous.
            return people[0] if len(people) == 1 else None

        def evidence(person: ObjectDetection) -> tuple[float, float]:
            x1, y1, x2, y2 = person.bbox_xyxy
            height = max(float(y2 - y1), 1.0)
            overlap = _box_iou(person.bbox_xyxy, previous) if previous is not None else 0.0
            proximity = 0.0
            if bat is not None:
                # Hands are usually around the torso. Normalizing by height handles zoom.
                distance = min(
                    math.hypot(max(x1 - x, x - x2, 0), y - (y1 + 0.45 * height)) / height
                    for x, y in (bat.endpoints or (bat.center_xy,))
                )
                proximity = max(0.0, 1 - distance / 0.6)
            return proximity, overlap

        ranked = [(p, *evidence(p)) for p in people]
        best, reach, overlap = max(ranked, key=lambda r: r[1] + 0.65 * r[2] + 0.1 * r[0].score)
        # Mask an unsupported jump instead of substituting an unrelated player.
        return best if reach > 0 or overlap >= 0.1 else None

    def detect(self, frame: np.ndarray, previous_batter_box: np.ndarray | None = None) -> FrameDetections:
        people = self.person_detector.detect_people(frame)
        bat_det: ObjectDetection | None = None
        ball_det: ObjectDetection | None = None

        for model in self.yolo_models:
            preds = model.predict(frame, verbose=False, conf=self.yolo_conf)
            if not preds:
                continue
            pred = preds[0]
            names = pred.names
            if getattr(pred, "boxes", None) is not None and len(pred.boxes) > 0:
                for box_obj in pred.boxes:
                    cls_name = str(names[int(box_obj.cls[0])]).lower()
                    xyxy = box_obj.xyxy[0].cpu().numpy().astype(np.float32)
                    conf = float(box_obj.conf[0])
                    cx, cy = 0.5 * float(xyxy[0] + xyxy[2]), 0.5 * float(xyxy[1] + xyxy[3])
                    if "bat" in cls_name and (bat_det is None or conf > bat_det.score):
                        angle = float(math.atan2(xyxy[3] - xyxy[1], xyxy[2] - xyxy[0]))
                        bat_det = ObjectDetection(
                            "bat",
                            xyxy,
                            conf,
                            (cx, cy),
                            angle_rad=angle,
                            endpoints=((float(xyxy[0]), float(xyxy[1])), (float(xyxy[2]), float(xyxy[3]))),
                        )
                    elif "ball" in cls_name and (ball_det is None or conf > ball_det.score):
                        ball_det = ObjectDetection("ball", xyxy, conf, (cx, cy))

            if getattr(pred, "obb", None) is not None and len(pred.obb) > 0:
                obb = pred.obb
                for idx in range(len(obb)):
                    cls_name = str(names[int(obb.cls[idx])]).lower()
                    xyxy = obb.xyxy[idx].cpu().numpy().astype(np.float32)
                    conf = float(obb.conf[idx])
                    cx, cy = 0.5 * float(xyxy[0] + xyxy[2]), 0.5 * float(xyxy[1] + xyxy[3])
                    if "bat" in cls_name and (bat_det is None or conf > bat_det.score):
                        corners = obb.xyxyxyxy[idx].cpu().numpy().astype(np.float32)
                        angle, endpoints = self._obb_axis(corners, xyxy)
                        bat_det = ObjectDetection(
                            "bat",
                            xyxy,
                            conf,
                            (cx, cy),
                            angle_rad=angle,
                            endpoints=endpoints,
                        )
                    elif "ball" in cls_name and (ball_det is None or conf > ball_det.score):
                        ball_det = ObjectDetection("ball", xyxy, conf, (cx, cy))

        batter = self._select_batter(people, bat_det, previous_batter_box)
        if batter is None and bat_det is not None and bat_det.score >= 0.30:
            # A distant striker can disappear when the whole broadcast is
            # downsampled to 320px. Retry on this frame only, in bat coordinates.
            h, w = frame.shape[:2]
            cx, cy = map(round, bat_det.center_xy)
            box = bat_det.bbox_xyxy
            radius = round(max(0.22 * h, 3 * max(box[2] - box[0], box[3] - box[1])))
            x, y = max(0, cx - radius), max(0, cy - radius)
            crop = frame[y:cy + radius, x:cx + radius]
            if crop.size and crop.shape != frame.shape:
                candidates = [
                    ObjectDetection(
                        "batter", p.bbox_xyxy + np.array([x, y, x, y], dtype=np.float32),
                        p.score, (x + p.center_xy[0], y + p.center_xy[1]),
                    )
                    for p in self.person_detector.detect_people(crop)
                ]
                batter = self._select_batter(candidates, bat_det, previous_batter_box)
        others = [
            ObjectDetection("other_person", person.bbox_xyxy, person.score, person.center_xy)
            for person in people if person is not batter
        ]
        return FrameDetections(
            batter=batter,
            bat=bat_det,
            ball=ball_det,
            other_people=tuple(others),
        )
