"""Strictly causal single-direction tracking for batter, cricket bat, and ball."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .detection import FrameDetections, ObjectDetection


BAT_FEATURE_DIM = 8
BALL_FEATURE_DIM = 9


@dataclass
class TrackStep:
    """One causal tracking observation for a single object (bat or ball)."""

    state: str  # "detected" | "occluded" | "lost"
    confidence: float
    center_norm: tuple[float, float] | None
    velocity_norm: tuple[float, float] | None
    speed_norm: float | None
    angle_rad: float | None = None
    angular_velocity: float | None = None
    bounce_detected: bool = False
    ttc_proxy_ms: float | None = None
    detection: ObjectDetection | None = None


class CausalCricketTracker:
    """Processes frames sequentially (t = 0, 1, ...) with zero future lookahead.

    Never fills gaps using future detections and never silently treats missing
    observations as meaningful zeros; every output carries an explicit state and mask.
    """

    def __init__(self, width: int, height: int) -> None:
        self.width = max(int(width), 1)
        self.height = max(int(height), 1)
        self.last_batter_box: np.ndarray | None = None

        self._prev_bat_t: float | None = None
        self._prev_bat_xy: np.ndarray | None = None
        self._prev_bat_angle: float | None = None
        self._bat_misses = 0

        self._prev_ball_t: float | None = None
        self._prev_ball_xy: np.ndarray | None = None
        self._prev_ball_vel: np.ndarray | None = None
        self._ball_misses = 0
        self._bounced = False

    def _norm_xy(self, xy: tuple[float, float]) -> np.ndarray:
        return np.array([xy[0] / self.width, xy[1] / self.height], dtype=np.float32)

    def update(
        self,
        timestamp_ms: float,
        detections: FrameDetections,
    ) -> tuple[np.ndarray, float, np.ndarray, float, dict]:
        """Update batter, bat, and ball causal states at timestamp_ms.

        Returns:
            bat_vec (BAT_FEATURE_DIM,), bat_mask (0..1),
            ball_vec (BALL_FEATURE_DIM,), ball_mask (0..1),
            telemetry_step dict.
        """
        if detections.batter is not None:
            self.last_batter_box = detections.batter.bbox_xyxy.copy()

        bat_step = self._update_bat(timestamp_ms, detections.bat)
        ball_step = self._update_ball(timestamp_ms, detections.ball, bat_step)

        bat_vec = np.zeros(BAT_FEATURE_DIM, dtype=np.float32)
        bat_mask = 0.0
        if bat_step.state == "detected" and bat_step.center_norm is not None:
            bx, by = bat_step.center_norm
            vx, vy = bat_step.velocity_norm or (0.0, 0.0)
            angle = bat_step.angle_rad or 0.0
            omega = bat_step.angular_velocity or 0.0
            bat_vec[:] = [
                bx,
                by,
                vx,
                vy,
                math.sin(angle),
                math.cos(angle),
                float(np.clip(omega, -25.0, 25.0)),
                bat_step.confidence,
            ]
            bat_mask = float(np.clip(bat_step.confidence, 0.0, 1.0))

        ball_vec = np.zeros(BALL_FEATURE_DIM, dtype=np.float32)
        ball_mask = 0.0
        if ball_step.state == "detected" and ball_step.center_norm is not None:
            bx, by = ball_step.center_norm
            vx, vy = ball_step.velocity_norm or (0.0, 0.0)
            speed = ball_step.speed_norm or 0.0
            # Proximity to batter/bat (normalized Euclidean distance)
            prox = 1.0
            if bat_step.center_norm is not None:
                prox = float(math.hypot(bx - bat_step.center_norm[0], by - bat_step.center_norm[1]))
            elif self.last_batter_box is not None:
                bcx = 0.5 * float(self.last_batter_box[0] + self.last_batter_box[2]) / self.width
                bcy = 0.5 * float(self.last_batter_box[1] + self.last_batter_box[3]) / self.height
                prox = float(math.hypot(bx - bcx, by - bcy))
            ttc_sec = (
                float(np.clip(ball_step.ttc_proxy_ms / 1000.0, 0.0, 2.0))
                if ball_step.ttc_proxy_ms is not None
                else 2.0
            )
            ball_vec[:] = [
                bx,
                by,
                float(np.clip(vx, -10.0, 10.0)),
                float(np.clip(vy, -10.0, 10.0)),
                float(np.clip(speed, 0.0, 15.0)),
                float(np.clip(prox, 0.0, 2.0)),
                1.0 if ball_step.bounce_detected else 0.0,
                ttc_sec,
                ball_step.confidence,
            ]
            ball_mask = float(np.clip(ball_step.confidence, 0.0, 1.0))

        telemetry = {
            "bat": {
                "state": bat_step.state,
                "confidence": round(bat_step.confidence, 3),
                "bbox_xyxy": [round(float(v), 1) for v in bat_step.detection.bbox_xyxy]
                if bat_step.detection is not None
                else None,
                "center_px": [round(float(v), 1) for v in bat_step.detection.center_xy]
                if bat_step.detection is not None
                else None,
                "endpoints_px": [
                    [round(float(p[0]), 1), round(float(p[1]), 1)] for p in bat_step.detection.endpoints
                ]
                if bat_step.detection is not None and bat_step.detection.endpoints is not None
                else None,
                "angle_deg": round(math.degrees(bat_step.angle_rad), 1)
                if bat_step.angle_rad is not None
                else None,
                "angular_velocity_rad_s": round(bat_step.angular_velocity, 3)
                if bat_step.angular_velocity is not None
                else None,
            },
            "ball": {
                "state": ball_step.state,
                "confidence": round(ball_step.confidence, 3),
                "bbox_xyxy": [round(float(v), 1) for v in ball_step.detection.bbox_xyxy]
                if ball_step.detection is not None
                else None,
                "center_px": [round(float(v), 1) for v in ball_step.detection.center_xy]
                if ball_step.detection is not None
                else None,
                "speed_norm_s": round(ball_step.speed_norm, 3) if ball_step.speed_norm is not None else None,
                "bounce_detected": ball_step.bounce_detected,
                "ttc_proxy_ms": round(ball_step.ttc_proxy_ms, 1) if ball_step.ttc_proxy_ms is not None else None,
            },
        }
        return bat_vec, bat_mask, ball_vec, ball_mask, telemetry

    def _update_bat(self, timestamp_ms: float, det: ObjectDetection | None) -> TrackStep:
        if det is None:
            self._bat_misses += 1
            state = "occluded" if self._bat_misses <= 3 and self._prev_bat_xy is not None else "lost"
            return TrackStep(state=state, confidence=0.0, center_norm=None, velocity_norm=None, speed_norm=None)

        xy = self._norm_xy(det.center_xy)
        angle = det.angle_rad if det.angle_rad is not None else 0.0
        vel = (0.0, 0.0)
        speed = 0.0
        omega = 0.0

        if self._prev_bat_t is not None and self._prev_bat_xy is not None:
            dt = max((timestamp_ms - self._prev_bat_t) / 1000.0, 1e-3)
            dv = (xy - self._prev_bat_xy) / dt
            vel = (float(dv[0]), float(dv[1]))
            speed = float(np.linalg.norm(dv))
            if self._prev_bat_angle is not None:
                da = math.atan2(math.sin(angle - self._prev_bat_angle), math.cos(angle - self._prev_bat_angle))
                omega = float(da / dt)

        self._prev_bat_t = timestamp_ms
        self._prev_bat_xy = xy
        self._prev_bat_angle = angle
        self._bat_misses = 0
        return TrackStep(
            state="detected",
            confidence=det.score,
            center_norm=(float(xy[0]), float(xy[1])),
            velocity_norm=vel,
            speed_norm=speed,
            angle_rad=angle,
            angular_velocity=omega,
            detection=det,
        )

    def _update_ball(
        self,
        timestamp_ms: float,
        det: ObjectDetection | None,
        bat_step: TrackStep,
    ) -> TrackStep:
        if det is None:
            self._ball_misses += 1
            state = "occluded" if self._ball_misses <= 3 and self._prev_ball_xy is not None else "lost"
            return TrackStep(
                state=state,
                confidence=0.0,
                center_norm=None,
                velocity_norm=None,
                speed_norm=None,
                bounce_detected=self._bounced,
            )

        xy = self._norm_xy(det.center_xy)
        vel = np.zeros(2, dtype=np.float32)
        speed = 0.0
        ttc_ms: float | None = None

        if self._prev_ball_t is not None and self._prev_ball_xy is not None:
            dt = max((timestamp_ms - self._prev_ball_t) / 1000.0, 1e-3)
            vel = (xy - self._prev_ball_xy) / dt
            speed = float(np.linalg.norm(vel))
            # Causal bounce heuristic: downward vy (> 0.15) transitions to upward vy (< -0.05)
            if self._prev_ball_vel is not None and self._prev_ball_vel[1] > 0.12 and vel[1] < -0.04:
                self._bounced = True

            # Causal time-to-contact proxy based on closing rate toward bat or batter center
            target_xy = None
            if bat_step.center_norm is not None:
                target_xy = np.array(bat_step.center_norm, dtype=np.float32)
            elif self.last_batter_box is not None:
                target_xy = np.array(
                    [
                        0.5 * float(self.last_batter_box[0] + self.last_batter_box[2]) / self.width,
                        0.5 * float(self.last_batter_box[1] + self.last_batter_box[3]) / self.height,
                    ],
                    dtype=np.float32,
                )
            if target_xy is not None and speed > 1e-3:
                to_target = target_xy - xy
                dist = float(np.linalg.norm(to_target))
                if dist > 1e-4:
                    closing = float(np.dot(vel, to_target / dist))
                    if closing > 0.05:
                        ttc_ms = float(np.clip((dist / closing) * 1000.0, 0.0, 2000.0))

        self._prev_ball_t = timestamp_ms
        self._prev_ball_xy = xy
        self._prev_ball_vel = vel.copy()
        self._ball_misses = 0
        return TrackStep(
            state="detected",
            confidence=det.score,
            center_norm=(float(xy[0]), float(xy[1])),
            velocity_norm=(float(vel[0]), float(vel[1])),
            speed_norm=speed,
            bounce_detected=self._bounced,
            ttc_proxy_ms=ttc_ms,
            detection=det,
        )
