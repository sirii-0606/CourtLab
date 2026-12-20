"""Video ingestion, acceptance validation, and deterministic dual-camera synthetic generator."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .schemas import (
    ActionLabels,
    ActionRecord,
    CameraAsset,
    CameraView,
    ContactLabel,
    DeliveryContext,
    Handedness,
    OutcomeLabel,
    Player,
    ReviewStatus,
    SHOT_TYPES,
    SkillBand,
    SyncRecord,
    TECHNIQUE_ATTRIBUTES,
    TechniqueAssessment,
    TemporalEvent,
    Visibility,
)
from .splits import assign_player_disjoint_splits
from .storage import atomic_write, digest_file, write_actions, write_json


def probe_video(path: str | Path) -> dict:
    """Validate readability and return technical metadata for one video file."""
    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open video: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc_int = int(capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip() or "mp4v"
        ok, first = capture.read()
        if not ok or first is None:
            raise ValueError(f"Could not decode first frame of {video_path}")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Video {video_path} lacks valid FPS metadata ({fps!r})")
        if frame_count < 6:
            raise ValueError(f"Video {video_path} needs at least 6 frames (found {frame_count})")
        return {
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "width": width or int(first.shape[1]),
            "height": height or int(first.shape[0]),
            "codec": codec,
            "duration_ms": round(1000.0 * frame_count / fps, 1),
            "sha256": digest_file(video_path),
        }
    finally:
        capture.release()


def ingest_action(
    *,
    action_id: str,
    player_id: str,
    session_id: str,
    front_video: str | Path | None = None,
    side_video: str | Path | None = None,
    handedness: str = "right",
    skill_band: str = "intermediate",
    consent_status: Literal["consented", "restricted", "withdrawn"] = "consented",
    offset_ms: float = 0.0,
    uncertainty_ms: float = 4.0,
    sync_method: str = "visible_flash",
    shot_type: str = "other",
    contact_ms: float | None = None,
    base_dir: Path | None = None,
) -> ActionRecord:
    """Validate and register one batting action with synchronized front and/or side videos."""
    if consent_status == "withdrawn":
        raise ValueError("Cannot ingest footage whose recording consent is withdrawn")
    if front_video is None and side_video is None:
        raise ValueError("Provide at least one camera video (front_video and/or side_video)")

    cameras: dict[Literal["front", "side"], CameraAsset] = {}
    for view_name, video_file in (("front", front_video), ("side", side_video)):
        if video_file is None:
            continue
        video_path = Path(video_file)
        meta = probe_video(video_path)
        stored_path = (
            video_path.resolve().relative_to(base_dir.resolve()).as_posix()
            if base_dir is not None and video_path.resolve().is_relative_to(base_dir.resolve())
            else str(video_path.resolve())
        )
        cameras[view_name] = CameraAsset(
            video_id=f"{action_id}_{view_name[0].upper()}",
            camera_view=CameraView(view_name),
            path=stored_path,
            fps=meta["fps"],
            width=meta["width"],
            height=meta["height"],
            frame_count=meta["frame_count"],
            codec=meta["codec"],
            sha256=meta["sha256"],
        )

    events: dict[str, TemporalEvent] = {}
    if contact_ms is not None:
        ref_cam = cameras.get("front") or cameras["side"]
        events["bat_ball_contact"] = TemporalEvent(
            event_name="bat_ball_contact",
            timestamp_ms=float(contact_ms),
            frame_index=int(round(float(contact_ms) * ref_cam.fps / 1000.0)),
            uncertainty_ms=8.0,
            visibility=Visibility.VISIBLE,
            review_status=ReviewStatus.PENDING,
        )

    return ActionRecord(
        action_id=action_id,
        player=Player(
            player_id=player_id,
            handedness=Handedness(handedness),
            skill_band=SkillBand(skill_band),
            consent_status=consent_status,
        ),
        session_id=session_id,
        cameras=cameras,
        synchronization=SyncRecord(
            offset_ms=offset_ms,
            uncertainty_ms=uncertainty_ms,
            method=sync_method,
            verified=True,
        ),
        events=events,
        labels=ActionLabels(shot_type=shot_type),
    )


def _render_cricket_frame(
    *,
    view: str,
    width: int,
    height: int,
    t_norm: float,
    technique_level: int,
    contact_class: str,
    shot_type: str,
    rng: np.random.Generator,
    stride_scale: float = 1.0,
    lift_offset: float = 0.0,
) -> np.ndarray:
    """Render a clean, visually distinct synthetic cricket batting frame (front-on or side-on).

    Color coding allows deterministic pixel-based detection without label leakage:
    - Turf/pitch backdrop: natural cricket green + tan pitch strip + white crease markings
    - Batter jersey/pads: crisp white/navy figure with bright cyan helmet marker
    - Cricket bat: warm golden-ochre wood blade (distinct HSV hue)
    - Cricket ball: vivid crimson red ball with white seam
    """
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky + stadium outfield + pitch strip
    horizon = int(height * 0.34)
    # Subtle per-action lighting & jersey variation so every player/action has distinct video bytes
    sky_shift = int(rng.integers(-12, 13))
    grass_shift = int(rng.integers(-10, 11))
    frame[:horizon, :] = np.clip((232 + sky_shift, 224 + sky_shift, 210 + sky_shift), 0, 255)
    frame[horizon:, :] = np.clip((58 + grass_shift, 118 + grass_shift, 52 + grass_shift), 0, 255)

    if view == "front":
        pitch_poly = np.array(
            [
                [int(width * 0.42), horizon],
                [int(width * 0.58), horizon],
                [int(width * 0.78), height],
                [int(width * 0.22), height],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [pitch_poly], (158, 198, 214))  # tan cricket pitch
        # Popping crease
        crease_y = int(height * 0.78)
        cv2.line(frame, (int(width * 0.25), crease_y), (int(width * 0.75), crease_y), (245, 245, 245), 2)
        # Stumps behind batter
        for dx in (-10, 0, 10):
            sx = int(width * 0.50) + dx
            cv2.line(frame, (sx, int(height * 0.62)), (sx, int(height * 0.76)), (180, 215, 235), 2)
    else:
        # Side-on pitch strip across lower third
        cv2.rectangle(frame, (0, int(height * 0.66)), (width, int(height * 0.88)), (158, 198, 214), -1)
        crease_x = int(width * 0.42)
        cv2.line(frame, (crease_x, int(height * 0.66)), (crease_x, int(height * 0.88)), (245, 245, 245), 2)
        # Stumps on left side
        for dx in (-4, 0, 4):
            sx = int(width * 0.24) + dx
            cv2.line(frame, (sx, int(height * 0.58)), (sx, int(height * 0.76)), (180, 215, 235), 2)

    # Pre-contact kinematics governed by technique_level (0=poor, 1=acceptable, 2=good) and shot_type
    # Contact occurs near t_norm = 0.72
    contact_t = 0.72
    progress = np.clip(t_norm / contact_t, 0.0, 1.35)
    shot_idx = SHOT_TYPES.index(shot_type) if shot_type in SHOT_TYPES else 0
    is_horizontal = shot_type in ("cut", "pull")
    is_defensive = shot_type == "defensive"

    # Good technique: stable head, strong balanced stride, clean smooth bat acceleration
    # Poor technique: head falls away, weak/late stride, erratic bat angle & open hands
    head_sway = (2 - technique_level) * 14.0 * math.sin(progress * math.pi * 1.1)
    stride_len = (18.0 + 18.0 * technique_level) * min(1.0, max(0.0, (progress - 0.25) / 0.55))
    stride_len *= stride_scale
    if is_horizontal:
        stride_len *= -0.45  # back-foot weight transfer
    if is_defensive:
        stride_len *= 0.65

    jitter = float(rng.normal(0.0, 1.5 + (2 - technique_level) * 2.2))

    if view == "side":
        hip_x = int(width * 0.34 + stride_len * 0.6 + jitter * 0.3)
        hip_y = int(height * 0.60 - (technique_level - 1) * 3)
        shoulder_x = int(hip_x + 6 + (2 - technique_level) * 7 * progress)
        shoulder_y = int(hip_y - height * 0.16)
        head_x = int(shoulder_x + head_sway * 0.6)
        head_y = int(shoulder_y - height * 0.08 + abs(head_sway) * 0.35)
        front_foot_x = int(hip_x + 12 + stride_len)
        back_foot_x = int(hip_x - 16)
        foot_y = int(height * 0.78)
    else:
        hip_x = int(width * 0.50 + head_sway * 0.45 + (shot_idx - 2.5) * 3.0)
        hip_y = int(height * 0.59)
        shoulder_x = int(hip_x + head_sway * 0.75)
        shoulder_y = int(hip_y - height * 0.16)
        head_x = int(shoulder_x + head_sway * 0.9)
        head_y = int(shoulder_y - height * 0.08 + abs(head_sway) * 0.25)
        front_foot_x = int(hip_x - 10 - (stride_len * 0.25))
        back_foot_x = int(hip_x + 12)
        foot_y = int(height * 0.78)

    knee_f = (int((hip_x + front_foot_x) / 2 + 4), int((hip_y + foot_y) / 2))
    knee_b = (int((hip_x + back_foot_x) / 2 - 2), int((hip_y + foot_y) / 2))

    # Draw batter torso, legs (pads), arms, helmet (navy jersey + white pads + cyan visor)
    cv2.line(frame, (hip_x, hip_y), knee_b, (235, 235, 240), 7)
    cv2.line(frame, knee_b, (back_foot_x, foot_y), (248, 248, 252), 8)
    cv2.line(frame, (hip_x, hip_y), knee_f, (235, 235, 240), 7)
    cv2.line(frame, knee_f, (front_foot_x, foot_y), (248, 248, 252), 8)
    cv2.line(frame, (hip_x, hip_y), (shoulder_x, shoulder_y), (110, 65, 30), 13)  # navy torso
    cv2.circle(frame, (head_x, head_y), 10, (145, 75, 25), -1)  # helmet
    cv2.rectangle(frame, (head_x - 6, head_y - 3), (head_x + 6, head_y + 2), (220, 210, 40), -1)  # cyan-gold grille

    # Hands / wrists & bat angle (distinct pre-contact bat swing path)
    backlift = -1.15 + 0.22 * (2 - technique_level) + lift_offset
    downswing = 0.55 if not is_horizontal else -0.15
    if progress < 0.35:
        bat_angle = backlift - 0.35 * (progress / 0.35)
    else:
        swing_p = min(1.3, (progress - 0.35) / 0.65)
        bat_angle = (backlift - 0.35) + (downswing - (backlift - 0.35)) * (swing_p**1.35)
    if technique_level == 0:
        bat_angle += 0.38 * math.sin(progress * 5.0)  # erratic bat face

    wrist_x = int(shoulder_x + 16 * math.cos(bat_angle + 0.5))
    wrist_y = int(shoulder_y + 18 + 14 * math.sin(bat_angle + 0.5))
    elbow_x = int((shoulder_x + wrist_x) / 2 - 4)
    elbow_y = int((shoulder_y + wrist_y) / 2 + 4)
    cv2.line(frame, (shoulder_x, shoulder_y), (elbow_x, elbow_y), (235, 235, 240), 5)
    cv2.line(frame, (elbow_x, elbow_y), (wrist_x, wrist_y), (235, 235, 240), 5)

    # Cricket bat (vivid golden-yellow/ochre BGR=(30, 195, 245) for clean pixel segmentation)
    bat_len = int(height * 0.24)
    bat_tip_x = int(wrist_x + bat_len * math.cos(bat_angle + math.pi / 2))
    bat_tip_y = int(wrist_y + bat_len * math.sin(bat_angle + math.pi / 2))
    cv2.line(frame, (wrist_x, wrist_y), (bat_tip_x, bat_tip_y), (25, 195, 248), 7)

    # Cricket ball (vivid crimson BGR=(25, 28, 235)) approaching contact point
    # Ball aligns cleanly with bat sweet spot for clean contact, offset for edge/miss
    offset_err = {"clean": 0.0, "miscued": 10.0, "edge": 18.0, "miss": 30.0}.get(contact_class, 8.0)
    if view == "side":
        start_bx, start_by = width * 0.92, height * 0.44
        bounce_bx, bounce_by = width * 0.62, height * 0.77
        contact_bx = float(bat_tip_x)
        contact_by = float(bat_tip_y - offset_err * 0.4)
        if progress < 0.55:
            u = progress / 0.55
            bx = start_bx + (bounce_bx - start_bx) * u
            by = start_by + (bounce_by - start_by) * (u**1.2)
        elif progress <= 1.0:
            u = (progress - 0.55) / 0.45
            bx = bounce_bx + (contact_bx - bounce_bx) * u
            by = bounce_by + (contact_by - bounce_by) * u
        else:
            u = progress - 1.0
            bx = contact_bx + (110.0 if contact_class == "clean" else -40.0) * u
            by = contact_by - (55.0 if contact_class == "clean" else 15.0) * u
    else:
        start_bx, start_by = width * 0.50 + (shot_idx - 3) * 4.0, horizon + 12.0
        contact_bx = float(bat_tip_x + offset_err * 0.45)
        contact_by = float(bat_tip_y)
        if progress <= 1.0:
            bx = start_bx + (contact_bx - start_bx) * progress
            by = start_by + (contact_by - start_by) * (progress**1.35)
        else:
            u = progress - 1.0
            bx = contact_bx + ((shot_idx - 3) * 35.0) * u
            by = contact_by - 40.0 * u

    radius = int(max(3, min(7, 3 + 3.5 * min(progress, 1.0))))
    cv2.circle(frame, (int(round(bx)), int(round(by))), radius, (24, 24, 238), -1)
    cv2.circle(frame, (int(round(bx)), int(round(by))), max(1, radius - 2), (245, 245, 245), 1)
    return frame


def write_synthetic_action_videos(
    output_dir: str | Path,
    *,
    action_id: str,
    technique_level: int,
    contact_class: str,
    shot_type: str,
    fps: float = 30.0,
    duration_sec: float = 1.6,
    width: int = 320,
    height: int = 240,
    offset_ms: float = 12.0,
    seed: int = 42,
    include_side: bool = True,
    stride_scale: float = 1.0,
    lift_offset: float = 0.0,
) -> tuple[Path, Path | None, float]:
    """Generate a deterministic synchronized front (+ optional side) cricket batting video pair."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_frames = max(24, int(round(fps * duration_sec)))
    contact_ms = round(0.72 * (n_frames - 1) * (1000.0 / fps), 1)

    front_path = out / f"{action_id}_front.mp4"
    side_path = out / f"{action_id}_side.mp4" if include_side else None

    jobs: list[tuple[str, Path, float]] = [("front", front_path, 0.0)]
    if side_path is not None:
        jobs.append(("side", side_path, offset_ms))
    for view, target, shift_ms in jobs:
        def _write_mp4(temp_path: Path) -> None:
            writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise OSError(f"OpenCV VideoWriter failed to open {temp_path}")
            try:
                for idx in range(n_frames):
                    frame_ms = idx * (1000.0 / fps) + shift_ms
                    t_norm = frame_ms / max((n_frames - 1) * (1000.0 / fps), 1.0)
                    img = _render_cricket_frame(
                        view=view,
                        width=width,
                        height=height,
                        t_norm=t_norm,
                        technique_level=technique_level,
                        contact_class=contact_class,
                        shot_type=shot_type,
                        rng=rng,
                        stride_scale=stride_scale,
                        lift_offset=lift_offset,
                    )
                    writer.write(img)
            finally:
                writer.release()

        atomic_write(target, _write_mp4)
    return front_path, side_path, contact_ms


def generate_synthetic_cricket_dataset(
    output_dir: str | Path,
    *,
    num_players: int = 10,
    actions_per_player: int = 3,
    fps: float = 30.0,
    seed: int = 42,
) -> dict:
    """Create a complete player-disjoint synthetic dual-camera cricket dataset for tests and demos."""
    root = Path(output_dir)
    raw_dir = root / "raw"
    manifests_dir = root / "manifests"
    rng = np.random.default_rng(seed)

    actions: list[ActionRecord] = []
    supported_shots = ("cover_drive", "straight_drive", "cut", "pull", "defensive", "flick")

    for p_idx in range(num_players):
        player_id = f"P{p_idx + 1:03d}"
        session_id = f"S{p_idx + 1:03d}"
        handedness = "left" if p_idx % 4 == 3 else "right"
        skill = ("beginner", "intermediate", "advanced")[p_idx % 3]

        for a_idx in range(actions_per_player):
            global_idx = p_idx * actions_per_player + a_idx
            action_id = f"BAT_{player_id}_{session_id}_{a_idx + 1:03d}"
            tech_level = global_idx % 3  # balanced 0=poor, 1=acceptable, 2=good
            shot_type = supported_shots[global_idx % len(supported_shots)]

            # Independent contact class (correlated realistically but never 1:1 with technique!)
            if tech_level == 2:
                contact_class = ("clean", "clean", "clean", "edge")[a_idx % 4]
                outcome_class = ("four", "1_3", "dot", "wicket")[a_idx % 4]
            elif tech_level == 1:
                contact_class = ("clean", "miscued", "edge")[a_idx % 3]
                outcome_class = ("1_3", "dot", "four")[a_idx % 3]
            else:
                contact_class = ("miss", "edge", "miscued", "clean")[a_idx % 4]
                outcome_class = ("wicket", "dot", "dot", "1_3")[a_idx % 4]

            offset_ms = float(round(rng.uniform(-16.0, 16.0), 1))
            action_dir = raw_dir / player_id / session_id / action_id
            front_path, side_path, contact_ms = write_synthetic_action_videos(
                action_dir,
                action_id=action_id,
                technique_level=tech_level,
                contact_class=contact_class,
                shot_type=shot_type,
                fps=fps,
                offset_ms=offset_ms,
                seed=seed + global_idx * 17,
                include_side=True,
            )

            record = ingest_action(
                action_id=action_id,
                player_id=player_id,
                session_id=session_id,
                front_video=front_path,
                side_video=side_path,
                handedness=handedness,
                skill_band=skill,
                offset_ms=offset_ms,
                uncertainty_ms=4.0,
                shot_type=shot_type,
                contact_ms=contact_ms,
                base_dir=root,
            )

            # Populate full nullable phase events & coach rubric attributes
            ref_fps = record.cameras["front"].fps
            events = dict(record.events)
            for ev_name, ratio in (
                ("stance", 0.05),
                ("trigger", 0.20),
                ("backlift_start", 0.30),
                ("backlift_peak", 0.45),
                ("stride_start", 0.52),
                ("front_foot_plant", 0.64),
                ("followthrough_end", 0.90),
                ("action_end", 0.98),
            ):
                ts = round(contact_ms * (ratio / 0.72), 1)
                events[ev_name] = TemporalEvent(
                    event_name=ev_name,
                    timestamp_ms=ts,
                    frame_index=int(round(ts * ref_fps / 1000.0)),
                    uncertainty_ms=8.0,
                    visibility=Visibility.VISIBLE,
                    review_status=ReviewStatus.APPROVED,
                )
            events["bat_ball_contact"] = events["bat_ball_contact"].model_copy(
                update={"review_status": ReviewStatus.APPROVED}
            )

            attrs = {}
            for attr_i, attr_name in enumerate(TECHNIQUE_ATTRIBUTES):
                if tech_level == 2:
                    attrs[attr_name] = 2 if (attr_i + global_idx) % 5 else 1
                elif tech_level == 1:
                    attrs[attr_name] = (1, 2, 1, 0, 1)[(attr_i + global_idx) % 5]
                else:
                    attrs[attr_name] = 0 if (attr_i + global_idx) % 4 else 1

            rationale = {
                2: "Balanced stride, steady head over the line, clean pre-contact bat swing path.",
                1: "Serviceable setup with minor timing or balance drift prior to contact.",
                0: "Head falls away with late footwork and inconsistent pre-contact bat face alignment.",
            }[tech_level]

            record = record.model_copy(
                update={
                    "events": events,
                    "delivery": DeliveryContext(
                        line=("outside_off", "off_stump", "middle")[global_idx % 3],
                        length=("full", "good", "short")[global_idx % 3],
                        pace_category=("medium", "fast", "spin")[global_idx % 3],
                        confidence=0.9,
                    ),
                    "labels": ActionLabels(
                        technique=TechniqueAssessment(
                            overall=tech_level,
                            attributes=attrs,
                            rubric_version="1.0",
                            coach_id=f"coach_{(p_idx % 2) + 1:02d}",
                            confidence=0.9,
                            rationale=rationale,
                        ),
                        contact=ContactLabel(
                            contact_class=contact_class,
                            evidence_source="dual_camera_video",
                            timestamp_interval_ms=(round(contact_ms - 8.0, 1), round(contact_ms + 8.0, 1)),
                        ),
                        outcome=OutcomeLabel(
                            outcome_class=outcome_class,
                            runs={"wicket": 0, "dot": 0, "1_3": 2, "four": 4, "six": 6}.get(outcome_class),
                            wicket=outcome_class == "wicket",
                            scorer_verified=True,
                        ),
                        shot_type=shot_type,
                    ),
                    "review_status": ReviewStatus.APPROVED,
                }
            )
            actions.append(record)

    train, val, test = assign_player_disjoint_splits(actions, seed=seed)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    write_actions(manifests_dir / "train.jsonl", train)
    write_actions(manifests_dir / "validation.jsonl", val)
    write_actions(manifests_dir / "test.jsonl", test)
    summary = {
        "root": str(root),
        "total_actions": len(actions),
        "train": len(train),
        "validation": len(val),
        "test": len(test),
        "manifests": {
            "train": str(manifests_dir / "train.jsonl"),
            "validation": str(manifests_dir / "validation.jsonl"),
            "test": str(manifests_dir / "test.jsonl"),
        },
    }
    write_json(root / "dataset_summary.json", summary)
    return summary
