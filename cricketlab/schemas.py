"""Pydantic v2 data contracts for PitchLab entities, annotations, and predictions."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


HORIZONS_MS = (500, 300, 200, 100)

SHOT_TYPES = (
    "cover_drive",
    "straight_drive",
    "cut",
    "pull",
    "defensive",
    "flick",
    "other",
)

TECHNIQUE_LABELS = ("poor", "acceptable", "good")
TECHNIQUE_ATTRIBUTES = (
    "head_stability",
    "footwork_stride",
    "balance_alignment",
    "backlift_bat_path",
    "body_rotation",
)

CONTACT_CLASSES = ("miss", "edge", "miscued", "clean")
OUTCOME_CLASSES = ("wicket", "dot", "1_3", "four", "six", "other_unknown")

EVENT_NAMES = (
    "stance",
    "trigger",
    "backlift_start",
    "backlift_peak",
    "stride_start",
    "front_foot_plant",
    "bat_ball_contact",
    "followthrough_end",
    "action_end",
)


class CameraView(str, Enum):
    FRONT = "front"
    SIDE = "side"


class Handedness(str, Enum):
    RIGHT = "right"
    LEFT = "left"
    UNKNOWN = "unknown"


class SkillBand(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    PROFESSIONAL = "professional"
    UNKNOWN = "unknown"


class Visibility(str, Enum):
    VISIBLE = "visible"
    PARTIAL = "partial"
    OCCLUDED = "occluded"
    NOT_APPLICABLE = "not_applicable"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    ADJUDICATED = "adjudicated"


class QualityGrade(str, Enum):
    GOOD = "good"
    MEDIUM = "medium"
    POOR = "poor"
    MISSING = "missing"


class PredictionStatus(str, Enum):
    AVAILABLE = "prediction_available"
    OUT_OF_DISTRIBUTION = "out_of_distribution"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    EXTRACTION_FAILURE = "extraction_failure"


class Player(BaseModel):
    model_config = ConfigDict(extra="forbid")

    player_id: str = Field(min_length=1)
    handedness: Handedness = Handedness.RIGHT
    skill_band: SkillBand = SkillBand.INTERMEDIATE
    consent_status: Literal["consented", "restricted", "withdrawn"] = "consented"
    permitted_use: list[str] = Field(default_factory=lambda: ["training", "evaluation"])


class Session(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    player_id: str = Field(min_length=1)
    session_date: str = Field(min_length=4)
    surface: str = "turf"
    environment: str = "outdoor_nets"
    venue_id: str | None = None
    consent_verified: bool = True


class CameraCalibration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calibration_id: str = Field(min_length=1)
    coordinate_frame: str = "pitch_relative"
    intrinsics: list[list[float]] | None = None
    extrinsics: list[list[float]] | None = None
    scale_meters_per_unit: float | None = Field(default=None, gt=0)
    reprojection_error_px: float | None = Field(default=None, ge=0)


class CameraAsset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str = Field(min_length=1)
    camera_view: CameraView
    camera_angle: Literal["front_on", "side_on", "oblique", "unknown"] = "unknown"
    path: str = Field(min_length=1)
    fps: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_count: int = Field(ge=6)
    codec: str = "mp4v"
    start_timestamp_ms: float = 0.0
    dropped_frames: int = Field(default=0, ge=0)
    calibration_id: str | None = None
    sha256: str = Field(min_length=8)

    def effective_camera_angle(self) -> str:
        if self.camera_angle != "unknown":
            return self.camera_angle
        return "front_on" if self.camera_view == CameraView.FRONT else "side_on"


class SyncRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offset_ms: float = 0.0
    uncertainty_ms: float = Field(default=4.0, ge=0.0)
    method: str = "visible_flash"
    verified: bool = True
    drift_ms_per_sec: float = 0.0


class TemporalEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_name: str
    timestamp_ms: float | None = Field(default=None, ge=0.0)
    frame_index: int | None = Field(default=None, ge=0)
    uncertainty_ms: float = Field(default=8.0, ge=0.0)
    visibility: Visibility = Visibility.VISIBLE
    annotator_id: str = "annotator_01"
    review_status: ReviewStatus = ReviewStatus.APPROVED

    @field_validator("event_name")
    @classmethod
    def _validate_event_name(cls, value: str) -> str:
        if value not in EVENT_NAMES:
            raise ValueError(f"Unsupported event_name {value!r}; expected one of {EVENT_NAMES}")
        return value


class DeliveryContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line: Literal["outside_off", "off_stump", "middle", "leg_stump", "down_leg", "unknown"] = "unknown"
    length: Literal["yorker", "full", "good", "short", "bouncer", "unknown"] = "unknown"
    pace_category: Literal["spin", "medium", "fast", "machine", "unknown"] = "unknown"
    swing_or_spin: str = "unknown"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class TechniqueAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall: Literal[0, 1, 2, "unknown"] = "unknown"
    attributes: dict[str, Literal[0, 1, 2, "unknown"]] = Field(default_factory=dict)
    rubric_version: str = "1.0"
    coach_id: str = "coach_01"
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = ""

    @field_validator("attributes")
    @classmethod
    def _validate_attributes(cls, value: dict[str, Any]) -> dict[str, Any]:
        unknown = set(value) - set(TECHNIQUE_ATTRIBUTES)
        if unknown:
            raise ValueError(f"Unknown technique attribute(s): {sorted(unknown)}")
        return value


class ContactLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contact_class: Literal["miss", "edge", "miscued", "clean", "unknown"] = "unknown"
    evidence_source: str = "dual_camera_video"
    timestamp_interval_ms: tuple[float, float] | None = None

    @field_validator("timestamp_interval_ms")
    @classmethod
    def _validate_interval(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is None:
            return None
        lo, hi = float(value[0]), float(value[1])
        if not (lo >= 0.0 and hi >= lo):
            raise ValueError(f"timestamp_interval_ms must satisfy 0 <= earliest <= latest; got {value!r}")
        return (lo, hi)


class OutcomeLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome_class: Literal["wicket", "dot", "1_3", "four", "six", "other_unknown"] = "other_unknown"
    runs: int | None = Field(default=None, ge=0)
    wicket: bool | None = None
    scorer_verified: bool = False


class ActionLabels(BaseModel):
    model_config = ConfigDict(extra="forbid")

    technique: TechniqueAssessment = Field(default_factory=TechniqueAssessment)
    contact: ContactLabel = Field(default_factory=ContactLabel)
    outcome: OutcomeLabel = Field(default_factory=OutcomeLabel)
    shot_type: str = "other"
    switch_stance: bool = False

    @field_validator("shot_type")
    @classmethod
    def _validate_shot_type(cls, value: str) -> str:
        if value != "unknown" and value not in SHOT_TYPES:
            raise ValueError(f"Invalid shot_type {value!r}; expected unknown or one of {SHOT_TYPES}")
        return value


class ActionRecord(BaseModel):
    """Atomic supervised unit linking synchronized front/side views and versioned labels."""

    model_config = ConfigDict(extra="forbid")

    action_id: str = Field(min_length=1)
    player: Player
    session_id: str = Field(min_length=1)
    split: Literal["train", "validation", "test", "unassigned"] = "unassigned"
    cameras: dict[Literal["front", "side"], CameraAsset]
    synchronization: SyncRecord = Field(default_factory=SyncRecord)
    delivery: DeliveryContext = Field(default_factory=DeliveryContext)
    events: dict[str, TemporalEvent] = Field(default_factory=dict)
    labels: ActionLabels = Field(default_factory=ActionLabels)
    rubric_version: str = "1.0"
    annotation_version: str = "1.0"
    review_status: ReviewStatus = ReviewStatus.APPROVED
    notes: str = ""

    @model_validator(mode="after")
    def _validate_cameras_and_events(self) -> "ActionRecord":
        if not self.cameras:
            raise ValueError("ActionRecord requires at least one camera asset")
        for view_key, asset in self.cameras.items():
            if asset.camera_view.value != view_key:
                raise ValueError(f"Camera view mismatch: key={view_key!r} vs asset={asset.camera_view.value!r}")
        for event_key, event in self.events.items():
            if event.event_name != event_key:
                raise ValueError(f"Event key mismatch: {event_key!r} vs {event.event_name!r}")
        return self

    def contact_time_ms(self) -> float | None:
        event = self.events.get("bat_ball_contact")
        return None if event is None else event.timestamp_ms

    def contact_interval_ms(self) -> tuple[float, float] | None:
        return self.labels.contact.timestamp_interval_ms

    def earliest_contact_time_ms(self) -> float | None:
        """Return the earliest plausible contact time (strictly conservative boundary).

        When an impact timing interval `[earliest_ms, latest_ms]` is recorded on
        `labels.contact.timestamp_interval_ms`, returns `earliest_ms` (or the minimum of
        `earliest_ms` and the point `bat_ball_contact` event timestamp if both exist).
        Otherwise falls back to `events["bat_ball_contact"].timestamp_ms`.
        """
        interval = self.labels.contact.timestamp_interval_ms
        point = self.contact_time_ms()
        if interval is not None:
            lo = float(interval[0])
            if point is not None:
                return min(lo, float(point))
            return lo
        return point

    def is_unreferenced_miss(self) -> bool:
        """True when a missed delivery has no reliable timing reference for pre-contact slicing."""
        return self.labels.contact.contact_class == "miss" and self.earliest_contact_time_ms() is None

    def max_camera_fps(self) -> float:
        return max(float(asset.fps) for asset in self.cameras.values())

    def fps_eligible_for_horizon(
        self,
        horizon_ms: int | None,
        *,
        min_fps_100ms: float = 50.0,
        min_fps_default: float = 25.0,
    ) -> bool:
        fps = self.max_camera_fps()
        if horizon_ms is not None and int(horizon_ms) <= 100:
            return fps >= float(min_fps_100ms)
        return fps >= float(min_fps_default)

    def camera_angle_bucket(self) -> str:
        """Return camera-angle subgroup label (`dual_view`, `front_on`, `side_on`, or `oblique`)."""
        if "front" in self.cameras and "side" in self.cameras:
            return "dual_view"
        asset = next(iter(self.cameras.values()))
        return asset.effective_camera_angle()

    def resolve_camera_path(self, view: str, base_dir: Path | None = None) -> Path | None:
        asset = self.cameras.get(view)
        if asset is None:
            return None
        candidate = Path(asset.path)
        if candidate.is_absolute() or base_dir is None:
            return candidate
        return (base_dir / candidate).resolve()


class ReviewAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audit_id: str = Field(min_length=1)
    action_id: str = Field(min_length=1)
    reviewer_id: str = Field(min_length=1)
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: ReviewStatus = ReviewStatus.APPROVED
    annotation_version: str = "1.0"
    original_labels: dict[str, Any] = Field(default_factory=dict)
    updated_labels: dict[str, Any] = Field(default_factory=dict)
    disagreement: bool = False
    rationale: str = ""


class InputQualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    front_view: QualityGrade = QualityGrade.MISSING
    side_view: QualityGrade = QualityGrade.MISSING
    pose: QualityGrade = QualityGrade.MISSING
    bat_track: QualityGrade = QualityGrade.MISSING
    ball_track: QualityGrade = QualityGrade.MISSING
    sync_warning: str | None = None
    missing_modalities: list[str] = Field(default_factory=list)
    pose_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    bat_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    ball_coverage: float = Field(default=0.0, ge=0.0, le=1.0)


class ComparableAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str
    player_id: str
    shot_type: str
    technique_label: str
    contact_label: str
    cosine: float


class PredictionRecord(BaseModel):
    """Schema matching PitchLab prediction specification with complete audit metadata."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str = Field(min_length=1)
    action_id: str = Field(min_length=1)
    prediction_time_ms: float = Field(ge=0.0)
    estimated_time_to_contact_ms: float | None = None
    nominal_horizon_ms: int | None = None
    effective_lead_time_ms: float | None = None
    model_version: str = "pitchlab-tcn-1.0.0"
    rubric_version: str = "1.0"
    status: PredictionStatus = PredictionStatus.AVAILABLE
    status_reason: str | None = None

    # Headline ordinal & compatibility summary ("acceptable" remains its own class)
    shot_verdict: Literal["GOOD_TECHNIQUE", "ACCEPTABLE_TECHNIQUE", "POOR_TECHNIQUE", "OUT_OF_DISTRIBUTION", "INSUFFICIENT_EVIDENCE"] = "ACCEPTABLE_TECHNIQUE"
    good_vs_bad_score: float = Field(default=0.5, ge=0.0, le=1.0)
    expected_grade: float | None = Field(default=None, ge=0.0, le=2.0)
    shot_result: Literal["good", "bad"] | None = None

    # Separate calibrated task distributions (never collapsed)
    technique: dict[str, float] | None = None
    technique_attributes: dict[str, dict[str, float]] = Field(default_factory=dict)
    contact: dict[str, float] | None = None
    shot_type: dict[str, float] | None = None
    shot_call: str | None = None
    player_forecast: dict[str, Any] | None = None
    outcome: dict[str, float] | None = None

    # Raw logits preserved for recalibration and audit
    raw_logits: dict[str, list[float]] = Field(default_factory=dict)

    # OOD, retrieval, and input quality
    ood_distance: float | None = None
    ood_threshold: float | None = None
    ood_k: int | None = None
    umap_coordinates: list[float] | None = None
    neighbors: list[ComparableAction] = Field(default_factory=list)
    input_quality: InputQualityReport = Field(default_factory=InputQualityReport)
    cues: list[str] = Field(default_factory=list)
    counter_evidence: list[str] = Field(default_factory=list)
