# PitchLab Data Dictionary & Governance Specification

This document defines the canonical data contracts, entity schemas, temporal causality boundaries, split isolation rules, and privacy/consent governance for **PitchLab**.

All machine-validated contracts are defined in [cricketlab/schemas.py](../cricketlab/schemas.py) using Pydantic v2 (`extra="forbid"`), with task constants and quality gates configured in [configs/rubric_v1.yaml](../configs/rubric_v1.yaml) and exported JSON Schemas stored under `data/schemas/`:

- [data/schemas/action_record.schema.json](../data/schemas/action_record.schema.json)
- [data/schemas/prediction_record.schema.json](../data/schemas/prediction_record.schema.json)
- [data/schemas/review_audit.schema.json](../data/schemas/review_audit.schema.json)

Regenerate schemas at any time with:

```bash
python -m cricketlab export-schemas --output data/schemas
```

---

## 1. Atomic Unit: `ActionRecord`

The atomic supervised unit in PitchLab is **one batting action** (`action_id`)—corresponding to one delivery faced by one batter—serialized as a single JSON object per line in JSONL manifests (`train.jsonl`, `validation.jsonl`, `test.jsonl`, or unsplit annotation manifests).

An `ActionRecord` links synchronized `front` and/or `side` camera recordings, synchronization metadata, delivery context, nullable phase timestamps, and versioned multi-task labels.

| Field | Type | Default / Constraints | Description |
| :--- | :--- | :--- | :--- |
| `action_id` | `string` | Required, non-empty, unique | Unique identifier for the batting action (e.g., `P001_S01_A0012`). |
| `player` | [`Player`](#2-player) | Required | Batter identity, handedness, skill band, and consent metadata. |
| `session_id` | `string` | Required, non-empty | Capture session identifier grouping clips from one recording session. |
| `split` | `enum` | `"unassigned"` (`train`, `validation`, `test`, `unassigned`) | Dataset partition assigned strictly by player-disjoint splitting. |
| `cameras` | `dict["front"\|"side", CameraAsset]` | Required, `>= 1` view | Synchronized camera assets. Keys must match `asset.camera_view`. Supports dual-view (`front` + `side`) or single-view clips. |
| `synchronization` | [`SyncRecord`](#5-syncrecord) | Default `SyncRecord()` | Front-to-side clock offset, uncertainty, drift, and verification flag. |
| `delivery` | [`DeliveryContext`](#7-deliverycontext) | Default `DeliveryContext()` | Line, length, pace category, and swing/spin context of the incoming ball. |
| `events` | `dict[event_name, TemporalEvent]` | `{}` | Nullable batting-phase event timestamps. Keys must match `event.event_name`. |
| `labels` | [`ActionLabels`](#8-actionlabels-technique-contact-outcome-shot-type) | Default `ActionLabels()` | Multi-task ground-truth labels (`technique`, `contact`, `outcome`, `shot_type`). |
| `rubric_version` | `string` | `"1.0"` | Coach rubric specification version (matches [configs/rubric_v1.yaml](../configs/rubric_v1.yaml)). |
| `annotation_version` | `string` | `"1.0"` | Annotation schema/campaign version. |
| `review_status` | `enum` | `"approved"` (`pending`, `approved`, `rejected`, `adjudicated`) | Current QA/review lifecycle state of the record. |
| `notes` | `string` | `""` | Free-text collection or annotation remarks. |

> **Path Resolution:** `CameraAsset.path` should be stored relative to the dataset root (the parent directory of `manifests/`, or the manifest directory otherwise) so manifests remain portable across Windows and Linux/WSL environments.

---

## 2. `Player`

Represents a single batter across all sessions and clips.

| Field | Type | Allowed Values / Default | Description |
| :--- | :--- | :--- | :--- |
| `player_id` | `string` | Required, non-empty (pseudonymized) | Stable anonymous player identifier (e.g., `P001`). Never store raw legal names or PII in manifests. |
| `handedness` | `enum` | `right` (default), `left`, `unknown` | Batting stance handedness; encoded in the pre-contact context modality. |
| `skill_band` | `enum` | `beginner`, `intermediate` (default), `advanced`, `professional`, `unknown` | Coarse player skill tier used for stratified reporting and subgroup audits. |
| `consent_status` | `enum` | `consented` (default), `restricted`, `withdrawn` | Data-usage consent state. Any record with `withdrawn` blocks training/evaluation. |
| `permitted_use` | `list[string]` | `["training", "evaluation"]` | Explicit list of permitted downstream uses (e.g., `training`, `evaluation`, `demo_playback`). |

---

## 3. `Session`

Metadata model describing a single recording session (one player, date, venue, and surface). Actions reference `session_id` to enforce session-level isolation across splits.

| Field | Type | Default / Constraints | Description |
| :--- | :--- | :--- | :--- |
| `session_id` | `string` | Required, non-empty | Unique session identifier (e.g., `S2026_04_12_NETS01`). |
| `player_id` | `string` | Required, non-empty | Foreign key to `Player.player_id`. |
| `session_date` | `string` | Required, `len >= 4` (ISO `YYYY-MM-DD` recommended) | Recording date. |
| `surface` | `string` | `"turf"` | Pitch surface (e.g., `turf`, `astro`, `concrete`, `matting`, `indoor`). |
| `environment` | `string` | `"outdoor_nets"` | Recording setting (e.g., `outdoor_nets`, `indoor_nets`, `match_broadcast`, `academy_centre_wicket`). |
| `venue_id` | `string \| null` | `null` | Optional pseudonymized ground/academy identifier. |
| `consent_verified` | `boolean` | `true` | Confirms session-level recording permission or license review was completed. |

---

## 4. `CameraAsset` & `CameraCalibration`

### `CameraAsset`

Represents one video stream (`front` or `side`) belonging to an `ActionRecord`.

| Field | Type | Constraints / Default | Description |
| :--- | :--- | :--- | :--- |
| `video_id` | `string` | Required, non-empty | Unique stream identifier (e.g., `P001_S01_A0012_front`). |
| `camera_view` | `enum` | `front`, `side` | Canonical camera viewpoint (`front` = bowler's-end / sightscreen view; `side` = square-leg / point side-on view). |
| `path` | `string` | Required, non-empty | Path to the trimmed MP4 clip (relative to dataset root preferred). |
| `fps` | `float` | `> 0` | Frames per second (recommended `>= 60` FPS for real capture; `30` FPS acceptable for online broadcast footage). |
| `width` | `int` | `> 0` | Video frame width in pixels. |
| `height` | `int` | `> 0` | Video frame height in pixels. |
| `frame_count` | `int` | `>= 6` | Total number of frames in the clip. |
| `codec` | `string` | `"mp4v"` (e.g., `avc1`, `h264`, `mp4v`) | Video codec FourCC string. Browser playback in the dashboard uses H.264 (`avc1`). |
| `start_timestamp_ms` | `float` | `0.0` | Stream start offset in milliseconds. |
| `dropped_frames` | `int` | `0` (`>= 0`) | Count of known dropped frames during capture. |
| `calibration_id` | `string \| null` | `null` | Optional reference to a `CameraCalibration` record. |
| `sha256` | `string` | Required, `len >= 8` (full 64-hex SHA-256) | Cryptographic hash of the video file bytes; used to prevent duplicate video leakage across splits. |

### `CameraCalibration` (Optional)

Optional geometric calibration record (`calibration_id`, `coordinate_frame` defaulting to `"pitch_relative"`, `intrinsics`, `extrinsics`, `scale_meters_per_unit > 0`, `reprojection_error_px >= 0`) when metric pitch-space calibration is available.

---

## 5. `SyncRecord`

Captures temporal alignment between the `front` (reference clock) and `side` cameras for dual-view actions.

| Field | Type | Default / Constraints | Description |
| :--- | :--- | :--- | :--- |
| `offset_ms` | `float` | `0.0` | Time offset added to the `side` camera timestamps to align them onto the `front` action clock (`t_side_aligned = t_side_raw + offset_ms + drift`). |
| `uncertainty_ms` | `float` | `4.0` (`>= 0.0`) | Estimated synchronization uncertainty in milliseconds. Quality gate in [configs/rubric_v1.yaml](../configs/rubric_v1.yaml): `<= 40.0 ms`. |
| `method` | `string` | `"visible_flash"` | Alignment method (e.g., `visible_flash`, `clap_audio`, `ball_bounce_sync`, `genlock`, `single_camera`). |
| `verified` | `boolean` | `true` | Whether a human reviewer verified alignment across the clip. Unverified clips trigger a sync warning in `sync-check`. |
| `drift_ms_per_sec` | `float` | `0.0` | Linear clock drift rate (ms per second) applied to the `side` stream. |

---

## 6. Nullable `TemporalEvent`s

Batting phases are stored in `ActionRecord.events` keyed by canonical `event_name` (from [configs/rubric_v1.yaml](../configs/rubric_v1.yaml)). **All events are nullable** (`timestamp_ms: null`, `frame_index: null`) because not every phase is visible in every camera angle or delivery (e.g., a leave or occluded trigger movement).

**Allowed `event_name` values:**

1. `stance` — Batter settled in initial stance prior to bowler release.
2. `trigger` — Initial pre-delivery trigger movement (e.g., back-and-across or forward press).
3. `backlift_start` — First upward motion of hands/bat away from stance position.
4. `backlift_peak` — Highest point of the backlift before the downswing begins.
5. `stride_start` — First directional movement of the front or back foot toward the ball.
6. `front_foot_plant` — Moment the front foot (or weight-bearing foot on back-foot shots) plants firmly.
7. `bat_ball_contact` — **Causality anchor (`t_c`)**: first frame where ball impacts bat (or passes the bat plane on a `miss`). Required for supervised pre-contact horizon slicing during training.
8. `followthrough_end` — Completion of bat follow-through after contact (post-contact; never used as pre-contact model input).
9. `action_end` — End of the batting action clip (post-contact; never used as pre-contact model input).

| Field | Type | Default / Constraints | Description |
| :--- | :--- | :--- | :--- |
| `event_name` | `string` | Must be in `EVENT_NAMES` above | Canonical phase event name. |
| `timestamp_ms` | `float \| null` | `null` (`>= 0.0` if set) | Action-clock timestamp in milliseconds. Nullable if unobserved. |
| `frame_index` | `int \| null` | `null` (`>= 0` if set) | Optional 0-based frame index in the reference view. |
| `uncertainty_ms` | `float` | `8.0` (`>= 0.0`) | Annotator timestamp uncertainty (typically `~1 frame` = `16.7 ms` at 60 FPS or `33.3 ms` at 30 FPS). |
| `visibility` | `enum` | `visible` (`visible`, `partial`, `occluded`, `not_applicable`) | Visual clarity of the event. |
| `annotator_id` | `string` | `"annotator_01"` | ID of the annotator who marked the event. |
| `review_status` | `enum` | `"approved"` (`pending`, `approved`, `rejected`, `adjudicated`) | Review state of the timestamp annotation. |

---

## 7. `DeliveryContext`

Contextual attributes of the incoming delivery, used for subgroup error analysis and optional pre-contact context.

| Field | Type | Allowed Values / Default | Description |
| :--- | :--- | :--- | :--- |
| `line` | `enum` | `outside_off`, `off_stump`, `middle`, `leg_stump`, `down_leg`, `unknown` (default) | Pitching/arrival line relative to the batter's stumps. |
| `length` | `enum` | `yorker`, `full`, `good`, `short`, `bouncer`, `unknown` (default) | Pitching length relative to the batting crease. |
| `pace_category` | `enum` | `spin`, `medium`, `fast`, `machine`, `unknown` (default) | Bowler speed category or bowling machine (`machine`). |
| `swing_or_spin` | `string` | `"unknown"` | Optional qualitative movement note (e.g., `outswing`, `inswing`, `off_spin`, `leg_spin`, `seam`, `straight`). |
| `confidence` | `float` | `0.8` (`[0.0, 1.0]`) | Annotator confidence in delivery context. |

---

## 8. `ActionLabels`: Technique, Contact, Outcome & Shot Type

PitchLab predicts **technique quality**, **contact success**, **shot type**, and optional **scoring outcome** via **separate multi-task heads**. Labels are never collapsed into a single target, and `"unknown"` values are **masked out of the loss** (never coerced to class `0`).

### 8.1 `TechniqueAssessment` (P0 Primary Task)

Evaluated via an ordinal 3-class CORAL head (`0: poor`, `1: acceptable`, `2: good`, plus headline `good_vs_bad_score`) alongside 5 auxiliary coach rubric attribute heads.

| Field | Type | Allowed Values / Default | Description |
| :--- | :--- | :--- | :--- |
| `overall` | `0 \| 1 \| 2 \| "unknown"` | `"unknown"` | Overall pre-contact technique rating (`0 = poor`, `1 = acceptable`, `2 = good`, `"unknown"` = masked in loss). |
| `attributes` | `dict[attr_name, 0 \| 1 \| 2 \| "unknown"]` | `{}` | Optional per-attribute ordinal scores. Allowed keys: `head_stability`, `footwork_stride`, `balance_alignment`, `backlift_bat_path`, `body_rotation`. |
| `rubric_version` | `string` | `"1.0"` | Coach rubric version used for scoring. |
| `coach_id` | `string` | `"coach_01"` | Identifier of the coach/rater. |
| `confidence` | `float` | `0.85` (`[0.0, 1.0]`) | Rater confidence score. |
| `rationale` | `string` | `""` | Concise coaching note explaining key visual cues supporting the grade. |

### 8.2 `ContactLabel` (P0 Co-Primary Task)

Separate 4-class forecast of bat-ball contact quality (observed post-contact by annotators, predicted strictly pre-contact by models).

| Field | Type | Allowed Values / Default | Description |
| :--- | :--- | :--- | :--- |
| `contact_class` | `enum` | `miss`, `edge`, `miscued`, `clean`, `unknown` (default) | Observed bat-ball contact quality (`"unknown"` is masked in loss). |
| `evidence_source` | `string` | `"dual_camera_video"` | Evidence basis (e.g., `dual_camera_video`, `single_camera_video`, `broadcast_replay`, `audio_plus_video`). |
| `timestamp_interval_ms` | `[float, float] \| null` | `null` | Optional `[start_ms, end_ms]` interval bracketing uncertain contact frames. |

### 8.3 `shot_type` (P1 Context Task)

String field directly on `ActionLabels`. Must be one of the 7 canonical classes in [configs/rubric_v1.yaml](../configs/rubric_v1.yaml):

`cover_drive` | `straight_drive` | `cut` | `pull` | `defensive` | `flick` | `other` (default).

### 8.4 `OutcomeLabel` (P2 Optional / Deferred Task)

Optional match-context head enabled only via `--enable-outcome-head` (loss weight `0.0` by default in [configs/rubric_v1.yaml](../configs/rubric_v1.yaml)).

| Field | Type | Allowed Values / Default | Description |
| :--- | :--- | :--- | :--- |
| `outcome_class` | `enum` | `wicket`, `dot`, `1_3`, `four`, `six`, `other_unknown` (default) | Match scoring outcome when fielders/result are known. |
| `runs` | `int \| null` | `null` (`>= 0`) | Exact runs scored if known. |
| `wicket` | `bool \| null` | `null` | Whether the delivery resulted in a dismissal. |
| `scorer_verified` | `bool` | `false` | Whether verified against official match scorecard/video. |

---

## 9. `ReviewAudit`

Every coach correction, manual annotation save, or double-annotation adjudication is appended to an append-only JSONL ledger (`review_audit.jsonl`, schema: [data/schemas/review_audit.schema.json](../data/schemas/review_audit.schema.json)). **Coach corrections never automatically retrain production bundles.**

| Field | Type | Default / Constraints | Description |
| :--- | :--- | :--- | :--- |
| `audit_id` | `string` | Required (e.g., `AUD_A1B2C3D4E5`) | Unique audit event identifier. |
| `action_id` | `string` | Required | Target `ActionRecord.action_id`. |
| `reviewer_id` | `string` | Required | Identifier of the coach/annotator performing the review. |
| `timestamp_utc` | `string` | ISO-8601 UTC timestamp | Exact UTC time of review entry creation. |
| `status` | `enum` | `approved` (`pending`, `approved`, `rejected`, `adjudicated`) | Resulting status (`adjudicated` automatically when `disagreement=true`). |
| `annotation_version` | `string` | `"1.0"` | Annotation campaign/schema version. |
| `original_labels` | `dict[str, Any]` | `{}` | Snapshot of labels prior to this review. |
| `updated_labels` | `dict[str, Any]` | `{}` | Labels submitted by the reviewer. |
| `disagreement` | `boolean` | `false` | `true` if any updated label differs from `original_labels`. |
| `rationale` | `string` | `""` | Free-text justification for the grade or adjudication decision. |

---

## 10. `PredictionRecord`, `InputQualityReport` & `ComparableAction`

Serialized inference outputs conform to [data/schemas/prediction_record.schema.json](../data/schemas/prediction_record.schema.json).

### `PredictionRecord`

| Field | Type | Description |
| :--- | :--- | :--- |
| `prediction_id` | `string` | Unique prediction identifier. |
| `action_id` | `string` | Evaluated `ActionRecord.action_id`. |
| `prediction_time_ms` | `float` | Last causal frame timestamp (`t_last`) consumed for this prediction. |
| `estimated_time_to_contact_ms` | `float \| null` | Estimated remaining time until contact (from causal ball trajectory or known anchor during offline eval). |
| `nominal_horizon_ms` | `int \| null` | Target evaluation horizon (`500`, `300`, `200`, or `100` ms). |
| `effective_lead_time_ms` | `float \| null` | Actual causal lead time `t_c - t_last` (strictly greater than `nominal_horizon_ms` before rounding when evaluated at horizon `H`). |
| `model_version` | `string` | Trained bundle version string (e.g., `pitchlab-tcn-1.0.0`, or legacy `cricketlab-tcn-1.0.0`). |
| `rubric_version` | `string` | Rubric version the model was trained against (`"1.0"`). |
| `status` | `enum` | `prediction_available`, `out_of_distribution`, `insufficient_evidence`, or `extraction_failure`. |
| `status_reason` | `string \| null` | Human-readable explanation when status is abstention or failure. |
| `shot_verdict` | `enum` | Headline verdict: `GOOD_TECHNIQUE`, `ACCEPTABLE_TECHNIQUE`, `POOR_TECHNIQUE`, `OUT_OF_DISTRIBUTION`, or `INSUFFICIENT_EVIDENCE`. |
| `good_vs_bad_score` | `float` | Calibrated `[0.0, 1.0]` headline technique quality score. |
| `technique` | `dict[str, float] \| null` | Calibrated probabilities over `{poor, acceptable, good}`. |
| `technique_attributes` | `dict[attr, dict[str, float]]` | Calibrated probabilities for each of the 5 coach rubric attributes. |
| `contact` | `dict[str, float] \| null` | Calibrated probabilities over `{miss, edge, miscued, clean}`. |
| `shot_type` | `dict[str, float] \| null` | Calibrated probabilities over the 7 shot families. |
| `outcome` | `dict[str, float] \| null` | Calibrated probabilities over the 6 outcome classes (populated only if outcome head is enabled). |
| `raw_logits` | `dict[str, list[float]]` | Uncalibrated logits preserved for offline recalibration and audit. |
| `ood_distance` / `ood_threshold` / `ood_k` | `float \| int \| null` | Leave-one-out 128D Deep k-NN OOD distance, threshold (`95th` percentile fitted on train/val only), and `k` (`3` default). |
| `umap_coordinates` | `list[float] \| null` | 2D embedding projection fitted on training/validation partitions only. |
| `neighbors` | `list[ComparableAction]` | Top-5 comparable training actions (`action_id`, `player_id`, `shot_type`, `technique_label`, `contact_label`, `cosine`). |
| `input_quality` | `InputQualityReport` | Explicit modality availability & quality grades (`front_view`, `side_view`, `pose`, `bat_track`, `ball_track` in `good\|medium\|poor\|missing`, plus `sync_warning`, `missing_modalities`, and numeric `pose_coverage`, `bat_coverage`, `ball_coverage` in `[0, 1]`). |
| `cues` / `counter_evidence` | `list[string]` | Human-readable supporting cues and counter-evidence extracted from pre-contact biomechanics/modalities. |

---

## 11. Strict Pre-Contact Causality Policy

Pre-contact causality is a **hard architectural and evaluation invariant**:

1. **Timestamp Cutoff:** For any action with annotated `bat_ball_contact` at time `t_c` and evaluation horizon `H` in `{500, 300, 200, 100}` ms:
   - Every selected timeline step `t` and every underlying `front` / `side` frame timestamp must satisfy:
     $$t < t_c - H \quad \text{and} \quad t < t_c$$
   - When rolling pre-contact inference runs without a fixed horizon (`horizon_ms=None`), every frame must satisfy $t < t_c$.
2. **Causal Feature Extraction:**
   - Pose biomechanics velocities use **backward finite differences only**: $(x(t) - x(t - \Delta t)) / \Delta t$.
   - Bat/ball trackers maintain strictly forward causal state (never bidirectional smoothing or look-ahead interpolation).
   - Feature normalization scalers are fitted on `train` (and calibrated on `validation`) only—never per-clip future statistics and never `test`.
3. **Causal Sequence Modeling:**
   - Temporal encoders use strictly left-padded causal 1D convolutions (Causal TCN), unidirectional GRU, or strictly causal attention masks.
4. **Missing Modalities & Honest Abstention:**
   - Missing cameras, occluded poses, or dropped bat/ball tracks are encoded via explicit per-step quality masks (`masks[modality] in [0, 1]`), never silent zero-filling without masks.
   - If pose coverage falls below `quality_gates.min_pose_coverage` (`0.5` in [configs/rubric_v1.yaml](../configs/rubric_v1.yaml)) or sync uncertainty exceeds `max_sync_uncertainty_ms` (`40.0` ms), PitchLab surfaces warnings or returns `insufficient_evidence` / `out_of_distribution`.
5. **Verification:** Causality is tested bit-for-bit: perturbing any frame at $t \ge t_{\text{cutoff}}$ must produce identical pre-contact features and predictions.

---

## 12. Player-Disjoint Split Policy

To ensure evaluation measures generalization to **unseen batters**, PitchLab enforces strict zero-leakage isolation via `assert_player_disjoint_splits` in [cricketlab/splits.py](../cricketlab/splits.py):

- **Zero cross-split overlap** across `train`, `validation`, and `test` for all five identity keys:
  1. `player_id`
  2. `session_id`
  3. `action_id`
  4. `video_id`
  5. `sha256` (raw video file byte digest—catches renamed or re-imported duplicate clips)
- **Partition Fit Boundaries:** Feature scalers, temperature/Platt calibrators, Deep k-NN OOD thresholds (`95th` percentile), and UMAP projections are fitted strictly on `train`/`validation` partitions and frozen before touching `test`.
- **Minimum Requirements (`check-data`):**
  - At least 3 distinct players to construct `train` / `validation` / `test` splits (`assign_player_disjoint_splits`).
  - Every training action must have a non-null `bat_ball_contact` timestamp.
  - At least 2 distinct technique levels (`0`, `1`, `2`) represented across training players, and at least `max(6, ood_k + 1)` training actions.
  - Zero actions with `consent_status == "withdrawn"`.

---

## 13. Privacy, Consent & Source Licensing Requirements

1. **Pseudonymized Identifiers:** Always assign opaque IDs (`P001`, `S001`, `V001`) in manifests. Maintain any mapping from real player names to `player_id` offline outside the repository.
2. **Explicit Consent Tracking:**
   - For original academy/net recordings, obtain documented participant consent (or guardian consent for minors) and record `player.consent_status = "consented"`, `session.consent_verified = true`, and explicit `player.permitted_use`.
   - If a participant withdraws consent, set `consent_status = "withdrawn"` and purge raw video files; `check-data` automatically blocks any manifest containing withdrawn records.
3. **Online / Public Footage Governance:**
   - When collecting online coaching, nets, or broadcast clips for research/development, record source provenance (`source_url` and `license_note` in your cutlist / `ActionRecord.notes`), respect platform terms and copyright restrictions, and do not redistribute copyrighted raw clips in public repositories (`data/` and `artifacts/` raw media remain local).
4. **No PII in Logs or Telemetry:** Do not put personal contact info, emails, or real names in `notes`, `rationale`, or `reviewer_id` (use role IDs like `coach_01`, `annotator_02`).
