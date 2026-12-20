# Repository instructions — PitchLab

Build and maintain **PitchLab**, a multimodal pre-contact cricket batting prediction and synchronized video analysis platform, following [README.md](README.md). Keep ingestion, synchronization, annotation, detection, tracking, pose, visual features, causal temporal modeling, training, evaluation, inference, API, and dashboard modular. Preserve identical CLI and artifact contracts across deterministic `mock` and `real` GPU backends.

## Strict Causality & Data Governance Rules

- **Pre-contact causality is non-negotiable:** No frame at or after annotated `bat_ball_contact` may enter any pre-contact model input, tracker state, temporal smoothing filter, or normalization pass. Use backward finite differences (`(x(t) - x(t - dt)) / dt`) and strictly left-padded causal convolutions / causal attention masks only.
- **Atomic unit of data:** One batting action (`action_id`) linking synchronized `front` and `side` camera videos (`CameraAsset`), synchronization offset + uncertainty, nullable phase events, and versioned labels.
- **Player-disjoint splits:** Never allow the same `player_id`, `session_id`, `action_id`, `video_id`, or source video SHA-256 across `train`, `validation`, and `test`. Fit all scalers, calibrators, OOD thresholds, and UMAP projections on training/validation partitions only—never test.
- **Separate multi-task outputs:** Predict **technique quality** (ordinal `0: poor`, `1: acceptable`, `2: good` + per-attribute scores + headline good-vs-bad score), **contact success** (`miss`, `edge`, `miscued`, `clean`), **shot type** (`cover_drive`, `straight_drive`, `cut`, `pull`, `defensive`, `flick`, `other`), and optional **scoring outcome** (Phase 6) via separate heads. Mask `unknown` labels in loss; never coerce `unknown` to class `0`.
- **Missing modalities & honest abstention:** Represent missing cameras, occluded poses, or dropped bat/ball tracks via explicit modality quality masks (never silent zero-filling without masks). Expose `input_quality`, Deep k-NN OOD distance, and `insufficient_evidence` / `out_of_distribution` abstention statuses.
- **Frozen backbones & DINOv3 ablation:** Keep SAM 3D Body (`facebook/sam-3d-body-dinov3`) and optional DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m`) frozen initially. Keep standalone DINOv3 behind `--enable-dino` so player-held-out ablations (Baselines 0–5) verify whether it improves on SAM 3D Body's internal visual backbone.
- **Versioned coach reviews:** Coach corrections are appended to `review_audit.jsonl` with reviewer ID and rationale; corrections never automatically retrain production bundles.

## Acceptance Checks

- Run schema validation, dual-camera synchronization monotonicity, strict bit-for-bit pre-contact causality (perturbing frames `>= t_cutoff` must not change outputs), player-disjoint split leakage, missing-modality mask handling, deterministic mock E2E multi-horizon training/evaluation/ablation, FastAPI endpoint tests, and dashboard UI syntax/unit checks.
- Report deterministic mock verification and real-video GPU audits separately. Audit pose visibility, bat/ball track continuity, sync uncertainty, and per-horizon latency before claiming real-footage results.
