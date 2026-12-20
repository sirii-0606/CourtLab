# PitchLab — Pre-Contact Cricket Batting Prediction & Video Analysis

PitchLab is a research prototype for **predicting execution quality before bat–ball contact** and studying how movement patterns relate to execution within and across batters. It estimates poor, acceptable and good execution separately from contact success and shot type. The current pilot tests the workflow. Reliable prediction on unseen batters remains an open research question.

## Documentation

- [Feasibility review and saved holdout findings](docs/review/README.md) summarizes the completed real-video pilot, failed evidence criteria and changes made after evaluation.

- [Research workflow and pilot findings](docs/RESEARCH_WORKFLOW.md) covers the current review round, eligibility checks, validation-only commands and conditions for opening a fresh holdout.

- [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) — Current research proposal, study design safeguards (earliest plausible contact boundary, blinded two-reviewer pilot, 0–2 MAE with player-cluster CIs, within- vs. across-batter movement deviations), and 5-stage decision gates (paired with [configs/research_protocol_v1.yaml](configs/research_protocol_v1.yaml)).
- [Batter retraining handoff](docs/BATTER_RETRAIN_HANDOFF.md) covers the 106-clip cohort, isolated DINOv3 candidates, resumable 60-clip comparison and manual preview.

- [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) — Canonical `ActionRecord`, `PredictionRecord`, and `ReviewAudit` schemas, causality policy, player-disjoint split isolation, and privacy/consent rules.
- [docs/COACH_RUBRIC_V1.md](docs/COACH_RUBRIC_V1.md) — Coach rubric v1.0 grading definitions (`0 Poor` / `1 Acceptable` / `2 Good` / `Unknown`), 5 technique attributes, 7 shot families, Contact boundaries, and double-annotation Cohen's kappa adjudication workflow.
- [docs/STANDARD_ANNOTATION_RUBRIC_KIT.md](docs/STANDARD_ANNOTATION_RUBRIC_KIT.md) — Shot-by-shot standard annotation checklists (`configs/rubric_shot_specific_v1.yaml`), contact decision tree, cutlist template (`data/templates/cutlist_template.csv`), and curated online cricket dataset catalog (Wikimedia Commons, Hugging Face `rokmr/cricket-shot`, GitHub `CricShot10k`, Roboflow Universe, Kaggle).
- [docs/DATA_COLLECTION_AND_ANNOTATION_GUIDE.md](docs/DATA_COLLECTION_AND_ANNOTATION_GUIDE.md) — End-to-end operational playbook for collecting online or dual-camera cricket videos, slicing clips, annotating in the web studio, auditing real footage, and training/ablating GPU bundles.

## Core Capabilities

- **Strict Pre-Contact Causal Forecasting**: Slices video prefixes strictly before `bat_ball_contact` (`t < t_c - H` and `t < t_c` across `500 / 300 / 200 / 100 ms` horizons) and enforces causal tracking, causal backward-difference biomechanics, and strictly left-padded Causal 1D TCN convolutions.
- **Complete Technique & Independent Multi-Task Heads**:
  - **Technique Quality (P0)**: Ordinal 3-class CORAL head (`poor`, `acceptable`, `good` + headline Good vs Bad score) and 5 coach rubric attribute heads (`head_stability`, `footwork_stride`, `balance_alignment`, `backlift_bat_path`, `body_rotation`).
  - **Contact Success (P0)**: Separate 4-class forecast (`clean`, `edge`, `miscued`, `miss`).
  - **Shot-Type Context (P1)**: 7-class taxonomy (`cover_drive`, `straight_drive`, `cut`, `pull`, `defensive`, `flick`, `other`).
  - **Scoring Outcome (P2 — optional)**: Deferred multi-class head (`--enable-outcome-head`) for when field/match context is available.
  - **Input-Quality Gate, OOD & Comparable Actions**: Explicit modality-quality masks (never silent zero-fill), leave-one-out 128D Deep k-NN OOD abstention, and top-5 comparable training actions.
- **Multimodal Vision Extractors**:
  - **SAM 3D Body** (`facebook/sam-3d-body-dinov3`, frozen): MHR70 3D joints, mesh silhouettes, and causal cricket biomechanics (elbow/knee flexion & angular velocity, head displacement, shoulder-hip coil, wrist path, stride & balance proxy).
  - **Causal Bat & Ball Tracking**: Pluggable detector/tracker (`MockCricketDetector` + `RealCricketDetector` with SSDLite320 and optional fine-tuned YOLO bat/ball weights) computing bat angle/path, ball velocity, bounce cue, and time-to-contact proxy.
  - **DINOv3 Visual Branch** (`facebook/dinov3-vitb16-pretrain-lvd1689m`, frozen, `--enable-dino`): Explicitly toggleable for Baselines 0–5 ablation against SAM 3D Body's internal visual backbone.
- **Synchronized Video Analysis & Manual Annotation Studio**:
  - FastAPI backend + zero-build web dashboard (`web/`) featuring:
    - **Held-Out Evaluation & Ablations**: Side-by-side Front + Side video overlays, rolling pre-contact prediction timeline, biomechanics traces, and multi-horizon Baselines 0–5 comparison.
    - **Analyze New Clip**: Upload dual-view or single-view MP4 footage for rolling pre-contact causal inference.
    - **Annotate Clips Studio**: Keyboard-driven manual annotation workspace (`Space` play/pause, `ArrowLeft`/`ArrowRight` frame step, `C` mark `bat_ball_contact`, `Ctrl+Enter` save & next) with synchronized Front + Side playback, nullable phase event capture, 5-attribute coach rubric grading, live inter-rater Cohen's kappa summary, and append-only `review_audit.jsonl` tracking.

## Quickstart (Local Pilot & Dashboard)

```powershell
python -m pip install -r requirements.txt
python -m cricketlab demo-setup --output artifacts/cricket-pilot
python -m cricketlab serve --open
```

Or double-click [Start PitchLab.cmd](Start%20PitchLab.cmd) on Windows to open `http://127.0.0.1:8765/`. Open the **Annotate Clips** tab (or pass `PITCHLAB_ANNOTATION_MANIFEST=path/to/manifest.jsonl`, with legacy `CRICKETLAB_ANNOTATION_MANIFEST` fallback) to annotate imported cricket clips directly in the browser.

Environment overrides (`PITCHLAB_*` preferred; legacy `CRICKETLAB_*` fallbacks remain supported): `PITCHLAB_ARTIFACTS_DIR`, `PITCHLAB_JOBS_DIR`, `PITCHLAB_BUNDLE`, `PITCHLAB_ANNOTATION_MANIFEST`, `PITCHLAB_EXAMPLE_DIR`, and `PITCHLAB_BACKEND_URL`.

## Using the batting studio

[Start PitchLab DINOv3.cmd](Start%20PitchLab%20DINOv3.cmd) opens the optional WSL GPU workspace on port 8778 using the locally trained full model in `artifacts/cricket-real-pilot-84/ablations/full_model.joblib`. The regular launcher uses the demo pilot by default. Saved benchmarks show the backend used for evaluation independently of the upload model.

- Upload one batting clip or a synchronized pair and click **Analyze shot**. Impact is automatic. Annotation is a separate training workflow.
- **Final result** shows a pre-impact technique estimate. The general score is P(good) + 0.5 × P(acceptable), with a 50% decision threshold. A shot type requires at least 50% support and a 15 percentage point lead. These are display rules, not measured accuracy.
- **Batter ID** is optional. Reuse a unique ID and the same view and handedness for at least three distinct earlier uploads. The app compares movement medians locally. It never infers identity or treats a difference from the usual stance as an error. Anonymous clips stay separate. Use consistent camera framing.
- A personal estimate requires five eligible same-batter reviewed training examples within the model’s similarity cutoff. It averages ordinal technique scores and reports clean contact separately. It applies only to unassigned queries. Existing pilot references lack verified player history, so the general estimate remains experimental. Uploads never automatically retrain the model.
- **Replay** runs separately after the forecast. A change in ball direction near the bat can suggest contact. The video tracker cannot verify the sweet spot or runs. A boundary can come off an edge. Future real auto-annotation leaves unverified technique and contact unknown.
- The optional DINOv3 replay classifier ranks two possibilities from a fixed striker crop before and after estimated impact. It requires a side upload and a matching `<bundle-stem>.replay.npz`. Fit with `python -m scripts.fit_followthrough --enable-dino --bundle artifacts/cricket-real-pilot-84/ablations/full_model.joblib --splits data/hf_cricketshot_full/splits --output artifacts/cricket-real-pilot-84/ablations/full_model.replay.npz` in the real environment. It used 53/58 train clips and ranked the archive class first on 4/12 usable validation clips (one unavailable). The replay alternatives are exploratory. They never enter forecast inputs.
- Switch to earlier forecasts or enable **Batter box** to check tracking. The pilot uses automated draft labels and its predictions are experimental.
- With standalone DINOv3 enabled, **Visual heatmap** displays relative feature magnitudes for the current crop. Similarity compares consecutive visible crops, and the gated weight describes feature fusion. Neither measures correctness or attention.
- The sample button prefers the explicitly prepared local `runs/dino-example` output and otherwise uses an available evaluation replay. Only use a clip suitable for sharing with dashboard viewers. The following command prepares the example when the test set and bundle are present.

```bash
bash scripts/run_real_wsl.sh infer --bundle artifacts/cricket-real-pilot-84/ablations/full_model.joblib --side data/analysis_testset/videos/cover/AT_COVER_01.mp4 --action-id AT_COVER_01 --output runs/dino-example
```

Extractor version 4 associates people with the detected bat and prior track, and masks the standalone visual branch when the player is missing. Rebuild features and fit fresh bundles on reviewed training and validation data before comparing accuracy. Older bundles can still be inspected experimentally.

## Organized cricket clips

The local [clip library and manual testing guide](data/cricket_clips/README.md) contains 58 training, 13 validation, 13 pilot benchmark and 60 external upload-test clips, organized by archive shot class with review-ready JSONL manifests. Archive identities and draft labels require verification before formal player-disjoint training or evaluation.

## CLI Workflow

| Command | Purpose |
| :--- | :--- |
| `python -m cricketlab demo-setup` | Generate a player-disjoint dual-camera synthetic cricket pilot set, train a causal TCN, run multi-horizon evaluation + Baselines 0–5 ablations, and export dashboard telemetry. |
| `python -m cricketlab export-schemas` | Export JSON Schemas for `ActionRecord`, `PredictionRecord`, and `ReviewAudit` to `data/schemas/`. |
| `python -m cricketlab slice-video --source ... --output ... --start ... --end ...` | Cut a single batting sub-clip from a raw video while preserving FPS and resolution (`>= 6` frames). |
| `python -m cricketlab import-cutlist --cutlist ... --output-dir ... --manifest ...` | Batch-slice a CSV/JSONL cutlist, merge paired `front` + `side` views per `action_id` (or keep single-view clips), and upsert into a manifest. |
| `python -m cricketlab import-folder --folder ... --manifest ... --player-id ... --session-id ...` | Scan a directory of already-trimmed MP4 clips (auto-pairing `*_front.mp4` + `*_side.mp4` or registering standalone clips) into an annotation-ready manifest. |
| `python -m cricketlab ingest ...` | Validate video metadata/consent and register one paired front/side (or single-view) MP4 action into a manifest. |
| `python -m cricketlab export-cvat --manifest ... --output ...` | Export action metadata and event placeholders in CVAT-friendly JSON for optional bat/ball bounding-box labeling. |
| `python -m cricketlab sync-check --manifest ...` | Audit dual-camera offset, uncertainty, FPS alignment, and monotonic timestamps. |
| `python -m cricketlab audit-footage --manifest ... --output ... --backend mock\|real` | Measure per-action p50/p95 latency, pose/bat/ball coverage by view, sync warnings, and extraction failures; saves pre-contact/contact inspection JPEGs and `audit_report.json`. |
| `python -m cricketlab split-manifest --manifest ... --output-dir ...` | Filter approved/usable actions and partition strictly by `player_id` into `train.jsonl`, `validation.jsonl`, and `test.jsonl`. |
| `python -m cricketlab check-data --train ... --val ... --test ... [--check-reencodes]` | Enforce player/session/action/video/SHA-256 split isolation, consent, earliest contact timestamps, unreferenced-miss counts, view balance, and optional re-encoded duplicate screening. |
| `python -m cricketlab pilot-report --audit-file ... [--manifest ...]` | Compute Stage 1 blinded pilot reliability (quadratic weighted κ, contact/shot κ, contact timing deltas), per-action disagreement table, pass/fail gates, and optional Stage 2 ICC sample-size estimate. |
| `python -m cricketlab train ...` | Train a causal multimodal bundle (`--backend mock\|real`, `--temporal-encoder tcn\|pooled_mlp\|gru\|transformer`, `--enable-dino`, `--fusion-mode gated\|concat`). |
| `python -m cricketlab evaluate ...` | Score held-out players across `500 / 300 / 200 / 100 ms` horizons with 0–2 expected-grade & argmax MAE, confusion matrices, Macro F1, weighted Cohen's kappa, Brier, ECE, player bootstrap CIs, explicit abstention lists, and optional frame telemetry. |
| `python -m cricketlab ablate ... --validation-only --enable-dino --protocol configs/research_protocol_v1.yaml` | Select on validation without reading a test file. Standalone DINOv3 experiments require the flag. Supply a separate test manifest and omit validation-only for paired evaluation. |
| `python -m cricketlab movement-analysis --manifest ... --output ...` | Run RQ2 within-batter vs. across-batter pre-impact movement deviation analysis with sparsity/inconclusive gating, leave-one-batter-out sensitivity, cross-session persistence, and deviation plots. |
| `python -m cricketlab infer --bundle ... --front f.mp4 --side s.mp4 --output ...` | Run rolling causal pre-contact prediction and telemetry export on new footage (supports dual-view or single-view). |
| `python -m cricketlab review ...` | Append a versioned coach correction/adjudication to `review_audit.jsonl`. |
| `python -m cricketlab serve --open` | Launch the FastAPI server and PitchLab Video Analysis & Manual Annotation Studio. |

For pre-contact inference, supply a verified impact timestamp with `--contact-ms` when available. Otherwise PitchLab estimates it offline. If impact cannot be located, inference stops without issuing a verdict. The scoring pass uses only frames strictly before impact and excludes the exact cutoff at each horizon.

Standalone evaluation requires a bundle containing player, session, action, video and SHA-256 identities for training and validation. Rebuild older bundles before evaluation. They remain usable for inference.

## Real-Video GPU Setup (Ubuntu / WSL + CUDA)

Install Meta's pinned SAM 3D Body checkout and `requirements-real.txt` using [scripts/setup_real_wsl.sh](scripts/setup_real_wsl.sh), authenticate with `hf auth login` for `facebook/sam-3d-body-dinov3` (and optionally `facebook/dinov3-vitb16-pretrain-lvd1689m`), then invoke via [scripts/run_real_wsl.sh](scripts/run_real_wsl.sh):

```bash
bash scripts/setup_real_wsl.sh
bash scripts/run_real_wsl.sh audit-footage --backend real \
  --manifest data/real_pilot/manifests/unlabeled.jsonl \
  --output runs/audits/real_gpu_audit
bash scripts/run_real_wsl.sh train --backend real \
  --train data/real_pilot/manifests/train.jsonl \
  --val data/real_pilot/manifests/validation.jsonl \
  --test data/real_pilot/manifests/test.jsonl \
  --bundle runs/pitchlab-real-v1.joblib \
  --feature-cache runs/cricket-cache
```

Pass `--yolo-weights path/to/cricket-bat-ball.pt` to activate custom YOLO bat & ball detection, and `--enable-dino` to ablate the standalone DINOv3 branch. See [docs/DATA_COLLECTION_AND_ANNOTATION_GUIDE.md](docs/DATA_COLLECTION_AND_ANNOTATION_GUIDE.md) for the complete collection-to-training workflow.

## Verification

```powershell
python -m unittest discover -s tests -v
npm run test:ui
```

See [deploy/README.md](deploy/README.md) for Vercel + Modal Cloud GPU deployment and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream model licenses.
