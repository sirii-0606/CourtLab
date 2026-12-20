# PitchLab Data Collection & Manual Annotation Playbook

This step-by-step operational guide takes you from raw cricket batting footage (online single-view clips or synchronized dual-camera academy/nets recordings) through manual annotation, data-quality auditing, real-video GPU training, and Baselines 0–5 ablation.

Reference documents used alongside this guide:

- [docs/DATA_DICTIONARY.md](DATA_DICTIONARY.md) — Entity schemas, causality bounds, player-disjoint splits, and consent rules.
- [docs/COACH_RUBRIC_V1.md](COACH_RUBRIC_V1.md) — Operational grading criteria for Technique `0/1/2/unknown`, 5 attributes, 7 shot families, Contact boundaries, and double-annotation kappa targets.
- [configs/rubric_v1.yaml](../configs/rubric_v1.yaml) — Machine-readable task labels and quality gates.

---

## Step 1: Collect Cricket Batting Footage

PitchLab supports **both dual-view (`front` + `side`) and single-view (`front` or `side`)** clips via explicit modality-quality masks. Collect clips across **distinct batters** (`player_id`) so held-out test evaluation measures generalization to unseen players.

### 1.1 Online Footage (Broadcast, YouTube Coaching & Match Clips)

When curating publicly available online videos for research/development:

- **Target camera viewpoints:**
  - `front`: Bowler's-end / sightscreen view (standard broadcast pitch camera or behind-bowler coaching camera) showing head alignment over off-stump, line, and bat face angle.
  - `side`: Square-leg / point side-on coaching camera showing stride length, front-foot plant, backlift height, and hip-shoulder weight transfer.
- **Clip framing checklist:**
  - Batter's full body (head to boots) visible from `stance` through `bat_ball_contact`.
  - Stable camera (avoid heavy mid-delivery zoom pans or broadcast cuts before contact).
  - Minimum `>= 30 FPS` (prefer `60 FPS` coaching slow-motion or high-frame-rate uploads) and at least `720p` (prefer `1080p`).
  - Include at least **1.0–1.5 seconds before bat-ball contact** (so `500 ms` pre-contact windows have sufficient context) and **0.5 seconds after contact** (so annotators can verify `contact_class` accurately).
- **Governance:** Assign pseudonymized IDs (`P001`, `P002`, ...) and record `source_url` and `license_note` in your cutlist. Keep raw copyrighted clips local under `data/` (never commit copyrighted media to git).

### 1.2 Original Synchronized Dual-Camera Capture Protocol (Academy & Nets)

For highest accuracy on `front` + `side` dual-view fusion, capture new sessions with two tripod-mounted cameras:

| Setting | Target Specification | Why It Matters |
| :--- | :--- | :--- |
| **Frame Rate** | `>= 60 FPS` (constant frame rate, disable auto low-light FPS drop) | Keeps `100 ms` horizon quantization tight (`16.7 ms/frame`) and reduces bat/ball motion blur. |
| **Resolution** | `1080p` (`1920x1080`), H.264 MP4 | Crisp pose keypoints and small-object ball/bat visibility without excessive decode overhead. |
| **Shutter Speed** | Fast manual shutter (`1/500 s` – `1/1000 s` outdoors; `>= 1/250 s` indoors) | Prevents bat-blade smearing and streaking cricket balls. |
| **Mounting** | Rigid tripods at waist-to-chest height; lock exposure & focus | Eliminates handheld jitter and focus hunting during delivery. |
| **Camera Angles** | **Front**: behind bowler/sightscreen (behind protective netting). **Side**: square-leg or point, ~90° orthogonal to pitch axis, full crease + batter visible. | Front captures line/head-over-ball; Side captures stride length, balance, and bat swing plane. |
| **Sync Cue** | Trigger a **visible LED/phone flash or sharp hand-clap** visible in both cameras at the start (and end for long sessions) of every recording | Lets you compute `offset_ms = t_front_cue - t_side_cue` with `uncertainty_ms <= 16.7 ms` (well below the `40.0 ms` quality gate). |
| **Consent** | Documented player/guardian consent before recording | Set `consent_status = "consented"` and track pseudonymized `player_id`. |

### 1.3 Recommended Target Dataset Size

- **Pilot real-video milestone:** 10–15 independent players, 150–300 annotated actions (at least 3 players in `test`, 2–3 in `validation`, and remaining in `train`), covering all three technique levels (`0`, `1`, `2`) and main shot families.
- **Scale milestone:** 30+ independent players, 600–1,500+ actions with 20–30% double-annotated overlap.

---

## Step 2: Slice & Register Actions into a Manifest

PitchLab provides three CLI workflows to turn raw videos into schema-validated `ActionRecord` JSONL manifests ready for annotation.

### Option A: Single-Clip Slicing (`slice-video`)

Extract one trimmed action clip preserving FPS and dimensions (validates `start < end` and `>= 6` decoded frames):

```bash
python -m cricketlab slice-video \
  --source data/raw_downloads/session_01_side.mp4 \
  --output data/real_pilot/raw/P001/S01/P001_S01_A001/side.mp4 \
  --start 12.40 \
  --end 15.20
```

### Option B: Batch Slicing from a Cutlist (`import-cutlist`) — Recommended for Long Videos

Create a CSV (or JSONL) cutlist listing every delivery window in your long match/net recordings. Rows sharing the same `action_id` with `camera_view = front` and `camera_view = side` are **automatically merged into one dual-camera `ActionRecord`**; single-row actions are imported cleanly as **single-view actions**.

Example `data/real_pilot/cutlist.csv`:

```csv
action_id,player_id,session_id,camera_view,source_video,start_sec,end_sec,contact_sec,offset_ms,shot_type,handedness,skill_band,source_url,license_note
P001_S01_A001,P001,S01,front,../raw_downloads/p001_front.mp4,10.0,12.8,11.65,0.0,cover_drive,right,advanced,https://example.com/clip1,academy_consented
P001_S01_A001,P001,S01,side,../raw_downloads/p001_side.mp4,10.04,12.84,,40.0,cover_drive,right,advanced,https://example.com/clip1,academy_consented
P002_S01_A001,P002,S01,side,../raw_downloads/yt_nets_02.mp4,42.5,45.0,44.10,,pull,left,intermediate,https://youtube.com/watch?v=...,research_only
```

Notes on cutlist columns:
- **Required:** `action_id`, `player_id`, `session_id`, `camera_view` (`front` or `side`), `source_video`, `start_sec`, `end_sec`.
- **Optional:** `contact_sec` (source-video timestamp inside `[start_sec, end_sec]`, or clip-relative seconds), `offset_ms`, `shot_type`, `handedness`, `skill_band`, `source_url`, `license_note`.
- Re-running `import-cutlist` updates existing `action_id` entries cleanly without creating duplicates.

Run batch import:

```bash
python -m cricketlab import-cutlist \
  --cutlist data/real_pilot/cutlist.csv \
  --output-dir data/real_pilot \
  --manifest data/real_pilot/manifests/unlabeled.jsonl
```

Sliced clips are saved to `data/real_pilot/raw/<player_id>/<session_id>/<action_id>/<view>.mp4` with portable relative paths stored in `data/real_pilot/manifests/unlabeled.jsonl`.

### Option C: Import a Folder of Already-Trimmed Clips (`import-folder`)

If you already cut individual MP4 clips into a folder, name paired dual-view clips `<stem>_front.mp4` and `<stem>_side.mp4` (or leave standalone `.mp4` files for single-view clips) and run:

```bash
python -m cricketlab import-folder \
  --folder data/trimmed_p003 \
  --manifest data/real_pilot/manifests/unlabeled.jsonl \
  --player-id P003 \
  --session-id S03 \
  --default-view side \
  --handedness right \
  --skill-band intermediate
```

> You can also register an individual pre-trimmed action directly via `python -m cricketlab ingest --manifest ... --action-id ... --player-id ... --session-id ... --front ... --side ...`.

---

## Step 3: Manual Annotation in the PitchLab Web Studio

### 3.1 Launch the **Annotate Clips** Studio

Start the FastAPI dashboard and open it in your browser (or double-click `Start PitchLab.cmd` on Windows):

```bash
python -m cricketlab serve --open
```

To point the **Annotate Clips** tab directly at your custom manifest on startup, set `PITCHLAB_ANNOTATION_MANIFEST` (legacy `CRICKETLAB_ANNOTATION_MANIFEST` is also supported as a fallback) before launching:

```powershell
# PowerShell
$env:PITCHLAB_ANNOTATION_MANIFEST = "data/real_pilot/manifests/unlabeled.jsonl"
python -m cricketlab serve --open
```

```bash
# Bash / WSL
PITCHLAB_ANNOTATION_MANIFEST=data/real_pilot/manifests/unlabeled.jsonl python -m cricketlab serve --open
```

You can also switch manifests at any time inside the UI: click **Annotate Clips** in the left sidebar (`#annotate`), enter any workspace `.jsonl` path (e.g., `data/real_pilot/manifests/unlabeled.jsonl`) into the **Load Manifest** box at the top right, and click **Load Manifest**.

### 3.2 Keyboard-Driven Annotation Workflow

Inside the **Annotate Clips** studio:

1. **Filter & Select:** Use the queue filter (`All` / `Pending` / `Approved`) or search box to pick the next clip.
2. **Scrub Synchronized Front + Side Video:**
   - `Space` — Play / Pause synchronized playback (`0.25x`, `0.5x`, `1x` speed buttons).
   - `ArrowLeft` / `ArrowRight` — Step backward / forward one frame (`~33 ms`).
   - Watch the live millisecond readout (`0 ms / ... ms`) in the top right of the player.
3. **Mark Nullable Phase Events:**
   - Pause on the **earliest frame of bat-ball contact** (or closest pass on a `miss`) and press **`C`** (or click **Mark Bat-Ball Contact (C)**).
   - Optionally mark `stance`, `trigger`, `backlift_start`, `backlift_peak`, `stride_start`, `front_foot_plant`, `followthrough_end`, and `action_end` by clicking their capture buttons at the corresponding frames. Click any recorded timestamp chip to jump back to it, or click `×` to clear it to `null`.
4. **Apply [COACH_RUBRIC_V1.md](COACH_RUBRIC_V1.md):**
   - Grade **Technique Quality (Overall)** (`0 — Poor`, `1 — Acceptable`, `2 — Good`, or `Unknown`).
   - Grade the **5 Technique Rubric Attributes** (`head_stability`, `footwork_stride`, `balance_alignment`, `backlift_bat_path`, `body_rotation`; leave occluded attributes `Unknown`).
   - Set **Contact Success** (`clean`, `edge`, `miscued`, `miss`, `unknown`), **Shot Type**, **Delivery Context** (`line`, `length`, `pace_category`), and optional **Outcome**.
   - Enter your `Reviewer ID` (e.g., `coach_01`) and a brief **Coaching Rationale**, set **Review Status** to `approved` (or `rejected` for unusable clips), and press **`Ctrl+Enter`** (**Save & Next**).
5. **Versioned Audit & Inter-Rater Agreement:**
   - Every save atomically updates the manifest and appends a versioned `ReviewAudit` record to `runs/cricket-jobs/review_audit.jsonl`.
   - For the 20–30% double-annotated overlap, have a second reviewer (`coach_02`) grade the same clips; the header badge (`Agreement: ...` powered by `GET /api/annotation/agreement`) displays live quadratic weighted Cohen's kappa for technique and unweighted kappa for contact and shot type.

### 3.3 Optional CVAT Bat / Ball Bounding-Box Labeling

If you want to fine-tune a custom YOLO bat & ball detector (`--yolo-weights`) on your real footage:

```bash
python -m cricketlab export-cvat \
  --manifest data/real_pilot/manifests/unlabeled.jsonl \
  --output data/real_pilot/cvat_tasks.json
```

Label `batter`, `bat`, and `ball` boxes/tracks in CVAT, then parse exported CVAT JSON updates with `cricketlab.annotation.import_cvat_annotations(cvat_json_path)` and train your YOLO weights with Ultralytics.

---

## Step 4: Pre-Training Audits & Player-Disjoint Splits

Before training any model, run all four governance and footage-quality gates. Always report **deterministic mock verification** and **real-video GPU audits** separately.

### 4.1 Check Dual-Camera Synchronization (`sync-check`)

```bash
python -m cricketlab sync-check \
  --manifest data/real_pilot/manifests/unlabeled.jsonl \
  --output runs/audits/sync_report.json
```

Verify `uncertainty_ms <= 40.0`, `verified: true` for dual-view actions, and no large FPS mismatches.

### 4.2 Audit Pose, Bat/Ball Coverage & Latency (`audit-footage`)

Run a quick pipeline sanity check (`--backend mock`) or a **real GPU footage audit** (`--backend real` via WSL/CUDA):

```bash
# Deterministic mock check (pipeline & file integrity only)
python -m cricketlab audit-footage \
  --manifest data/real_pilot/manifests/unlabeled.jsonl \
  --output runs/audits/mock_audit \
  --backend mock

# Real-video GPU audit (SAM 3D Body + RealCricketDetector + optional YOLO)
bash scripts/run_real_wsl.sh audit-footage \
  --manifest data/real_pilot/manifests/unlabeled.jsonl \
  --output runs/audits/real_gpu_audit \
  --backend real \
  --yolo-weights models/cricket-bat-ball.pt
```

Inspect `runs/audits/real_gpu_audit/audit_report.json` and the saved `inspection_frames/<action_id>/*_precontact.jpg` & `*_contact.jpg` images:
- Confirm `audit_scope` is `"real_video_gpu_audit"` (never conflate with `"deterministic_mock_verification"`).
- Check `latency_ms.p50` / `latency_ms.p95`, `pose_coverage_by_view` (target `>= 0.50` per `quality_gates.min_pose_coverage`), `bat_coverage_by_view`, `ball_coverage_by_view`, and `extraction_failure_rate`.

### 4.3 Create Player-Disjoint Splits (`split-manifest`)

Filter approved/usable actions and partition strictly by `player_id` into `train.jsonl`, `validation.jsonl`, and `test.jsonl` (requires at least 3 distinct players):

```bash
python -m cricketlab split-manifest \
  --manifest data/real_pilot/manifests/unlabeled.jsonl \
  --output-dir data/real_pilot/manifests \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --seed 42
```

### 4.4 Enforce Split Isolation & Readiness (`check-data`)

```bash
python -m cricketlab check-data \
  --train data/real_pilot/manifests/train.jsonl \
  --val data/real_pilot/manifests/validation.jsonl \
  --test data/real_pilot/manifests/test.jsonl
```

Confirm `"training_ready": true` and `"blockers": []`. This enforces zero overlap across splits for `player_id`, `session_id`, `action_id`, `video_id`, and file `sha256`, verifies consent, checks `bat_ball_contact` timestamps, and confirms multi-class coverage.

---

## Step 5: Real-Video GPU Training, Evaluation & Baselines 0–5 Ablation

### 5.1 One-Time Ubuntu / WSL + CUDA Environment Setup

1. Place the pinned Meta SAM 3D Body checkout in `.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94/`.
2. Provision the GPU environment and verify CUDA + imports (`cricketlab`, `sam_3d_body`, `DINOv3ViTModel`, `ultralytics`):
   ```bash
   bash scripts/setup_real_wsl.sh
   ```
3. Authenticate with Hugging Face for gated model weights (`facebook/sam-3d-body-dinov3` and optional `facebook/dinov3-vitb16-pretrain-lvd1689m`):
   ```bash
   ~/.venvs/sam3d-pilot/bin/hf auth login
   ```

### 5.2 Train a Real-Video Causal Multimodal Bundle

Keep SAM 3D Body frozen initially and cache extracted features under `--feature-cache` so subsequent epochs and ablations reuse features without recomputing GPU vision passes:

```bash
# Baseline 5 (SAM 3D Body Pose + Bat/Ball tracks, without standalone DINOv3)
bash scripts/run_real_wsl.sh train --backend real \
  --train data/real_pilot/manifests/train.jsonl \
  --val data/real_pilot/manifests/validation.jsonl \
  --test data/real_pilot/manifests/test.jsonl \
  --bundle runs/pitchlab-real-base.joblib \
  --feature-cache runs/real-feature-cache \
  --temporal-encoder tcn \
  --fusion-mode gated \
  --yolo-weights models/cricket-bat-ball.pt \
  --epochs 40 \
  --overwrite

# Full Model (+ standalone frozen DINOv3 visual branch via --enable-dino)
bash scripts/run_real_wsl.sh train --backend real \
  --train data/real_pilot/manifests/train.jsonl \
  --val data/real_pilot/manifests/validation.jsonl \
  --test data/real_pilot/manifests/test.jsonl \
  --bundle runs/pitchlab-real-dino.joblib \
  --feature-cache runs/real-feature-cache \
  --temporal-encoder tcn \
  --fusion-mode gated \
  --enable-dino \
  --yolo-weights models/cricket-bat-ball.pt \
  --epochs 40 \
  --overwrite
```

### 5.3 Multi-Horizon Held-Out Evaluation (`evaluate`)

Evaluate on unseen test players across `500 / 300 / 200 / 100 ms` pre-contact horizons (reporting Macro F1 with 95% player-bootstrap CIs, quadratic weighted Cohen's kappa, Brier score, ECE, OOD/abstention rates, and dashboard telemetry):

```bash
bash scripts/run_real_wsl.sh evaluate \
  --manifest data/real_pilot/manifests/test.jsonl \
  --bundle runs/pitchlab-real-base.joblib \
  --output runs/eval-real-base \
  --collect-telemetry
```

### 5.4 Run Baselines 0–5 + Full Model Ablation Suite (`ablate`)

Verify quantitatively on identical player-disjoint splits whether temporal modeling, bat/ball tracking, and standalone `--enable-dino` genuinely improve over SAM 3D Body's internal visual backbone:

```bash
bash scripts/run_real_wsl.sh ablate \
  --train data/real_pilot/manifests/train.jsonl \
  --val data/real_pilot/manifests/validation.jsonl \
  --test data/real_pilot/manifests/test.jsonl \
  --backend real \
  --feature-cache runs/real-feature-cache \
  --epochs 30 \
  --output runs/ablations-real
```

| Experiment | Encoder | Modalities | Standalone DINOv3 |
| :--- | :--- | :--- | :--- |
| **Baseline 0** | None (majority prior) | — | Off |
| **Baseline 1** | Pooled MLP (non-temporal) | Front/Side Pose + Context | Off |
| **Baseline 2** | Causal TCN | SAM 3D Body Pose + Context | Off |
| **Baseline 3** | Causal TCN | Standalone DINOv3 Visual + Context | On |
| **Baseline 4** | Causal TCN | SAM 3D Body Pose + DINOv3 + Context | On |
| **Baseline 5** | Causal TCN | SAM 3D Body Pose + Bat/Ball Tracks + Context | Off |
| **Full Model** | Causal Gated TCN | Pose + Bat/Ball Tracks + DINOv3 + Context | On |

Inspect `runs/ablations-real/ablations.json`, or load your evaluated directory in the web dashboard to inspect overlays, rolling pre-contact curves, and ablation tables:

```bash
python -m cricketlab serve --artifacts-dir runs/eval-real-base --bundle runs/pitchlab-real-base.joblib --open
```
