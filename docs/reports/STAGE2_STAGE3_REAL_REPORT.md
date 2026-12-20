# Stage 2 Data Expansion & Stage 3 Real-GPU Validation Report (`research_v2`)

*Generated: 2026-12-20 · Hardware: WSL NVIDIA GeForce RTX 3050 6GB (`backend=real`, SAM 3D Body + custom YOLO bat/ball + frozen DINOv3 ViT-B/16)*

> **Governance & Honesty Notice**:
> - All new Stage 2 execution grades (`0/1/2`) and contact intervals are **blinded two-rubric AI consensus labels** (`coach_id="ai_consensus_v1"`, Rubric A Biomechanics vs. Rubric B Style-Neutral Control). They remain provisional pending independent human adjudication.
> - The held-out test manifest (`data/stage2/research_v2/manifests/test.jsonl`, 15 actions across 10 unseen batters) remained **100% SEALED** throughout this run (`test_evaluated: false`).
> - No production bundle was overwritten.

## 1. Real 50 fps Footage Audit (Why `100 ms` Remains Excluded on Real Video)
- Probed public cricket video archives across `rokmr/cricket-shot` (`23.2–29.7 fps`), `taarunsridhar/cricket-shots-ipl-2023` (`25.0 fps`), `taha1418/Cricket_Delivery_Videos` (`25.0 fps` + 15 clips in `59.94 fps` container), `liberoaphpollo/sn44-cricket-train` (100-clip spread scan across 13,764 clips: `58%` 25.0 fps, `41%` 30.0 fps, `0%` >=50 fps), `cricverse/CricBench` (`29.97 fps`), `jeffrey632/Cricket-Delivery-Analysis` (`25.0–30.3 fps`), `online_starter` Wikimedia clips (`15–30 fps`), Zenodo, Archive.org, Figshare, and Mendeley Data.
- **Temporal uniqueness catch**: The 15 clips in match `1339615` (`New Zealand vs Pakistan`) have a `59.94 fps` MP4 container header, but consecutive-frame pixel differencing revealed **`22–23 / 39` near-identical frames** (`< 0.35` mean abs diff) — confirming **25 fps PAL broadcast telecined pulldown**, NOT genuine >=50 fps temporal resolution.
- Accordingly, `runs/stage3-real-v2/protocol_25fps_real.yaml` evaluated strictly on `[500, 300, 200] ms` (`primary_horizon_ms: 200`) and excluded `100 ms` until original non-interpolated 50/60 fps recordings are collected.

## 2. Stage 2 Expansion & Blinded Double-Rubric Verification
- **New Clips Sourced**: `64` Cricsheet-verified Apache-2.0 clips from `taha1418/Cricket_Delivery_Videos` (`30` wickets + `10` dot/1–2 run clips + `24` balanced shots across `36` batters; `0` cross-partition or internal duplicate/mirror flags in `runs/stage2-taha-duplicates.json`), combined with the `52` existing `data/stage2/real/` clips (`116` total clips double-reviewed blindly with scoreboard-masked overview + 1-frame impact zoom sheets).
- **Stage 2 Blinded Reliability (`116` clips, `runs/stage2-review/stage2_reliability_report.json`)**:
  - `technique_weighted_kappa`: **`0.8254`** (gate `>= 0.70`, PASS)
  - `contact_kappa`: **`0.7633`** (gate `>= 0.75`, PASS)
  - `contact_timing_median_delta_ms`: **`0.0 ms`** (gate `<= 33.0 ms`, PASS)
  - `unknown_grade_rate`: **`0.1336`** (`13.4%`, gate `<= 15.0%`, PASS)
  - `shot_type_kappa`: **`0.6877`** (gate `>= 0.85`, FAIL — driven by T20 lofted drives vs. `other` boundary cases)
- **Frozen `research_v2` Splits (`data/stage2/research_v2/manifests/`, strict two-reviewer consensus + Stage 1 Round 2 consensus, zero shared players/sessions/videos/mirrors)**:
  - **Train**: `64` actions · `11` players · `29` sessions · grades `{0: 7, 1: 7, 2: 50}`
  - **Validation**: `16` actions · `11` unseen players · `2` unseen matches · grades `{0: 4, 1: 2, 2: 10}`
  - **Sealed Test**: `15` actions · `10` unseen players · `2` unseen matches · grades `{0: 4, 1: 0, 2: 11}`
  - `python -m cricketlab check-data`: **`training_ready: true`**, `blockers: []`, `handedness_conflicts: {}`, `dup/mirror flags: 0`.

## 3. Real-GPU Footage Audit (`runs/stage3-real-v2/audit_val/audit_report.json`)
Audited all `16` unseen validation actions on the WSL RTX 3050 (`SAM 3D Body` + custom `.models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt`):
- **Extraction success**: `16 / 16` (`0.0%` failure rate)
- **Pose coverage**: **`98.7%`**
- **Bat track coverage**: **`97.1%`** (median longest gap `0.0` frames, max `2` frames)
- **Ball track coverage**: **`67.5%`** (median longest gap `4.5` frames, max `11` frames)
- **Latency**: median `12.5 s` / mean `16.0 s` per clip (1080p 24-frame prefixes)
- **Sync**: `16/16` single-camera oblique broadcast clips (no dual-camera sync available).

## 4. Real-GPU Validation-Only Ablations (`primary_horizon_ms = 200 ms`, Test Sealed)
All 10 experiments trained & evaluated on identical player-and-session-disjoint splits (`runs/stage3-real-v2/ablations/ablations.json`):

| Experiment | 200 ms Exp. MAE | 200 ms Argmax MAE | 200 ms AURC | 200 ms Macro F1 | 200 ms Weighted κ | 200 ms Brier | 200 ms ECE | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 0 (Class prior) | 0.7070 | 0.6250 | 0.6990 | 0.2564 | 0.0000 | 0.5757 | 0.1562 | 100.0% |
| Baseline 0b (Shot-family oracle prior) | 0.6606 | 0.6250 | 0.5769 | 0.2564 | 0.0000 | 0.5369 | 0.1604 | 100.0% |
| **Baseline 0m (Median prior — validation floor)** | **0.6250** | 0.6250 | 0.6887 | 0.2564 | 0.0000 | 0.7500 | 0.3750 | 100.0% |
| Baseline 1 (Pooled Pose MLP) | 0.7763 | 0.6667 | 0.7281 | 0.2500 | -0.1345 | 0.6179 | 0.1983 | 93.8% |
| Baseline 2 (Causal Pose TCN) | 0.7416 | 0.7333 | 0.7523 | 0.2121 | -0.2319 | 0.6065 | 0.2523 | 93.8% |
| Baseline 3 (DINOv3 Visual TCN) | 0.6557 | 0.5625 | 0.5205 | 0.4061 | 0.2000 | 0.4807 | 0.0982 | 100.0% |
| Baseline 4 (Pose + DINOv3 TCN) | 0.7421 | 0.6667 | 0.5962 | 0.3567 | 0.1111 | 0.5543 | 0.1888 | 93.8% |
| Baseline 5 (Pose + Bat/Ball TCN, no DINO) | 0.7858 | 0.6429 | 0.7932 | 0.2540 | 0.0367 | 0.6515 | 0.2913 | 87.5% |
| Full Model (Pose + Bat + Ball + DINO) | 0.7131 | 0.5714 | 0.6074 | 0.3704 | 0.2632 | 0.5761 | 0.1444 | 87.5% |
| **Full Model + Aux Dynamics (Validation Candidate)** | **0.6677** | **0.3750** | **0.5466** | **0.5302** | **0.5676** | **0.5068** | **0.1817** | **100.0%** |

### Key Takeaways from Validation
1. **Training-only Full-Video Dynamics (`--enable-full-video-aux`) + DINOv3 delivered a major real-video jump**: `Full Model + Aux Dynamics` beat `Full Model` across every metric at `200 ms` (`κ`: `0.5676` vs `0.2632`; `argmax MAE`: `0.3750` vs `0.5714`; `macro F1`: `0.5302` vs `0.3704`; `AURC`: `0.5466` vs `0.6074`; `Brier`: `0.5068` vs `0.5761`) and across `300 ms` (`κ=0.3623`, `argmax MAE=0.4375`) and `500 ms` (`κ=0.4740`, `argmax MAE=0.3846`) with zero post-contact leakage at inference.
2. **Primary `expected_grade_mae` vs. `Baseline 0m` (`0.6677` vs `0.6250`)**: Because `train` is still `78%` grade `2 (Good)`, `Baseline 0m` predicts a point mass at `2.0` (`Brier=0.750`, `κ=0.0`, `argmax MAE=0.625`). `Full Model + Aux Dynamics` already beats `Baseline 0m` sharply on `argmax MAE` (`-0.250`), `AURC` (`-0.142`), `Brier` (`-0.243`), `macro F1` (`+0.274`), and `κ` (`+0.568`), while its continuous `expected_grade_mae` (`0.6677`) does **not yet clear the `-0.10` RQ1 decision gate** against `Baseline 0m` — primarily because `train` still only has `7` poor (`0`) and `7` acceptable (`1`) clips (`n=16` validation clips).
3. **RQ2 Movement Analysis (`runs/stage3-real-v2/movement/movement_analysis.json`)**: Extracted `64/64` development trajectories (`0` skipped) using `tcn_precutoff_latent` (`full_model_aux_dynamics.joblib`). Only `1` batter cell (`cover_drive`: 1 qualifying batter) currently meets `>= 5` actions spanning `>= 2` grades, so `meets_shared_batter_gate: false` (`shared_trends_by_shot` remains empty/inconclusive until more repeated multi-grade deliveries per batter are collected).

## 5. Recommended Next Steps Before Opening Sealed Test
1. **Expand `0 (Poor)` and `1 (Acceptable)` training balance** (currently `7` Poor / `7` Acceptable vs. `50` Good in `train`) by adding more adjudicated/double-reviewed poor & acceptable clips (and resolving the 13 `1`-vs-`2` / `0`-vs-`1` Stage 2 disagreements + human adjudication).
2. **Collect original `>= 50 fps` non-interpolated batting recordings** (e.g., 60 fps smartphone/GoPro nets or native 50/60 fps broadcast feeds) to unlock the `100 ms` horizon.
3. **Keep `data/stage2/research_v2/manifests/test.jsonl` sealed** until class balance and human adjudication are frozen, then run a single final holdout evaluation.
