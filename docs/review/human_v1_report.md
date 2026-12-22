# PitchLab `human_v1` Real-GPU Evaluation Report

**Study summary:** End-to-end training and single-shot sealed holdout evaluation using **213 strictly blinded human-annotated cricket batting clips** (`reviewer_id = human_reviewer_01`), custom fine-tuned YOLO bat/ball detectors, and frozen SAM 3D Body + optional DINOv3 features on an NVIDIA RTX 3050 6GB GPU (WSL/CUDA).

**Honest verdict:** Replacing tiny AI-drafted data with 213 balanced human annotations, removing standalone 3,840-D DINOv3, and regularizing the kinematic TCN dramatically improved calibration, Macro F1 (`0.43–0.45` vs. `0.14` median), and ordinal agreement (`κw = +0.18 to +0.23` at `300–500 ms`) over the old pilot. **However, no model met the formal Stage 4 RQ1 evidence gate at `200 ms`** (`≥ 0.10` expected-grade MAE reduction below the constant median with 95% player-bootstrap CI `< 0`).

---

## 1. Dataset & Strict Split Governance

Built via [scripts/build_human_v1_queue.py](../../scripts/build_human_v1_queue.py) and [scripts/build_human_v1_splits.py](../../scripts/build_human_v1_splits.py), verified with `cricketlab check-data --check-reencodes`:

- **Queue:** 220 blinded `≥ 25 fps` clips → **213 usable** (7 excluded: 1 pending `S2_IPL835`, 3 missing contact timestamp, 3 `unknown` technique grade).
- **Zero leakage:** `training_ready = true`, `blockers = []`, `handedness_conflicts = {}`, `below_25fps_count = 0`, `reencoded_duplicates = []` (0 player, session, action, video, SHA-256, re-encode, or mirror overlap across splits).

| Split | Clips | Unique Batters | Matches/Sessions | `0 (Poor)` | `1 (Acceptable)` | `2 (Good)` | Camera Angles (`side_on / oblique`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 139 | 19 | 48 | 21 (15.1%) | 50 (36.0%) | 68 (48.9%) | `58 / 81` |
| **Validation** | 33 | 12 | 12 | 10 (30.3%) | 8 (24.2%) | 15 (45.5%) | `25 / 8` |
| **Sealed Test** | 41 | 20 | 5 | 10 (24.4%) | 11 (26.8%) | 20 (48.8%) | `6 / 35` |

---

## 2. Real-GPU Footage Audits & Causality Verification

| Split Audit | Succeeded | Mean Pose Cov. | Mean Bat Cov. | Mean Ball Cov. | Median Latency | Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Validation** | 33 / 33 (0% fail) | 96.36% | 89.49% | 72.05% | 11.83 s | `runs/human_v1/audit_val/audit_report.json` |
| **Sealed Test** | 41 / 41 (0% fail) | 98.68% | 94.90% | 67.95% | 15.53 s | `runs/human_v1/sealed_test_final/audit_test/audit_report.json` |

- **Bit-for-bit Real-Video Pre-Contact Causality Check (`BS_0520`, `200 ms`, `contact = 890 ms`, `cutoff = 690 ms`):**
  Whiting out all 16 frames with `frame_end_ms ≥ 690 ms` (keeping 17 pre-cutoff frames losslessly identical) yielded **`max_abs_prob_diff = 0.0`** (`bit_for_bit_identical = true`).

---

## 3. Development-Only Validation Findings (`train` → `validation`)

1. **Default 28-epoch `Full Model` (`hidden=96`, `wd=1e-4`, 3,840-D DINOv3) overfit hard:**
   Training loss fell `3.69 → 0.60`, pushing `200 ms` validation `exp_MAE` to `0.8537` (`ECE = 0.3845`, `κw = +0.068`).
2. **Shortcut audit passed:** `context_only` (camera/metadata features) scored pure noise (`200 ms κw = +0.006`, `300 ms κw = −0.017`, `500 ms κw = 0.000`), while pure pre-contact bat kinematics (`bat_only_nocx`) carried genuine physical signal.
3. **3-seed regularized sweep (`scripts/tune_human_v1_val.py`):** Removing standalone DINOv3 and adding strong regularization (`hidden=32–48`, `dropout=0.35`, `wd=3e-2`, `12` epochs) improved `200 ms` validation MAE by `−0.15` (`0.854 → 0.698–0.704`) and boosted `κw` from `+0.068` to `+0.35–0.47`.
   - **Pre-registered Primary Frozen Winner:** `C06_reg_batball_tcn_hier_mae` (Bat+Ball TCN, hierarchical + MAE loss; lowest 3-seed MAE & std `±0.010`, lowest `ECE = 0.0724`).
   - **Pre-registered Multimodal Kinematic Comparator:** `C01_reg_base5_tcn_ord` (SAM 3D Body Pose + Bat + Ball TCN, CORAL ordinal; best validation `200 ms κw = +0.468`, `argMAE = 0.594`).

---

## 4. Single-Shot Sealed Test Results (41 Clips / 20 Unseen Batters)

Source: `runs/human_v1/sealed_test_final/sealed_test_summary.json` (opened once; script refuses to reopen).

### Baselines (100% Coverage, All Horizons)
- **Baseline 0m (Training Median = `1 Acceptable`):** `exp_MAE = 0.7317`, `arg_MAE = 0.7317`, `Macro F1 = 0.1410`, `κw = 0.0000`, `Brier = 1.4634`
- **Baseline 0 (Class Frequency Prior):** `exp_MAE = 0.7400`, `arg_MAE = 0.7561`, `Macro F1 = 0.2186`, `κw = 0.0000`, `Brier = 0.6475`
- **Baseline 0b (Oracle Shot-Type Prior):** `exp_MAE = 0.7222`, `arg_MAE = 0.7073`, `Macro F1 = 0.3200`, `κw = +0.0413`, `Brier = 0.6312`

### Frozen Models on Sealed Test

| Model | Horizon | Cov. | Exp MAE | vs. Median (95% CI) | Arg MAE | Macro F1 | κw | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C06_reg_batball_tcn_hier_mae`** *(Frozen Winner)* | 500 ms | 39/41 (95.1%) | **0.7222** | −0.0214 [−0.187, +0.127] | 0.7179 | 0.3325 | **+0.2192** | 0.6546 | 0.1610 |
| | 300 ms | 39/41 (95.1%) | 0.7656 | +0.0220 [−0.117, +0.144] | 0.7692 | 0.3481 | +0.1072 | 0.6830 | 0.1607 |
| | **200 ms** *(Primary)* | 40/41 (97.6%) | 0.7876 | +0.0376 [−0.099, +0.149] | 0.8500 | 0.3186 | −0.0417 | 0.6942 | 0.1529 |
| **`C01_reg_base5_tcn_ord`** *(Pose+Bat+Ball)* | 500 ms | 39/41 (95.1%) | 0.7335 | −0.0101 [−0.112, +0.077] | **0.6667** | **0.4458** | **+0.2330** | **0.6430** | **0.1225** |
| | 300 ms | 41/41 (100%) | **0.7117** | −0.0200 [−0.114, +0.095] | **0.6585** | **0.4301** | **+0.1829** | 0.6572 | **0.1388** |
| | **200 ms** *(Primary)* | 40/41 (97.6%) | 0.7994 | +0.0494 [−0.040, +0.156] | 0.7750 | 0.3702 | +0.0297 | 0.7086 | 0.1629 |
| `default_full_model_dino_28ep` *(Unreg + DINO)* | 500 ms | 39/41 (95.1%) | 0.7747 | +0.0311 [−0.073, +0.131] | 0.7949 | 0.3651 | −0.0474 | 0.7134 | 0.2753 |
| | 300 ms | 40/41 (97.6%) | 0.7333 | +0.0083 [−0.096, +0.129] | 0.7000 | 0.5288 | +0.0282 | 0.6453 | 0.2226 |
| | **200 ms** *(Primary)* | 40/41 (97.6%) | 0.7769 | +0.0519 [−0.059, +0.179] | 0.9000 | 0.3320 | −0.1565 | 0.7340 | 0.2498 |

---

## 5. Honest Diagnosis of Why Sealed Test Lagged Validation

1. **Camera-angle domain shift:** Validation was 76% `side_on` (`25/33`), while sealed test was 85% `oblique` wide broadcast (`35/41`). `C01` (which includes SAM 3D Body 3D pose normalized relative to the batter) held up much better across this viewpoint shift (`300 ms` `0.7117`, `500 ms` `F1 = 0.446, κw = +0.233`) than bat/ball-only `C06` (which relies on 2D screen-space bat/ball tracks).
2. **Still too few `Poor` training clips (`21` total):** Only ~3 `Poor` examples per shot family in training caused both models to misclassify ~50% of unseen `Poor` shots as `Good`.
3. **25 fps single-view ceiling at `200 ms`:** With only ~5 frames remaining before impact and ball-track gaps (median longest gap = 5 frames on test), `500 ms` and `300 ms` macro posture/backlift cues generalized better than `200 ms`.
4. **No sub-attribute supervision:** All 5 coach rubric attributes (`head_stability`, `footwork_stride`, `balance_alignment`, `backlift_bat_path`, `body_rotation`) were left `unknown`, leaving the auxiliary biomechanical supervision branch inactive.
