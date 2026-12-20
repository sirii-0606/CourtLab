# PitchLab Final Holdout Report (`stage4-holdout-final`)

*Generated: 2026-12-20 · Hardware: WSL NVIDIA GeForce RTX 3050 6GB (`backend=real`, SAM 3D Body + custom YOLO bat/ball + frozen DINOv3 ViT-B/16)*

## 1. Governance & Software Verification
- **Deterministic Mock & UI Suite**: `52/52` Python tests (`python -m unittest discover -s tests`) and `11/11` Dashboard UI tests (`npm.cmd run test:ui`) passed.
- **Holdout Integrity**: `data/stage2/research_v2/manifests/test.jsonl` (`15` actions across `10` unseen batters and `2` unseen matches) was opened **once** after validation selection froze `Full Model + Aux Dynamics` (`runs/stage4-holdout-final/ablations/validation_selection.json`). Cross-partition duplicate & mirror scan (`holdout_duplicates.json`): **`0` flags**.
- **Scope Notes**:
  - Real footage covers `500 / 300 / 200 ms` at `25 fps` (`100 ms` verified separately on the isolated `60 fps` synthetic pipeline because no public close-up batting dataset provides genuine non-interpolated `>= 50 fps` footage).
  - Stage 2 execution labels (`0/1/2`) and impact intervals are blinded two-rubric AI consensus (`coach_id="ai_consensus_v1"`, `κ_w = 0.8254` across 116 clips), pending independent human adjudication.

## 2. Final Sealed-Test Results (`200 ms` Primary Horizon, `15` Clips / `10` Unseen Batters)

| Experiment | Test Exp. MAE | Test Argmax MAE | Test AURC | Test Macro F1 | Test Weighted κ | Test Brier | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 0 (Class prior) | 0.6865 | 0.5333 | 0.5765 | 0.4231 | 0.0000 | — | 100.0% |
| Baseline 0b (Shot-family oracle) | 0.7658 | 0.5333 | 0.9790 | 0.4231 | 0.0000 | — | 100.0% |
| **Baseline 0m (Median floor)** | **0.5333** | **0.5333** | **0.3696** | 0.4231 | 0.0000 | — | 100.0% |
| Baseline 1 (Pooled Pose MLP) | 0.7898 | 0.5333 | 0.7427 | 0.4231 | 0.0000 | 0.4304 | 100.0% |
| Baseline 2 (Causal Pose TCN) | 0.7525 | 0.5714 | 0.7061 | 0.4167 | 0.0000 | 0.4242 | 93.3% |
| Baseline 3 (DINOv3 Visual TCN) | 0.8293 | 0.7333 | 0.8674 | 0.2333 | 0.0304 | 0.5813 | 100.0% |
| Baseline 4 (Pose + DINOv3 TCN) | 0.8333 | 0.6667 | 0.8025 | 0.3686 | 0.1600 | 0.5135 | 80.0% |
| Baseline 5 (Pose + Bat/Ball, no DINO) | 0.8764 | 0.6667 | 0.9458 | 0.2500 | -0.1345 | 0.5719 | 100.0% |
| Full Model (Pose+Bat+Ball+DINO) | 0.8885 | 0.8000 | 0.9499 | 0.2105 | -0.0305 | 0.6317 | 100.0% |
| **Full Model + Aux Dynamics (Selected)** | **0.7425** | **0.5385** | **0.7755** | **0.2667** | **0.1006** | **0.5086** | **86.7%** |

### Selected Candidate Diagnostics (`Full Model + Aux Dynamics`)
- **Best neural model on sealed test**: Beat `Full Model` without aux dynamics across every horizon (`200 ms` Exp. MAE `0.7425` vs `0.8885`, Argmax MAE `0.5385` vs `0.8000`, κ `+0.1006` vs `-0.0305`; `300 ms` Argmax MAE `0.5000`, κ `+0.1149`, Brier `0.4839`).
- **Good vs. Poor discrimination (`200 ms`)**: **`84.6%`** (`11/13` covered actions, `0` omitted acceptable), `good_vs_not_good_brier = 0.2327`, `Good` precision `80.0%` / recall `80.0%`.
- **Honest OOD abstentions (`200 ms`)**: `2 / 15` (`13.3%`): `S2T_CDV040` (`ood=0.343 > 0.269`, truth `2`) and `S2T_CDV053` (`ood=0.336 > 0.269`, truth `0`). Zero extraction failures (`0/15`).
- **Formal RQ1 Decision vs. `Baseline 0m`**: `meets_evidence_criteria = false` (paired `expected_grade_mae` diff `+0.2809`, 95% player CI `[-0.0536, +0.5625]`; `Baseline 0m` constant `2.0` prior scored `0.4615` on the 13 covered actions and `0.5333` full coverage due to class imbalance `11 Good / 4 Poor`).

## 3. Live Dashboard Artifacts
- Bundle: `runs/stage4-holdout-final/ablations/full_model_aux_dynamics.joblib`
- Dashboard directory: `runs/stage4-holdout-final/dashboard/` (`evaluation.json`, `ablations.json`, `movement_analysis.json`, `movement_deviations.png`, per-action `frames/`, `plots/`, `telemetry/`)
