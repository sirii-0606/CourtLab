# PitchLab research workflow

The current milestone is a reproducible feasibility study. The two research questions concern pre-impact grade prediction and relationships between movement and execution. The saved pilot reviews allow us to test the study design. They do not establish either finding.

## Reproduce the pilot screen

Run from the repository root in PowerShell with the project Python environment.

```powershell
python -m cricketlab pilot-report --manifest data/stage1_pilot/manifests/pilot_v1.jsonl --audit-file runs/stage1-pilot/round2/review_audit.jsonl --protocol configs/research_protocol_v1.yaml --output runs/research-planning.json
```

The command reads the latest entry for each reviewer and action. It leaves the manifest, audit history and production model unchanged. Review the per-action reasons in `planning.actions`. An action needs at least two reviews that agree on a grade to enter the grade distribution. The timing screen also needs overlapping impact intervals and uses their earliest plausible start. It checks frame rate and time only. It cannot assess pose visibility or guarantee a usable prediction.

### Round 2 findings

Two AI reviewers completed all 24 actions. They agreed on 22 execution grades across eight batters. Nineteen were good, two acceptable and one poor. BS_0190 needs grade and shot-family adjudication. BS_0323 needs grade adjudication. The manifest remains blinded. The initial planning estimate of 97 held-out actions across 13 players uses pilot grade variance as a proxy. Revisit it with more balanced grades and observed paired errors before deciding on a final sample size.

| Forecast lead | Required frame rate | Passed grade, timing and frame-rate screen |
|---|---:|---:|
| 500 ms | 25 fps | 21 |
| 300 ms | 25 fps | 21 |
| 200 ms | 25 fps | 21 |
| 100 ms | 50 fps | 0 |

No shot family meets the shared comparison requirement. Collect repeated actions from the same batter, shot family and camera angle over multiple sessions. Aim for at least five actions spanning two grades per cell, replicated across five batters for a family. Prioritize controlled defensive strokes and poorly executed shots, including boundaries. Obtain independent adjudication before calling a grade human-verified. Keep labeling outside the upload flow.

## Validate the model design

These commands assume a reviewed development dataset at `data/research`. Substitute its actual location. The pilot manifest is unassigned and must stay separate from the sealed test. The real backend requires the configured GPU environment and frozen weights.

```powershell
$data = 'data/research'
$protocol = 'configs/research_protocol_v1.yaml'
python -m cricketlab ablate --train "$data/train.jsonl" --val "$data/validation.jsonl" --base-dir $data --backend real --protocol $protocol --validation-only --enable-dino --output runs/research-validation
python -m cricketlab movement-analysis --manifest "$data/train.jsonl" --base-dir $data --backend real --protocol $protocol --bundle runs/research-validation/full_model.joblib --output runs/research-movement
```

Validation-only runs never read the test manifest. Inspect `validation_selection.json` for the protocol, baseline and eligible candidate. The median is the training-only constant forecast for absolute error. Baseline 0b uses the annotated shot family and is an oracle comparator. Treat it separately from deployable video predictions. The auxiliary dynamics target is training-only. Its frames cannot enter the pre-impact model inputs.

Check `movement_analysis.json` and `movement_deviations.png`. Pooled estimates are exploratory. Use `shared_trends_by_shot` for family-specific comparisons. Inspect player counts, confidence intervals, persistence across sessions and leave-one-batter-out exceptions before interpreting associations.

## Open a fresh holdout once

The research_v2 holdout has already been evaluated. See the [review brief](review/README.md) for results and limitations. The following procedure is for a new study with fresh held-out batters. Preserve the historical manifests, reviews and output directories. Build new review snapshots with `python -m scripts.build_stage2_research_dataset --output data/stage2/research_next` in a fresh directory. A failed reliability check writes diagnostic reports and withholds the manifests. Rebuilding the existing pool does not create an independent test cohort.

Freeze the development manifests, code, environment, seed and thresholds before final evaluation. Repeat the ablation command in a fresh output directory with `--test "$data/test.jsonl"` in place of `--validation-only`. This refits the development models and writes the validation selection before loading the test manifest. Review flagged duplicate or mirrored recordings before continuing. Never tune from test results.

The primary comparison uses 200 ms. Require a reduction of at least 0.10 in expected-grade mean absolute error, at least 75% prediction coverage and a player-bootstrap 95% interval below zero for model minus baseline. A missing candidate or insufficient player support leaves the question unresolved. Review all four horizons, abstentions, calibration, grade confusion and subgroup coverage. Record pose visibility, tracking gaps, camera synchronization uncertainty and latency separately for real footage.

## Demonstration

Run the dashboard using the README quickstart. Select an available horizon, press Play and inspect the final visible frame and the three grade probabilities. The timeline stops at the selected cutoff. Show one accepted prediction and one withheld result. Pair these with a movement plot and explain the limits on shared claims. Synthetic runs demonstrate the software only.

## Stage 2 collection checkpoint

See the [collection log and reproduction steps](../data/stage2/README.md). There are 52 new 25 fps review candidates for four training batters. Keep provisional grades out of the model. The isolated 60 fps simulation exercised the 100 ms pipeline on 117 test actions. The real 100 ms study still needs original high-frame-rate recordings and independent held-out batters.
