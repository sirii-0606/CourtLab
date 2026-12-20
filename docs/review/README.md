# PitchLab feasibility review

[New hierarchical model study](hierarchy.md) covers subsequent development-only retraining. The original holdout findings below remain unchanged.

**Research question**  Can pre-impact movement predict shot execution on unseen batters, and do changes from a batter's own technique relate to execution?

**Finding**  The prototype produces predictions from pre-impact video. The real-footage experiment did not establish an advantage over a simple forecast. The movement sample is too sparse to establish shared relationships. The appropriate next step is methods review before further data collection. No coaching or deployment claim follows from this pilot.

## What the experiment measured

The model forecasts poor, acceptable or good execution separately from contact success and shot type. Each input frame must end strictly before the earliest plausible impact time minus the specified lead. The primary outcome is absolute error in the expected grade on a 0â€“2 scale. Lower values are better.

The study used 64 training actions from 11 batters, 16 validation actions from 11 other batters and 15 test actions from 10 further batters across two matches. Saved split scans reported no cross-partition duplicate or mirror flags. Both saved selections chose the full model with auxiliary dynamics and the training-grade median baseline.

| Lead before impact | Predictions | Expected grade MAE | Macro F1 | Withheld |
|---|---:|---:|---:|---|
| 500 ms | 14/15 | 0.8001 | 0.2540 | One clip lacked a usable prefix |
| 300 ms | 14/15 | 0.7484 | 0.2727 | One out of distribution |
| 200 ms | 13/15 | 0.7425 | 0.2667 | Two out of distribution |

**Primary comparison at 200 ms**  On the same 13 actions the median baseline scored 0.4615. The model's error was higher by 0.2809 grade points. The player-bootstrap 95% interval for the difference ran from âˆ’0.0536 to +0.5625. Coverage of 86.7% cleared the 75% threshold. The required 0.10 error reduction and confidence criterion both failed. The baseline scored 0.5333 across all 15 actions.

The secondary good-versus-poor comparison got 11 of 13 predictions right. The test cohort contained 11 good, four poor and **zero acceptable** labels. The binary comparison omits the middle class and cannot establish three-grade accuracy.

## Evidence limits

- Two AI reviews per action covered 116 Stage 2 clips. Execution agreement passed the weighted kappa threshold at 0.8254. Shot agreement was 0.6877 against a required 0.85, with 28 disagreements. The combined reliability check failed. The original builder used the first reviewer's shot on disagreements and allowed a gap of up to 40 ms between impact intervals. Treat this historical run as exploratory. Independent human adjudication remains outstanding.
- Only one batter met the within-batter movement criteria. Shared trends require five qualifying batters in a shot family. Avoid interpreting individual stance differences as faults.
- The separate real GPU validation audit used 16 single-view clips without the optional standalone DINO branch. Mean pose, bat and ball coverage were 98.69%, 97.14% and 67.46%. Ball tracks had gaps in 15 clips. Dual-view sync uncertainty was unmeasurable. Median extraction time was 12.50 seconds per clip. Per-horizon latency was not recorded. The forecast lead describes video timing, not runtime.
- Real footage supported 500, 300 and 200 ms. The 100 ms check used a separate synthetic 60 fps fixture. No real 100 ms performance is established.

## Changes after the experiment

The revised code preserves earlier audits and manifests, masks disputed shot labels, requires overlapping impact intervals and blocks research builds with failed review checks. The final run script refuses to replace existing results. A research evaluation without an eligible validation candidate stops before loading the test partition. The saved experiment predates these fixes. No model was retrained on the test outcomes.

## Questions for reviewers

1. Does the provisional labeling scheme separate execution from scoring outcome convincingly enough? Which disagreements need independent adjudication?
2. Should the next study retain expected-grade MAE and the training median as its primary comparison? How many independent batters and matches are needed to measure a 0.10 improvement?
3. Which repeated shot families and camera views should be collected across sessions to distinguish individual style from within-batter change?

Before a new confirmatory study, adjudicate the disputed labels, collect acceptable-grade examples and repeated sessions, and reserve fresh players and matches. Preserve this evaluated holdout for historical reference only.

[Aggregate evidence and source checksums](evidence.json) Â· [Study protocol](../../configs/protocol_25fps_real.yaml)

[Software checks and reproduction commands](verification.md)

[Development error analysis and nine retraining experiments](development-analysis.md)
