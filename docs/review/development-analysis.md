# Why the median baseline is hard to beat

**Development analysis only.** The frozen full model with auxiliary dynamics was replayed on cached real pre-impact features. The replay reproduced all three saved validation MAEs. The original holdout was left untouched. The exploratory comparisons below reused validation data after model selection and cannot confirm generalization.

## Where the 200 ms error comes from

Training had 50 good, seven acceptable and seven poor actions. The median forecast always says good. This is a strong comparison under absolute error, which favors a median. A probability-weighted mean can lose even when the most likely grade is right.

| Validation truth | Clips | Median baseline MAE | Saved model MAE | Mean predicted grade |
|---|---:|---:|---:|---:|
| Poor | 4 | 2.000 | 1.155 | 1.155 |
| Acceptable | 2 | 1.000 | 0.356 | 1.189 |
| Good | 10 | 0.000 | 0.535 | 1.465 |

The model saved about 4.67 total grade points on the six non-good actions, then lost 5.35 on the ten good actions. The gap was about 0.043 per clip. The poor and acceptable groups received almost identical average forecasts. On the uncalibrated scale, error rose from 0.0032 in training to 0.4843 in validation. This is consistent with overfitting, although player and match differences could also contribute.

## What changed in the experiments

At 200 ms all 16 validation clips from 11 batters across two matches received predictions. Lower is better for both metrics. Brier score measures probability error.

| Forecast | Expected grade MAE | Three-class Brier |
|---|---:|---:|
| Training median | 0.6250 | 0.7500 |
| Saved model with temperature 4.1408 | 0.6677 | 0.5068 |
| Temperature fitted leaving each validation batter out | 0.6908 | 0.5254 |
| Uncalibrated model | 0.4843 | 0.7141 |
| Halfway toward training proportions below good | 0.4795 | 0.5563 |
| Training proportions below good | 0.4746 | 0.4666 |

The temperature reduces overconfidence but compresses expected grades toward the middle. Removing it hurts probability quality. The last two rows keep the raw probability of good and shrink the remaining probabilities toward the training ratio of poor to acceptable. The last row splits that remainder equally at 200 ms, losing individual discrimination between those two grades. Its acceptable-grade MAE rose to 0.737. Its paired difference against the median was −0.1504 with a descriptive 95% player-bootstrap interval of −0.619 to +0.188. The interval includes zero and does not account for model selection. Do not promote this diagnostic to the dashboard.

## Nine isolated retraining runs

These CPU experiments reused frozen real features at 200 and 300 ms. The 64 training clips and 16 validation clips all had cached prefixes for both leads. Every cached frame end was checked against the strict cutoff. The runs excluded the unreliable shot target, standalone full-video auxiliary targets and 500 ms prefixes. They are sensitivity checks rather than exact replications of the saved model. Seeds were 42, 43 and 44.

| Model | 200 ms MAE | 300 ms MAE |
|---|---:|---:|
| Saved model with auxiliary dynamics | 0.796 | 0.790 |
| 96 hidden units, 28 epochs, 15% dropout | 0.848 | 0.921 |
| 32 hidden units, 10 epochs, 35% dropout | 0.890 | 0.938 |
| Smaller model with additional expected-grade MAE loss, weight 0.5 | 0.903 | 0.934 |

These rows use only actions covered by every run, nine at 200 ms and twelve at 300 ms. Temperature was refitted without the current batter. The saved model is a single run and each alternative is averaged across three seeds. Coverage gates still use the historical validation protocol. Differences cannot be attributed to model size alone. The new loss remains disabled by default. No production bundle or evidence threshold changed.

## Next experiment

1. Adjudicate ambiguous poor and acceptable examples, including the shot disagreements. Collect repeated examples of all grades from the same batter and shot family in multiple matches. Avoid selecting by scoring outcome.
2. Compare two conditional predictions, good versus the rest and poor versus acceptable among the rest. Keep separate three-grade probabilities. Fit calibration from out-of-fold development predictions grouped by batter and session. Report MAE, probability error and recall for each grade.
3. Keep the median baseline, original 200 ms endpoint and abstention rules. Freeze the candidate before evaluation on new batters and matches with all three grades represented. Do not recycle the evaluated holdout.

## Reproduction

Use the local development artifacts. The original WSL environment includes UMAP for loading the saved model. Commands two and three ran in the Windows project environment. Outputs go to runs/dev-diagnosis. The aggregate JSON retains per-seed coverage, grade errors, calibration comparisons and interval estimates. Historical split and label limitations still apply.

~~~text
python -m scripts.replay_development
python -m scripts.compare_development
python -m scripts.summarize_development
~~~
