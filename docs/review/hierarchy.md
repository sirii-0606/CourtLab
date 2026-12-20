# Hierarchical prediction study

**Decision**  Retain the frozen-backbone transfer model for further research. It reduced expected-grade error by 5.2% at 200 ms compared with the previous model. It fell short of the median baseline and the required 0.10 improvement. The production model remains unchanged.

## Validation comparison

The same 16 development clips from 11 batters and two matches received predictions in each row at both leads. The 0–2 grade scale runs from poor through acceptable to good. Lower mean absolute error (MAE) and lower three-class Brier scores are better.

| Forecast | 200 ms MAE | 300 ms MAE | 200 ms Brier |
|---|---:|---:|---:|
| Training median, always good | 0.6250 | 0.6250 | 0.7500 |
| Previous full model with auxiliary dynamics | 0.6677 | 0.6731 | 0.5068 |
| Hierarchy with original training data | 0.6362 | 0.6393 | 0.5041 |
| Hierarchy with provisional additions | 0.6333 | 0.6355 | 0.4923 |

The hierarchy predicts the probability of good execution and then the probability of acceptable execution among non-good shots. The two branches give three probabilities that sum to one. The transfer experiment kept the previous movement encoder, its good-grade logit and temperature, and its abstention settings. It fitted a regularized logistic classifier on the pre-impact hidden states of poor and acceptable training actions. Each action contributed two prefixes with half weight each.

The new branch improved error by 0.0315 with the original data. Adding the new clips improved it by another 0.0029. The expanded candidate had lower error than the previous model on 12 of 16 actions at 200 ms. Its most probable class was correct on 9/10 good, 1/2 acceptable and 1/4 poor actions. The 95% player-bootstrap interval for its MAE minus the median's was −0.402 to +0.294. There is no established advantage on unseen data.

A sensitivity check re-estimated temperature without the current validation batter. Expanded transfer MAE was 0.6043 at 200 ms and 0.5970 at 300 ms. These estimates involve different fitted temperatures for different batters. The table above describes the saved bundles. Repeated use of validation data for selection limits both comparisons.

## Training and quality controls

The original 64 actions contained 50 good, seven acceptable and seven poor. A single unblinded visual screen added nine acceptable and six poor candidates from three existing training batters across six additional matches. The 79-action sensitivity pool contains 29 non-good actions. Independent review of the additions remains outstanding. The historical shot-family agreement gate also remains unresolved. Shot targets were masked for all from-scratch runs. The transfer model inherits the historical representation. No fresh holdout was opened.

The new footage is 25 fps, single-view and short. All 30 additional prefixes passed strict frame-end checks. Pose coverage was 97.1% at 200 ms. No dual-view synchronization or 100 ms validation was possible. The SAM 3D Body loader warned about missing checkpoint keys and default camera field of view. These results describe an exploratory pilot.

## Matched retraining experiment

Twelve CPU fits used frozen real vision features, two leads, 28 epochs and seeds 42, 43 and 44. These runs train the temporal model from scratch without the earlier full-video auxiliary task. Scores below are the three-seed averages on the intersection of actions predicted by every model. Only eight actions qualified at 200 ms and seven at 300 ms. The change in denominator explains the different baseline scores.

| Model on common actions | 200 ms MAE | 300 ms MAE |
|---|---:|---:|
| Median | 0.5000 | 0.7143 |
| Previous full model | 0.6127 | 0.7773 |
| Original data, ordinal | 0.6981 | 0.8971 |
| Original data, hierarchical | 0.6960 | 0.9458 |
| Expanded data, ordinal | 0.7377 | 0.9716 |
| Expanded data, hierarchical | 0.6044 | 0.8684 |
| Expanded data, transfer hierarchy | 0.5794 | 0.7499 |

The 12 models each covered 14–16 clips per lead. The expanded hierarchy improved on its matched ordinal control at both leads. No result here justifies replacing the deployment bundle. Prioritize independent adjudication and more poor and acceptable examples from additional training sessions before testing on a fresh cohort.

## Verification

60 Python tests and 11 dashboard tests passed. New tests check normalized probabilities, masked gradients, batches without lower-grade labels and training-to-inference bundle reload. The real GPU feature extraction and development comparisons were separate from those software tests. Aggregate results are in hierarchy-results.json.
