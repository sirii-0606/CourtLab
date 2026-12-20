# Training additions for the hierarchical grade experiment

These 15 single-view clips are a **provisional sensitivity sample** from the existing local [IPL video archive](https://www.kaggle.com/datasets/taarunsridhar/cricket-shots-ipl-2023). The selected matches are from 2022. Striker checks used the [Cricsheet IPL archive](https://cricsheet.org/downloads/) under [ODC-By](../../batter_cohort/CRICSHEET-LICENSE.txt).

| Batter | Poor candidates | Acceptable candidates |
|---|---:|---:|
| Rishabh Pant | 1 | 3 |
| Ajinkya Rahane | 3 | 6 |
| David Miller | 2 | 0 |

The original screening pool had 27 verified deliveries. I used visible movement and bat path near impact to select candidates. The screen was unblinded and outcomes were accessible. These labels may be wrong. A wicket alone cannot determine execution quality. Independent offline review remains outstanding. No annotation is required for upload inference.

The [screening file](screens.csv) gives archive member names, match identifiers, pre-delivery team scores, completed legal balls expressed as ten times the over plus balls, and zero-based inclusive frame windows at 25 fps. The earliest frame start supplies the conservative boundary. The [pending manifest](pending.jsonl) keeps technique, contact class and shot family unknown. The experimental runner reads the provisional grades into memory only when explicitly requested. Keep these actions out of production bundles and independent evaluation.

All three batters already belong to training. The sample adds six matches. The training and validation partitions passed disjointness checks across players, sessions, actions, videos and SHA-256 hashes. Neither the holdout nor its media was opened. The similarity scan compared new clips to training, validation and each other. Five within-sample pairs had similar views. The three pairs among 1088, 1421 and 1087, plus 815/814 and 584/258, have distinct scorecard positions and different motion. There were no matches against the existing development clips.

## Feature quality

The local WSL GPU environment extracted the new features using the frozen real backbone, standalone DINOv3 and existing bat and ball weights. The SAM 3D Body loader reported missing checkpoint keys and default field of view. Coverage measures the availability of the features, not geometric correctness. With one camera, inter-camera timing uncertainty cannot be measured.

| Lead | Aligned steps | Pose | Bat | Ball | Clips with bat / ball gaps | Median extraction time |
|---|---:|---:|---:|---:|---:|---:|
| 200 ms | 6â€“13 | 97.1% | 97.1% | 91.5% | 2 / 4 | 4.93 s |
| 300 ms | 3â€“11 | 97.8% | 97.8% | 86.7% | 1 / 4 | 0.72 s |

The longest gaps were two steps for bat and three for ball at both leads. Each 200 ms extraction ran before the 300 ms extraction on that clip. Warm caches and model initialization affect timing. Neither number measures live forecasting latency. The shortest prefixes offer very little movement evidence. There is no 100 ms result at 25 fps.

## Reproduce from the repository root

The first step needs runs/ipl23.zip and runs/batter-scan/ipl.zip. Step two uses the original WSL environment and local model weights. The transfer step also uses WSL. The other commands use the CPU environment and the existing development cache. The previous-model comparison requires runs/dev-diagnosis/logits.json from scripts.replay_development.

~~~text
python -m scripts.hierarchy_clips
python -m scripts.extract_hierarchy_clips
python -m scripts.train_hierarchy_study
python -m scripts.train_hierarchy_study --include-provisional
python -m scripts.transfer_hierarchy
python -m scripts.report_hierarchy
~~~

The output directory is runs/hierarchy. The scripts use fixed experiment filenames. Preserve the directory before repeating the study.
Run python -m scripts.transfer_hierarchy in the original WSL environment after training and before scripts.report_hierarchy to fit both transfer candidates. The standard training CLI also accepts --hierarchical for end-to-end training. Existing bundles default to ordinal interpretation.
