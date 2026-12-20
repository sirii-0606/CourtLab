# Stage 2 collection and 100 ms verification

## Real footage for offline review

The 52 files in [real/videos](real/videos/) are single-view 25 fps broadcast clips from 16 matches. All four batters belong to the existing training cohort. Keep them out of held-out evaluation. Media stays local and is ignored by Git.

| Cricsheet ID | Batter | Matches | Clips | Good | Acceptable | Poor | Unclear |
|---|---|---:|---:|---:|---:|---:|---:|
| ba607b88 | Virat Kohli | 7 | 19 | 8 | 6 | 3 | 2 |
| d027ba9f | Kane Williamson | 7 | 19 | 9 | 7 | 3 | 0 |
| b681e71e | Glenn Maxwell | 5 | 10 | 7 | 3 | 0 | 0 |
| 30a45b23 | Steve Smith | 1 | 4 | 2 | 1 | 1 | 0 |
| Total | | 16 unique | 52 | 26 | 17 | 7 | 2 |

These are single-pass, unblinded AI screening estimates. [Screening notes](real/screening.csv) include provisional shot descriptions and visual reasons. Add S2_ to each ID to locate the clip. The grades use 2 for good, 1 for acceptable and 0 for poor. Outcomes cannot establish execution. Keep this file hidden from independent reviewers and models. Highlight selection biases the mix.

[Pending actions](real/pending.jsonl) contain no grade, impact timestamp or contact result. The schema's other shot placeholder is unreviewed. Exclude this entire queue from training and evaluation. The side slot holds an oblique broadcast view. No second camera or measured sync is available. Some clips open with a previous play or transition. Isolate a continuous delivery, mask score graphics, check the visible prefix and collect two independent offline reviews of shot, execution and impact interval before testing eligibility. Keep the upload workflow unchanged.

### Sources and checks

- 41 clips from [Cricket Shots IPL 2023](https://www.kaggle.com/datasets/taarunsridhar/cricket-shots-ipl-2023). These selected matches are from 2022 despite the archive title. All 1,922 source members screened at 25 fps by MP4 timing metadata.
- 11 clips from [Cricket Delivery Videos](https://huggingface.co/datasets/taha1418/Cricket_Delivery_Videos/tree/08bf48089f8a7fe10e697269a341249f5dc0c5d5), covering India versus South Africa in 2022 and England versus Australia in 2024. Keep broadcast footage restricted to local review pending rights clearance.
- Score and striker metadata from [Cricsheet](https://cricsheet.org/downloads/) under [ODC-By](../batter_cohort/CRICSHEET-LICENSE.txt). Match ID, team score and completed legal balls before each delivery identify the striker. The archive member and manifest SHA-256 identify the source video.
- Run `python -m scripts.stage2_real` from the repository root with runs/ipl23.zip, runs/stage2-source/video*.mp4 and runs/batter-scan/{ipl,odis,t20s}.zip. The script checks the scorecard matches and rebuilds the pending manifest. The main cohort and manual archive passed ID and checksum checks. The manual archive has a shared unverified player ID, so actual player separation there remains unknown.
- The mirrored and re-encoded scan found no matches against the 106 cohort or 60 manual clips. Four within-queue similarity flags were different deliveries based on scoreboards and visual inspection. IPL43 and IPL794 each resemble IPL795. IPL1194 resembles IPL1208, and IPL833 resembles IPL1189. See runs/stage2-duplicates.json.

## Isolated 60 fps simulation

Run from the repository root. The first command regenerates all media. Skip it when the local fixture is present.

~~~powershell
python -m scripts.stage2_synthetic
python -m scripts.verify_stage2_100ms
~~~

The fixture renders front and side frames directly at 60 fps with simulated stride and bat lift differences. It contains 108 training, 27 validation and 117 test actions across 22 distinct synthetic batters. Test contains 39 actions per grade from 13 held-out synthetic batters. Simulated movement encodes the grade by design. Do not use the results to estimate real accuracy or infer technique relationships.

The verifier checks file hashes, split separation, ordered camera frames and strict frame ends earlier than earliest plausible impact minus 100 ms across all 252 actions. The CPU mock run returned 104 predictions, 13 out-of-distribution abstentions, zero extraction errors and zero frame-rate exclusions. See runs/stage2-100ms/evaluation.json. No production bundle was updated.

## Remaining evidence

No new real clip qualifies at 100 ms. Keep the 50 fps floor. Find original 50/60 fps delivery footage with resolved batter identity, repeated sessions and enough visible pre-impact activity. Confirm genuine temporal resolution and exclude slow-motion repeats and interpolation. Recruit separate held-out batters. The pilot estimate of 97 actions across 13 real held-out batters still needs reassessment. Seek more poor executions for Maxwell, additional sessions for Smith and coverage of the other four pilot batters. Audit pose, tracking gaps, synchronization and latency before reporting real GPU performance.
