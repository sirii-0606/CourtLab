# PitchLab batting retrain handoff

**Current direction** — Start with the [research proposal and work plan](RESEARCH_PLAN.md). It supersedes the next-work list below. The project focuses on pre-impact execution quality and technique relationships. Implementation is paused for design review.

## Current state on 19 December 2026

Both fits and both external evaluations completed. Read [the comparison](../artifacts/batter-refresh/REPORT.md) and [per-clip results](../artifacts/batter-refresh/comparison.csv) first. The dashboard uses the existing full_model.joblib. Do not promote either experimental model on the basis of the external test. The earlier checkpoints are archived locally in runs/batter-retrain-checkpoints.md.

- 106 additional clips represent 17 recurring batters with two to five shot families per player. The 92 train actions cover 14 batters and 41 matches. The 14 validation actions cover three other batters and eight matches. Four training IDs were also found in a reviewed subset of earlier pilot footage. See [the cohort index](../data/batter_cohort/index.csv).
- BS_0008 and BS_0126 duplicate pilot deliveries under different encodings. The build excludes both. Check prior_overlap_initial.json and runs/batter-duplicates.log. BS_0442 and BS_0714 failed forecast mask checks. The final forecast used 90 examples, replay used 89. Neither archive contains the two repeats. The separate heads matched 7/14 validation shot labels before contact, 4/14 replay and 4/14 scoring buckets.
- The 60 anonymous test clips remain unchanged. On 52 paired forecasts, agreement rose from 11 to 13. Cover drives remained 2/6. The new forecast released 51 predictions. Three impact failures, five insufficient inputs and one unfamiliar input accounted for the other nine. AT_HOOK_04 repeats footage from AT_HOOK_01. Both were kept for comparability. See reuse.json.
- No reliable good/bad or contact-quality targets were available. A four is a scoring outcome. It does not prove clean contact. Conditional similarity uses the supplied player ID only when present in the training gallery. Anonymous performance cannot validate personalization.
- The 37 Python and nine UI checks passed separately from the GPU audit. Logs include runs/batter-tests-final.log and runs/batter-ui.log. The automatic preview was smoke-tested on AT_COVER_01. Forecast correctly predicted cover drive, while replay predicted cut.

## Next work for a future session

1. Build a separate labeled development set for cover drives, cuts, flicks and straight drives. Include failed strokes and dots along with boundaries. Verify the striker, match, physical delivery, impact interval, shot family, contact and execution separately in the training workflow. Leave uploads annotation-free.
2. Clean up alternate encodings and confirm all test player identities before claiming player-disjoint performance. Keep a fresh holdout sealed. Compare anonymous and personalized outputs with independent reference footage within an approved evaluation design. Never mix a player's actions across train, validation and test.
3. Check tracking gaps and late automatic impacts, especially on lofted strokes. Validate abstention, calibration and shot confusion on development players. Only consider a deployment change after independent evaluation. Do not optimize on these 60 examples.

## Reproduction and recovery

The commands below are for reproduction or a future interrupted run. Preserve the completed artifacts and use a separate workspace copy for a fresh experiment. From PowerShell at the project root, check for existing processes before restarting any writer.

```powershell
Get-Content runs/batter-base.log -Tail 12
(Get-Content artifacts/batter-refresh/base/results.jsonl | ConvertFrom-Json | Sort-Object clip_id -Unique).Count
wsl.exe bash -lc "ps -eo pid,etime,args | grep '[s]cripts.run_analysis_testset'"
```

If the process stopped before the CSV and report appeared, resume from the same output directory. Run in WSL from the repo root. Do not pass --no-resume. Successful clip IDs are skipped. For retried errors use the final row by clip ID. Never run two writers at once.

```bash
export TORCH_HOME=.models
export PYTHONPATH=.:.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94
~/.venvs/sam3d-pilot/bin/python -m scripts.run_analysis_testset --bundle artifacts/cricket-real-pilot-84/ablations/baseline_5.joblib --output artifacts/batter-refresh/base >> runs/batter-base.log 2>&1
```

## Inputs already prepared

- Source [rokmr/cricket-shot](https://huggingface.co/datasets/rokmr/cricket-shot) is already in data/hf_cricketshot_full/downloads/hf_cricketshot/cricketshot.tar.gz. The 1,250 train members were scanned separately under runs/batter-scan. No need to download the videos again.
- I read score strips and transcribed candidate match states in scripts/scoreboard_candidates.txt and test states in scripts/scoreboard_test.txt. [Cricsheet](https://cricsheet.org/downloads/) supplies the match records under ODC-By. Original ZIPs in runs/batter-scan are ipl, psl, bbl, odis, tests and t20s. Their source pattern is https://cricsheet.org/downloads/ipl_json.zip with the corresponding competition substituted. Keep attribution and license.
- Reproduction order if needed is python -m scripts.scan_batting_archive, python -m scripts.resolve_scoreboards, python -m scripts.build_batter_cohort, python -m scripts.batter_windows. The lookup is runs/batter-scan/joins.json. Do not re-index against another archive version. The numeric IDs in the score sheets refer to runs/batter-scan/members.json.
- Match IDs, registry IDs, action IDs, video IDs and hashes are checked. Only unique scorecard joins are admitted. A runs field is the batter's runs from that delivery, never an automatic technique or contact grade.
- Keep data/analysis_testset/manifest.json and videos unchanged. These are the 60 external test clips, separate from the 13 pilot test clips. Scoreboards excluded known overlapping batters and matches. Some test IDs are unknown. The one player and one session in checks.json for test are shared placeholders. Never claim complete real player separation for this archive. Keep the 60 as an external descriptive audit, never use them for fitting, temperature selection or model selection.
- Frozen previous results are artifacts/analysis-testset-rerun-20261218/results.csv, snapshots.jsonl and COMPARISON.md. The published run analyzed 57 of 60, graded 46, abstained 11, and matched 11 of 57 archive shot classes using baseline_5.joblib. Preserve this directory. The dashboard full_model.joblib is a different bundle.


### Fitting and evaluation

Use the WSL exports above. The model receives no frames at or after the estimated cutoff. Estimated boundaries in scripts/batter_cutoffs.json are the first excluded frame, pending review with three frames of uncertainty. Regenerate the feature cache if the extractor code changes. The scorecard and duplicate checks are offline preparation. No test outcomes enter fitting.

```bash
export HF_HUB_OFFLINE=1
py=~/.venvs/sam3d-pilot/bin/python
$py -m scripts.extract_batter --enable-dino
$py -m scripts.train_batter --enable-dino
$py -m scripts.batter_replay --enable-dino
bash scripts/finish_batter_run.sh
$py -m scripts.audit_batter_tracks
$py -m scripts.testset_reuse
$py -m scripts.report_batter
```

The finish script waits up to 40 minutes for the frozen control and replay training. It runs external cache extraction, comparison and replay evaluation. Check runs/batter-finish.log for the completed run. Each NPZ contains the action IDs used in fitting. All reported timings are offline measurements.



### Manual experimental preview

Use a new recording in WSL with the exports above. Pass an optional registry ID from the local index only if you know the player. Omit --player-id for the shared model. Impact estimation is automatic. Never treat a training clip as proof that the model works. The preview prints a pre-contact forecast and a separate replay ranking. No coach annotation is requested. Poor tracking or unfamiliar inputs may cause abstention.

```bash
~/.venvs/sam3d-pilot/bin/python -m scripts.analyze_batter --enable-dino --video /path/to/new.mp4 --player-id CS_ba607b88
```


### Restore the original dashboard if stopped

```bash
bash scripts/run_real_wsl.sh serve --port 8778 --artifacts-dir artifacts/cricket-real-pilot-84 --bundle artifacts/cricket-real-pilot-84/ablations/full_model.joblib
```

Check http://127.0.0.1:8778/api/runtime. For the software tests use python -m unittest discover -s tests and npm.cmd run test:ui.
