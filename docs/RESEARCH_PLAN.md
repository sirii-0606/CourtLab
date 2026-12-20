# Pre-impact shot quality and batting technique

PitchLab research proposal and work plan, 19 December 2026

Can a batter’s movements before impact predict how well they execute a shot? The second question is how stance, footwork and swing patterns relate to execution within a batter and across batters. The project will test both questions as a research proof of concept.

## What the prototype should demonstrate

Given one batting action, the prototype should estimate the probability of poor, acceptable or good execution at 500, 300, 200 and 100 milliseconds before impact. It should show which observations were usable and withhold a prediction when evidence is insufficient or unfamiliar.

Two batters may execute equally effective shots with different backlifts. The study will examine whether changes in each batter’s timing or movement accompany changes in execution. An unusual stance alone carries no penalty. Any relationship we find is an association and cannot establish that changing the stance would improve the shot.

The demonstration will show a video stopped at each cutoff, a probability timeline and a comparison of movement patterns. Uploads require no annotation. Research labeling remains a separate activity. Coaching advice, bowler analysis, production deployment and real-time operation are outside this study.

## What the existing work establishes

The 19 December retraining audit records 106 additional clips from 17 batters. Fourteen batters contributed 92 training clips, of which 90 passed the forecast input checks. Three different batters contributed 14 validation clips. The software passed 37 Python and nine dashboard tests.

The separate 60-clip GPU audit compared shot names. On 52 clips with a prediction from both runs, the earlier model matched 11 archive labels and the new model matched 13. Both recognized two of six cover drives. Three clips lacked an impact estimate, and two files shared footage. Some player identities remain uncertain.

Those results demonstrate a working pipeline. They leave the quality question open because the archive lacks dependable execution grades. The anonymous comparison also leaves individual effects untested. Retain those clips for diagnostics and reserve fresh footage for the main experiment.

Evidence files in the repository include docs/BATTER_RETRAIN_HANDOFF.md and artifacts/batter-refresh/REPORT.md.

# Study design and safeguards

## Define the outcome before training

Use one delivery as the unit of analysis. Two reviewers independently watch the full action in a blinded review workflow without model output, prior reviewer grades or match score/runs information where feasible. They judge control of the intended stroke, timing and coordination in context. Record the evidence for each grade and a plausible impact interval (`[earliest_ms, latest_ms]`). Allow different ways to achieve control.

Grade poor (`0`) when a clear breakdown disrupts execution, acceptable (`1`) when the stroke remains controlled despite a visible limitation, and good (`2`) when the batter executes the intended movement with clear control. Mark uncertain intent, obscured action or unresolved disagreement as unknown. Exclude unknown targets from the loss. Test these proposed anchors on a small pilot before adopting them.

Record contact success, shot family and runs separately. An edge can reach the boundary and a controlled defensive shot can score zero. Neither result determines the grade. Keep acceptable as its own class in both evaluation and the demonstration interface. Any secondary good-versus-poor analysis must disclose how many middle grades were omitted.

## Protect the prediction boundary

Link front and side recordings of the same action under one ID. Record camera angle (`front_on`, `side_on`, `oblique`), timing uncertainty and missing views. Use the earliest plausible contact time as the reference (`min(timestamp_interval_ms)` when an impact interval is recorded, otherwise the annotated impact timestamp). Enforce discrete frame cutoffs using **frame end-timestamps** (`(idx + 1) * (1000 / fps) < earliest_contact_ms - horizon_ms`) so no partial exposure window crosses the boundary. For a possible impact between 980 and 1,020 ms, the 200 ms forecast can use only frames ending strictly before 780 ms. Require at least `50 fps` for the `100 ms` horizon and `25 fps` for `200 ms` and earlier horizons; tag lower-FPS clips cleanly at `100 ms` rather than leaking near-contact motion. Exclude misses without a reliable timing reference from the primary analysis and report their count.

Apply the cutoff before detection, tracking, smoothing or normalization. Use backward differences and causal temporal models. Keep full-video timing review and replay separate. Change every frame from the cutoff onward and require identical forecast inputs and outputs with the reference time fixed.

## Separate style from identity

Keep each player, session, action, video and source hash in one partition. Check for both re-encoded and **horizontally mirrored** duplicate deliveries across partitions using frame-signature comparison in addition to file hashes. Enforce consistent handedness per batter across actions unless a switch-hit or reverse-sweep is explicitly tagged. Balance or stratify camera angles across partitions so recording angle does not confound execution grade. Fit preprocessing on training data and select models, thresholds and temperature calibration on validation data only. Keep the final test sealed until the evaluation protocol is frozen.

Within development data, compare repeated strokes of the same family by the same batter. Separate each batter’s average movement and baseline pre-cutoff trajectory from their deviations around it (`x - baseline` and pre-cutoff trajectory DTW distance). Compare those patterns across batters while accounting for camera angle and session. Evaluate generalization on unseen batters without fitting their histories. Report individual comparisons with sparse support (fewer than five deliveries of the same shot family spanning at least two grades) and shared shot-family comparisons with fewer than five qualifying batters as inconclusive.

# Work plan and decision points

After design review, proceed in five stages. Use the evidence at each stage to decide whether to continue.

## 1. Pilot the labels

Include controlled defensive shots, mistimed boundaries and contrasting strokes by the same batter. Produce a grading guide, timing intervals, a per-action disagreement table and quadratic weighted inter-reviewer agreement. Confirm the minimum reliability criteria before scoring the pilot (proposed starting gates: technique overall quadratic weighted $\kappa_w \ge 0.70$, contact unweighted $\kappa \ge 0.75$, shot family unweighted $\kappa \ge 0.85$, median contact-time difference $\le 33\text{ ms}$, and $\le 15\%$ unresolved/unknown grades on unobstructed clips). Revise unclear anchors and repeat if the pilot fails.

## 2. Freeze the evaluation protocol

Estimate sample size from pilot grades and between-batter variance (intraclass correlation). Collect missing examples, verify identities, screen for re-encoded duplicates and publish the split manifest and protocol config. We propose 200 ms as the primary horizon on fresh data. Report all four (`500, 300, 200, 100 ms`). Document the minimum useful improvement, acceptable coverage and uncertainty criteria before opening the holdout.

## 3. Test what each feature adds

Start with the validation baseline floor: class frequencies (including the MAE-optimal prior), a shot-type-only marginal prior, and a simple pooled movement model. Compare pose alone, pose with bat and visible ball tracks, the same temporal model with optional frozen DINOv3 features, and an ablation adding **training-only full-video dynamics auxiliary supervision** (predicting post-cutoff swing dynamics as an auxiliary training target while keeping all model inputs, trackers and scalers strictly pre-cutoff at both training and test time). Keep SAM 3D Body frozen. Use identical partitions, horizons and missing-data masks, and perform model and threshold selection on validation data only. Audit pose visibility, continuity gaps in bat and ball tracks (note: the 19 December audit found bat gaps in 36/57 clips and ball gaps in 55/57 clips, which can bottleneck track-augmented ablations unless improved or documented), synchronization uncertainty and time per forecast. Resolve any leakage before evaluating accuracy.

## 4. Evaluate both research questions

Compare mean absolute grade error on the 0–2 scale—reporting both continuous expected-grade MAE $|y - (p_1 + 2p_2)|$ and discrete class MAE $|y - \hat{y}|$—against the strongest validation-selected baseline. Report paired differences with 95% intervals from resampling whole players, **Area Under the Risk–Coverage Curve (AURC)**, class confusion matrices, calibration (Brier/ECE), prediction coverage, and subgroup breakdowns by camera angle (`front_on`, `side_on`, `oblique`, `dual_view`) and delivery context. Score baselines on both 100% coverage and the exact non-abstained action IDs chosen by the model, and list abstentions explicitly so rejecting hard cases cannot hide errors.

Plot each batter’s movement and pre-cutoff trajectory deviations (DTW) against execution grades. Require at least five qualifying batters per shot family before declaring a shared trend. Check whether associations persist across sessions and after removing one batter at a time (leave-one-batter-out). Report effect sizes, uncertainty and exceptions. A shared trend and a player-specific trend are separate findings.

## 5. Demonstrate and conclude

Deliver reproducible runs and a walkthrough of successes and failures. Claim predictive evidence only if the held-out gain meets the agreed threshold and coverage, with uncertainty excluding no improvement. Report unresolved hypotheses even if the prototype works.
