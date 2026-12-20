# Stage 1 Pilot Report (Round 2 (v1.1 + 1-frame zoom)) — Two-Subagent Blinded Rubric Stress-Test

> **Governance Notice**: Both reviewers below are blinded AI vision subagents (`ai_rubric_a_biomech` and `ai_rubric_b_control`). Use these results to verify rubric clarity, timing precision, and Stage 2 sample-size planning; human adjudication is still required before claiming human-verified ground truth.

## 1. Stage 1 Reliability Gates

| Gate | Value | Threshold | Result |
| :--- | :---: | :---: | :---: |
| `technique_kappa` | `0.8674` | `0.7` | **PASS** |
| `contact_kappa` | `1.0` | `0.75` | **PASS** |
| `shot_type_kappa` | `0.9501` | `0.85` | **PASS** |
| `contact_timing_median_delta_ms` | `0.0` | `33.0` | **PASS** |
| `unknown_grade_rate` | `0.0` | `0.15` | **PASS** |

- **Overall Stage 1 Gate Status**: `PASSED ALL GATES`
- **Technique exact agreement**: `91.7%` · Quadratic weighted $\kappa_w = 0.8674$ · Severe `0`-vs-`2` disagreements: `0`
- **Contact exact agreement**: `100.0%` (`24/24`) · $\kappa = 1.0$
- **Shot family exact agreement**: `95.8%` · $\kappa = 0.9501$
- **Timing interval overlap**: `100.0%` (`24/24`) · Median $|\Delta t|$ = `0.0 ms` · Max = `42.0 ms`
- **Grade distribution**: Rubric A (Biomechanics) = `{2: 19, 1: 3, 0: 2}` | Rubric B (Style-Neutral Control) = `{2: 20, 1: 3, 0: 1}`

## 2. Technique Disagreements (Rubric A vs. Rubric B)

| Action | Player | Rubric A (Biomech) | Rubric B (Control) | Archive Runs / Out |
| :--- | :--- | :---: | :---: | :---: |
| `BS_0190` | `CS_b681e71e` | `0` | `1` | `6` / `False` |
| `BS_0323` | `CS_b681e71e` | `1` | `2` | `4` / `False` |

## 3. Shot-Family Disagreements (Rubric A vs. Rubric B)

| Action | Rubric A | Rubric B | Archive Label (Unblinded Check) |
| :--- | :--- | :--- | :--- |
| `BS_0190` | `other` | `pull` | `pull` (`hook`) |

## 4. Largest Contact-Timing Deltas (> 33 ms)

| Action | Rubric A Interval (ms) | Rubric B Interval (ms) | |Δ Earliest| (ms) | Intervals Overlap? |
| :--- | :---: | :---: | :---: | :---: |
| `BS_0010` | `[1280.0, 1320.0]` | `[1240.0, 1320.0]` | `40.0` | `True` |
| `BS_0030` | `[791.0, 833.0]` | `[749.0, 833.0]` | `42.0` | `True` |
| `BS_0173` | `[800.0, 880.0]` | `[760.0, 840.0]` | `40.0` | `True` |
| `BS_0450` | `[640.0, 720.0]` | `[600.0, 680.0]` | `40.0` | `True` |
| `BS_0453` | `[800.0, 880.0]` | `[760.0, 840.0]` | `40.0` | `True` |
| `BS_0567` | `[1320.0, 1360.0]` | `[1280.0, 1360.0]` | `40.0` | `True` |
| `BS_0831` | `[1517.0, 1552.0]` | `[1483.0, 1552.0]` | `34.0` | `True` |
| `BS_0885` | `[1103.0, 1137.0]` | `[1068.0, 1137.0]` | `35.0` | `True` |
| `BS_1015` | `[680.0, 720.0]` | `[640.0, 720.0]` | `40.0` | `True` |
| `BS_1198` | `[1040.0, 1080.0]` | `[1000.0, 1080.0]` | `40.0` | `True` |

## 5. Stage 2 Sample-Size & ICC Estimate (from Agreed Pilot Grades)

- Agreed usable pilot actions: `22` across `8` batters
- Grade counts (`0 / 1 / 2`): `{'0': 1, '1': 2, '2': 19}` · Mean = `1.8182`, SD = `0.5011`
- Between-batter ICC: `0.0` · Design effect (`m=8`): `1.0`
- Recommended held-out test size (`±0.1` MAE 95% half-width): **`97` actions** across **`13` unseen batters** (≈ `87` total players for a 70/15/15 split).
