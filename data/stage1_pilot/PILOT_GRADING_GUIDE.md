# Stage 1 Pilot Grading Guide (v1.0)

This guide governs the **24-clip blinded two-reviewer calibration pilot** (`data/stage1_pilot/manifests/pilot_v1.jsonl`) required by [docs/RESEARCH_PLAN.md](../../docs/RESEARCH_PLAN.md) and [configs/research_protocol_v1.yaml](../../configs/research_protocol_v1.yaml) before full-scale labeling and real-video model training.

---

## 1. Blinding & Independence Rules

1. **Two independent reviewers** (e.g., `reviewer_a` and `reviewer_b`) grade all 24 clips separately.
2. In the PitchLab **Annotation** tab:
   - Load manifest: `data/stage1_pilot/manifests/pilot_v1.jsonl`
   - Check **`Blinded pilot mode`** before selecting clips.
   - Enter your unique **Reviewer ID** (`reviewer_a` or `reviewer_b`).
3. Do **not** view model outputs, other reviewers' grades, or match scoreboard outcomes/runs (`4`, `6`, `0`, dismissal) as grading cues. Blinded mode hides prior grades and match outcomes and writes your independent review to the audit log without overwriting the shared manifest.
4. **Do not penalize unusual stances or backlifts**: Two batters can execute equally controlled shots with very different setups. Judge control, timing, and coordination in context—never cosmetic orthodoxy.

---

## 2. Execution Grade Anchors (`Technique Quality: 0 / 1 / 2 / unknown`)

Grade **intended execution control**, completely separate from runs scored:

| Grade | Label | Anchor Definition | Important Edge Case |
| :--- | :--- | :--- | :--- |
| **`2`** | **Good** | Batter executes the intended stroke with clear control, decisive footwork/weight transfer, steady head over the line, and clean bat approach. | A textbook **0-run defensive block** is **`2 (Good)`**. |
| **`1`** | **Acceptable** | Stroke remains controlled despite a visible limitation (e.g., slight head drift, slightly short stride requiring hand reach, or minor late adjustment). | Keep **`Acceptable`** as its own class; do not force borderline shots to `0` or `2`. |
| **`0`** | **Poor** | Clear mechanical breakdown disrupting execution (severe loss of balance, head falling off-line, rooted/lunging misjudgment, or uncontrolled cross-bat heave). | A mistimed top-edge flying for **4 or 6** is **`0 (Poor)`** (with contact `edge` or `miscued`). |
| **`unknown`** | **Unknown** | Action is obscured, severely blurred, cropped so key body/bat mechanics cannot be read, or batter intent is genuinely ambiguous. | Masked from training loss; **never** coerce `unknown` to `0`. |

Also rate any clearly visible rubric attributes (`head_stability`, `footwork_stride`, `balance_alignment`, `backlift_bat_path`, `body_rotation`); leave any occluded/unobservable attribute as `unknown` (especially on single-view broadcast footage). Always write a 1-sentence **rationale** noting the visual evidence behind your grade.

---

## 3. Separate Task Labels

- **Contact Success** (observed at/after impact—never leaked to pre-contact inputs):
  - `clean`: Middle/sweet spot of bat face, controlled intended exit (includes soft controlled defensive blocks).
  - `edge`: Outside, inside, top, or bottom blade-edge deflection (even if it goes for 4).
  - `miscued`: Off-center face/splice/toe contact with unintended trajectory or mistimed pop-up.
  - `miss`: Bat fails to make contact with ball (play-and-miss, beaten onto pads/stumps).
  - `unknown`: Contact point cannot be verified from the video.
- **Shot Family** (based on **intended** stroke — v1.1 clarified anchors after Round 1 pilot):
  - **Camera-geometry rule (behind-bowler broadcast view)**:
    - **Right-Handed Batter (RHB)** (chest faces viewer's left): **Viewer's LEFT = Off-side** (`cover_drive`, `cut`); **Viewer's RIGHT = Leg-side** (`pull`, `flick`).
    - **Left-Handed Batter (LHB)** (chest faces viewer's right): **Viewer's RIGHT = Off-side** (`cover_drive`, `cut`); **Viewer's LEFT = Leg-side** (`pull`, `flick`).
    - **Straight back toward camera / bowler** = `straight_drive`.
  - **Lofted-shot rule**: Any **intentionally lofted / aerial hit** (ball deliberately lifted over the infield rather than driven along the ground) is labeled **`other`** (except aerial hooks/pulls, which remain **`pull`**). Grounded off-side drives = `cover_drive`; grounded straight drives = `straight_drive`.
  - **Cut vs. Cover Drive vs. Pull vs. Flick**:
    - `cut`: Short/wide delivery on the **off-side**, struck square or behind point with horizontal/angled bat (typically back foot).
    - `cover_drive`: Full/good-length delivery driven **along the turf forward of square on the off-side** with vertical bat.
    - `pull`: Short-pitched delivery struck across to the **leg-side** (includes hook shots, grounded or aerial).
    - `flick`: Full/good delivery on stumps/pads whipped with wrists to the **leg-side**.
    - `defensive`: Compact dead-bat block neutralizing the delivery.
    - `other`: Intentionally lofted drives/slogs, sweeps, reverse sweeps, ramps, or unclassifiable improvisations.

---

## 4. Plausible Impact Timing Interval (`[earliest_ms, latest_ms]`)

Use `←` and `→` (`±1 frame`) at `0.25x` or `0.5x` speed:
1. Find the **earliest frame** where bat-ball contact could plausibly begin → press **`C`** (`Mark Bat-Ball Contact`) and enter that timestamp in **Earliest Plausible Contact (ms)**.
2. Step forward to the **latest frame** where contact could plausibly still be occurring → enter that timestamp in **Latest Plausible Contact (ms)**.
3. PitchLab uses `earliest_ms` (and frame end-timestamps strictly `< earliest_ms - H`) as the strict pre-contact prediction boundary. **Err 1 frame early rather than 1 frame late.**
4. If the delivery is a `miss` with no reliable closest-approach timing reference, leave `bat_ball_contact` and the interval unset (`null`).

---

## 5. Pre-Registered Stage 1 Reliability Gates

Confirm these criteria before scoring (`configs/research_protocol_v1.yaml`):

| Gate | Pass Threshold | If Below Threshold |
| :--- | :--- | :--- |
| Technique overall — quadratic weighted $\kappa_w$ | `>= 0.70` | Inspect the disagreement table, refine unclear anchors, bump rubric version, and repeat pilot. |
| Contact success — unweighted $\kappa$ | `>= 0.75` | Re-align `edge` vs. `miscued` and `clean` vs. `miscued` examples. |
| Shot family — unweighted $\kappa$ | `>= 0.85` | Re-align boundary cases (`cover_drive` vs. `straight_drive`, `pull` vs. `other`). |
| Contact timing — median $\|\Delta t\|$ | `<= 33.0 ms` | Re-align on choosing the earliest impact frame rather than post-contact recoil. |
| Unknown grade rate (unobstructed clips) | `<= 15%` | Audit clip quality / framing criteria for Stage 2 collection. |

---

## 6. Running the Pilot Studio & Reliability Report

Start the local PitchLab Annotation Studio pointed at this Stage 1 pilot manifest:

```powershell
$env:PITCHLAB_ANNOTATION_MANIFEST = "data/stage1_pilot/manifests/pilot_v1.jsonl"
$env:PITCHLAB_JOBS_DIR = "runs/stage1-pilot"
python -m cricketlab serve --open
```

Then open the **Annotation** tab, toggle **`Blinded pilot mode`** ON, and have `reviewer_a` and `reviewer_b` grade all 24 clips independently.

Once both reviewers finish, generate the Stage 1 reliability report, disagreement table, and Stage 2 sample-size/ICC estimate:

```powershell
python -m cricketlab pilot-report `
  --audit-file runs/stage1-pilot/review_audit.jsonl `
  --manifest data/stage1_pilot/manifests/pilot_v1.jsonl `
  --output runs/stage1-pilot/pilot_report.json
```
