# PitchLab Coach Rubric (v1.0)

This rubric defines the operational grading standards for manual cricket batting annotation in **PitchLab** (`rubric_version: "1.0"`). Its machine-readable configuration lives in [configs/rubric_v1.yaml](../configs/rubric_v1.yaml) and its schema contracts live in [docs/DATA_DICTIONARY.md](DATA_DICTIONARY.md).

> **Core Grading Principle:** Score **technique quality** strictly on the batter's **pre-contact and execution mechanics** (stance through front-foot plant and bat approach), **not** on whether a fielder happened to drop a catch or a top-edge went for four. Record contact quality (`ContactLabel`) and match result (`OutcomeLabel`) in their separate fields so the model never conflates lucky outcomes with sound technique.

---

## 1. Overall Technique Quality (`technique.overall`)

Technique is graded on a 3-level ordinal scale (`0`, `1`, `2`), plus `"unknown"` when video evidence is insufficient.

| Code | Label | Operational Definition | Visual Examples | Counterexamples (Do Not Misclassify) |
| :--- | :--- | :--- | :--- | :--- |
| **`2`** | **Good** | Mechanically sound, repeatable batting execution matched to the delivery's line and length. Head stays still and aligned over the line of the ball, footwork transfers weight decisively to the pitch (or deep into the crease on back-foot shots), bat comes down on a clean plane from a controlled backlift, and shoulders/hips rotate in sequence without loss of balance. | **Example:** On a full outside-off delivery, batter takes a crisp forward stride to the pitch, head stays level over the front knee, high front elbow guides a straight-batted cover drive through the line with balanced finish. | **Counterexample:** Batter slashes with hard hands and head falling to the off-side, top-edges over third man for 4 — **NOT Good** (grade `0` or `1` on technique; contact `edge`). |
| **`1`** | **Acceptable** | Functional shot with minor technical compromises that still allow controlled contact, though consistency under higher pace/movement would suffer. Typically 1–2 minor flaws (e.g., slight head drift, slightly short stride requiring a reach, slightly open bat face or angled backlift, or mild off-balance recovery) without a fundamental breakdown. | **Example:** On a good-length ball, batter plants slightly short of the pitch so they reach moderately with the hands, but head remains reasonably steady, balance holds, and bat path stays broadly aligned for a controlled drive or push. | **Counterexample:** Batter completely loses shape, falls backward across the stumps, and swings wildly across the line — **NOT Acceptable** (grade `0: Poor`). Also do not downgrade a textbook defensive block to `1` simply because it scored 0 runs — a textbook defence is **`2: Good`**. |
| **`0`** | **Poor** | Clear mechanical breakdown creating high dismissal/miscue risk regardless of result. Major faults in two or more rubric attributes—or one severe fault such as head falling violently away from the ball, planting far from the line/length with locked knees, wild cross-batted heave against a straight full ball, severe loss of balance/stumbling, or badly crooked bat plane. | **Example:** On a full delivery on off stump, batter stays rooted on the back foot, falls over toward the off-side with head dropping, and drags an angled bat across the line. | **Counterexample:** Batter plays a well-aligned, balanced forward defensive stroke to a sharp outswinger that beats the outside edge by millimeters — **NOT automatically Poor**; if head, stride, balance, and bat path were sound, grade technique `1` or `2` and set contact to `miss`. |
| **`"unknown"`** | **Unknown** | Evidence is genuinely insufficient to judge technique reliably (e.g., severe motion blur, heavy camera occlusion of upper/lower body, cut-off frame cropping legs and bat, or corrupted clip). | **Example:** Umpire walks directly in front of the camera during stride and downswing; batter's body and bat are occluded until after contact. | **Counterexample:** Batter misses the ball on a clearly visible wild slog — that is **NOT Unknown**; technique is clearly observable (`0: Poor`, contact `miss`). |

### Handling `"unknown"` in Training & Evaluation

- **`"unknown"` is masked out of the loss function** during training and excluded from technique accuracy/kappa evaluation.
- **Never coerce `"unknown"` to `0 (Poor)`.** Mapping unclear clips to `Poor` corrupts the ordinal scale and biases the model toward predicting poor technique whenever visibility drops.

---

## 2. Five Coach Rubric Attributes (`technique.attributes`)

Each attribute is independently rated `0 (Poor)`, `1 (Acceptable)`, `2 (Good)`, or `"unknown"` (when that body region is occluded in the available view). Attributes inform auxiliary multi-task heads (`loss_weights.attributes = 0.4`) and explainable coaching feedback.

| Attribute Key | Focus & Inspection Window | `2 (Good)` | `1 (Acceptable)` | `0 (Poor)` |
| :--- | :--- | :--- | :--- | :--- |
| **`head_stability`** | Level eyes and steady head trajectory from `trigger` through `front_foot_plant` and pre-contact (`front` + `side`). | Head stays still, eyes level, positioned over/slightly inside the line of the ball; minimal lateral fall or vertical bob. | Minor head drift or slight tilt during stride, but eyes track the ball cleanly without pulling off the line. | Head falls away (toward leg or off), jerks upward early ("pulling out of the shot"), or drops sharply off-line before contact. |
| **`footwork_stride`** | Directional intent and decisive movement from `stride_start` to `front_foot_plant` relative to ball line & length (`side` + `front`). | Decisive stride to the pitch of full deliveries or crisp back-and-across transfer on short balls; front foot points near target line without blocking bat swing. | Slightly short or slightly late stride requiring mild adjustment with the hands, or slightly closed/open toe alignment, yet still reaches a workable hitting zone. | Rooted feet ("cement boots"), lunging/over-striding wildly, stepping away to leg-side exposing stumps, or planting far outside/inside the ball's line. |
| **`balance_alignment`** | Center-of-mass control and base of support from `front_foot_plant` through pre-contact (`front` + `side`). | Stable athletic base, soft bent knees, weight transferring smoothly into the shot (front foot for drives, back/balanced for cuts/pulls) with no stumbling. | Mild weight lag (slightly back on a front-foot shot) or minor post-plant sway that the batter recovers without losing posture. | Falling backward or sideways, knees locked stiffly, front leg collapsing, or off-balance lunge leaving the batter unable to adjust. |
| **`backlift_bat_path`** | Bat pickup from `backlift_start` / `backlift_peak` into the pre-contact downswing plane (`front` + `side`). | Controlled backlift (angled cleanly toward slips/gully or straight depending on shot) transitioning smoothly into a full, straight or shot-appropriate bat face path. | Slight loop, mildly closed/open face during pickup, or minor late wrist correction, but bat enters the hitting zone cleanly enough for control. | Severe wrap-around behind legs, extreme cross-bat chop against a straight ball, collapsing front elbow dragging the bat face crookedly across the line. |
| **`body_rotation`** | Hip-shoulder coil and rotational alignment matching the intended shot family (`front` + `side`). | Shoulders stay side-on for straight/cover drives and defensive strokes, or open explosively and cleanly through the hips for pulls/cuts in proper kinematic sequence. | Mildly early shoulder opening on a drive or slightly restricted hip turn on a horizontal-bat shot without breaking bat-path control. | Completely front-on chest opening on straight-bat shots ("opening the gate"), rigid upper body with arms-only swing, or disconnected torso twisting off-balance. |

> **Single-View Note:** When annotating single-view online clips (e.g., side-on broadcast or front-on nets), grade any attribute that cannot be reliably verified from that camera angle as `"unknown"` rather than guessing.

---

## 3. Shot-Type Taxonomy (`labels.shot_type`)

Select the single best-matching shot family from the 7 classes defined in [configs/rubric_v1.yaml](../configs/rubric_v1.yaml). Classify based on the **intended stroke mechanics** (even if the batter edges or misses).

| Class | Operational Definition & Cues |
| :--- | :--- |
| **`cover_drive`** | Front-foot (occasionally back-foot punch) vertical-bat drive aimed through the off-side between extra cover and point; front foot moves toward off-side line, high front elbow. |
| **`straight_drive`** | Vertical-bat drive aimed back past the bowler (between mid-off and mid-on / straight down the ground); shoulders stay side-on and bat swings straight through the V. |
| **`cut`** | Back-foot horizontal/angled-bat stroke played square or backward of point against short/wide outside-off deliveries; weight shifts back and hands free arms through the off-side. |
| **`pull`** | Back-foot (or front-foot) horizontal-bat cross-batted stroke played into the leg-side (mid-wicket to fine leg) against short-pitched deliveries (includes hook shots). |
| **`defensive`** | Compact dead-bat forward or backward defensive block aimed at neutralizing the delivery with soft hands, bat angled slightly down, and minimal follow-through. |
| **`flick`** | Wristy leg-side stroke played off the pads/hips (through mid-wicket, square leg, or fine leg) to balls on middle/leg stump using closed/rolling wrists (includes leg-glance and on-drive played off pads). |
| **`other`** | Any stroke outside the 6 primary families—including sweeps, reverse sweeps, ramps/scoops, upper-cuts, deliberate leaves, or unclassifiable improvisations. |

---

## 4. Contact Success Boundaries (`labels.contact.contact_class`)

Contact quality is observed from the contact frame and immediate post-contact ball trajectory/deflection (used **only as a training label**, never leaked into pre-contact inputs).

| Class | Operational Definition | Boundary / Tie-Breaker Guidance |
| :--- | :--- | :--- |
| **`clean`** | Ball strikes the middle/sweet spot of the bat face cleanly, exiting in the intended direction with crisp energy transfer and full batter control. | Includes clean defensive dead-bats where the ball meets the middle of the bat softly and drops intentionally under control. |
| **`edge`** | Ball grazes or deflects off the outside edge, inside edge, top edge, or bottom edge of the bat blade (including thick edges flying past slips or inside edges onto pads). | Use `edge` whenever contact occurs on the perimeter/edge of the blade rather than the face—even if the ball runs away for a boundary. |
| **`miscued`** | Ball strikes the bat face (not an edge) off-center, off the splice/toe/sticker, or with poor timing/bat-face angle, producing an unintended trajectory (e.g., unintended lofted pop-up, jammed drag off the toe, or spliced check-shot). | **Clean vs. Miscued:** If the batter intended a grounded drive and popped it sharply up off the splice or sliced it uncontrollably, label `miscued`. **Edge vs. Miscued:** Thin/thick blade-edge deflections are `edge`; off-center face/splice/toe hits are `miscued`. |
| **`miss`** | Bat fails to make contact with the ball (play-and-miss, beaten outside off, beaten onto pads/stumps, or swing-and-miss). | Deliberate leaves (no stroke offered) should generally be excluded or labeled `shot_type: "other"` + `contact_class: "miss"` only if part of a shot-offer study; if clearly not a batting stroke, set `review_status: "rejected"`. |
| **`unknown`** | Contact point and deflection cannot be determined due to occlusion, low frame rate, or clip cutting off before contact. | Masked in loss; never coerced to `miss`. |

---

## 5. Temporal Event Marking Rules

At minimum, **every training action must have `bat_ball_contact` marked** (`timestamp_ms`). Mark additional nullable phase events (`stance`, `trigger`, `backlift_start`, `backlift_peak`, `stride_start`, `front_foot_plant`, `followthrough_end`, `action_end`) whenever clearly visible:

- **`bat_ball_contact` (`t_c`)**: Mark the **earliest frame** showing impact (or closest approach to the bat plane on a `miss`). **Err 1 frame earlier rather than 1 frame later**—marking 1 frame late risks leaking post-contact motion into the `100 ms` horizon, whereas 1 frame early preserves strict pre-contact causality.
- **Nullable Events**: If an event does not occur (e.g., no `trigger` movement) or is cropped/occluded, leave `timestamp_ms` unset (`null`) rather than inventing a timestamp.

---

## 6. Double-Annotation & Adjudication Workflow

To guarantee label reliability before training real-video models, PitchLab uses a **20–30% double-annotation overlap** and quantitative inter-rater agreement checks:

### 6.1 Calibration Pilot (First 20–30 Actions)

1. Two independent annotators (`coach_01`, `coach_02`) grade the same initial calibration batch of 20–30 diverse clips (covering all 3 technique grades, multiple shot types, and both front/side views) **blindly** (without seeing each other's grades).
2. Both annotators submit via the **Annotate Clips** studio (`POST /api/annotation/action/{action_id}`) or CLI `review`, which records each reviewer's labels in `review_audit.jsonl`.
3. Compute agreement metrics via `GET /api/annotation/agreement` (powered by `inter_rater_agreement` / `compute_dataset_agreement` in [cricketlab/annotation.py](../cricketlab/annotation.py)):
   - **Technique Overall (`0/1/2`)**: **Quadratic weighted Cohen's kappa** ($\kappa_w$), which penalizes `Poor (0)` vs. `Good (2)` disagreements 4x more heavily than adjacent `Acceptable (1)` disagreements.
   - **Contact Success & Shot Type**: **Unweighted Cohen's kappa** ($\kappa$) plus exact agreement rate.
   - `"unknown"` pairs are excluded from kappa calculations.

### 6.2 Target Reliability Thresholds

| Metric | Target Before Scaling | Action If Below Target |
| :--- | :--- | :--- |
| Technique Overall — Quadratic Weighted $\kappa_w$ | `>= 0.70` (aim `>= 0.75`) | Review disagreement clips together, refine anchor examples in this rubric, bump `rubric_version` if definitions change, and re-run a 15-clip calibration check. |
| Contact Success — Unweighted $\kappa$ | `>= 0.80` | Clarify `edge` vs. `miscued` and `clean` vs. `miscued` boundary examples. |
| Shot Type — Unweighted $\kappa$ | `>= 0.85` | Clarify `cover_drive` vs. `straight_drive` and `flick` vs. `pull` angle boundaries. |
| `bat_ball_contact` Timestamp Agreement | Median `|Δt| <= 33 ms` (`<= 1–2` frames) | Re-align on choosing the earliest impact frame rather than post-impact recoil frame. |

### 6.3 Production Double-Annotation & Adjudication (20–30% Overlap)

1. Once calibration passes, assign **20–30%** of every new batch (stratified across players and sessions) to two independent reviewers.
2. Any clip where reviewers disagree on `technique.overall`, `contact_class`, or `shot_type` is flagged (`disagreement: true`) in `review_audit.jsonl`.
3. A lead coach adjudicator reviews flagged disagreements with both reviewers' rationales visible, selects the final consensus label, writes a concise adjudication rationale, and saves with `status = "adjudicated"` (or `"approved"`).
4. **Governance Rule:** Adjudications and post-hoc coach reviews are always appended to `review_audit.jsonl` with `reviewer_id`, `timestamp_utc`, `original_labels`, `updated_labels`, and `rationale`. They **never automatically retrain** a deployed model bundle; retraining is always an explicit, versioned offline step on audited player-disjoint splits.
