# PitchLab Standard Annotation Rubric Kit & Online Data Source Catalog

This kit gives you everything needed to **collect real cricket batting clips online** and **annotate them consistently** for PitchLab's strictly pre-contact batting prediction models (`rubric_version: "1.0"`).

Machine-readable configs:
- Core rubric & loss weights: [configs/rubric_v1.yaml](../configs/rubric_v1.yaml)
- Shot-specific grading anchors: [configs/rubric_shot_specific_v1.yaml](../configs/rubric_shot_specific_v1.yaml)
- Cutlist CSV template: [data/templates/cutlist_template.csv](../data/templates/cutlist_template.csv)

---

## 1. Curated Online Cricket Data Sources

| Source | Type & Scope | License | Best Used For | How to Fetch |
| :--- | :--- | :--- | :--- | :--- |
| **Wikimedia Commons (`Category:Videos of cricket`)** | Real match cricket batting videos (cover drives, pulls, yorker misses, leaves, club/county matches). | **CC BY-SA** (attribution required) | Immediate zero-login starter clips to practice manual annotation & audit SAM 3D Body. | `python scripts/fetch_online_datasets.py --source wikimedia --max-clips 12` |
| **Hugging Face `rokmr/cricket-shot`** | ~2.89 GB (`cricketshot.tar.gz`) WebDataset across 10 shot classes (Cover Drive, Straight Drive, Cut, Late Cut, Pull, Hook, Defense, Flick, Lofted Drive, Sweep). | **Apache-2.0** | Large diverse batting video corpus for manual technique/contact re-annotation and multi-shot pre-contact modeling. | `python scripts/fetch_online_datasets.py --source huggingface --hf-repo rokmr/cricket-shot --max-per-class 10` |
| **GitHub `Dihan69/CricShot10k`** | 10,086 match video clips across 15 batting classes (men's, women's, U-19, Test/ODI/T20; *IEEE Access* 2026). | **CC BY 4.0** (cite paper) | Scaling player-disjoint training/evaluation sets across diverse batters, lighting, and shot families. | Clone `https://github.com/Dihan69/CricShot10k` and follow repo download links, then import via `import-folder` or `import-cutlist`. |
| **Roboflow Universe — Cricket Bat & Ball Datasets** (`cricket-balls-l1us5`, `batting-shot-tracking`, `cricket-ball-detection-h5jzg`) | Thousands of bounding-box labeled frames for `ball`, `bat`, `batsman`, `stumps`. | Check per-project Roboflow license | Fine-tuning custom YOLO weights (`--yolo-weights`) for the PitchLab bat & ball causal tracking branch. | Export YOLOv8 zip from Roboflow Universe → train YOLOv8/11 → pass `--yolo-weights`. |
| **Kaggle — Cricket Ball for YOLO & Match Videos** (`faizanhussainin/cricket-ball-dataset-for-yolo`) | Fast-moving ball detection frames & match clips. | Check per-dataset Kaggle license | Supplemental ball detector training & hard negative motion-blur cases. | Download with Kaggle CLI (`kaggle datasets download ...`) using your own Kaggle credentials. |
| **Custom Dual-Camera Net Sessions (Recommended Gold Standard)** | Synchronized **Front-on + Side-on** tripod footage at ≥60 FPS (target 120 FPS), 1080p, fast shutter, flash/clap sync. | Consented first-party footage | True dual-camera pre-contact fusion (eliminates broadcast single-angle occlusions). | Record & import via `python -m cricketlab import-cutlist`. |

> **Governance & Split Rule for Online Clips:** Broadcast/online clips often show the same batter multiple times across a highlight video. Assign a consistent **`player_id`** for the same batter (e.g., `P_BATTER_01`) so `split-manifest` keeps all shots by that batter strictly inside one partition (`train`, `validation`, or `test`). Never mix frames from the same source video across splits.

---

## 2. Step-by-Step Clip Annotation Protocol (60–90 Seconds per Clip)

Launch the interactive **Annotate Clips** Studio:

```powershell
$env:PITCHLAB_ANNOTATION_MANIFEST="data/online_starter/manifests/unlabeled.jsonl"
python -m cricketlab serve --open
```

Navigate to **Annotate Clips** in the left sidebar and follow this exact sequence for every clip:

### Step A — Verify Clip Usability
- Check whether the batter is visible for at least `300–500 ms` **before** bat-ball impact.
- If the clip starts right at impact, crops out the batter completely, or is not a batting stroke (e.g., celebration, crowd, replay graphic), mark **`review_status: rejected`** (or click **Skip**) and note why.

### Step B — Mark Temporal Events (Strict Causality First!)
Use `Space` (play/pause), `0.25x` speed, and `ArrowLeft` / `ArrowRight` (~33 ms frame steps):
1. **`bat_ball_contact` (Press `C`) — REQUIRED:** Step to the **earliest frame** where bat and ball meet (or the closest approach to the bat plane on a `miss`).
   - **Rule:** When unsure between two consecutive frames, always pick the **earlier frame**. Picking 1 frame late risks leaking impact recoil into the `100 ms` pre-contact horizon!
2. **Optional Nullable Pre-Contact Events** (mark only when clearly visible; leave empty if absent/cropped):
   - **`stance`**: Batter settled before bowler release.
   - **`trigger`**: First deliberate preparatory press/movement.
   - **`backlift_peak`**: Highest/furthest point of bat pickup before downswing.
   - **`stride_start`**: First foot movement toward the ball or back into the crease.
   - **`front_foot_plant`**: Front foot grounds firmly to establish base of support.
   - **`followthrough_end`**: Post-contact finish (used only for review, never for pre-contact input).

### Step C — Classify Intended Shot Type (`labels.shot_type`)
Label by the batter's **intended stroke**, even if they edge or miss:
- `cover_drive` | `straight_drive` | `cut` | `pull` | `defensive` | `flick` | `other`

### Step D — Grade Complete Technique (`0 / 1 / 2 / unknown`) Using the Shot-Specific Rubric Below
1. Grade the **5 attributes** first (`head_stability`, `footwork_stride`, `balance_alignment`, `backlift_bat_path`, `body_rotation`). Use `unknown` for any attribute occluded by the camera angle.
2. Assign **Overall Technique (`0 Poor`, `1 Acceptable`, `2 Good`, or `unknown`)** holistically based on **mechanics, NOT runs scored**.
3. Write a concise 1-sentence **rationale** stating the main strength or fault (e.g., *"Head steady over off stump, decisive stride, slightly open bat face at impact."*).

### Step E — Grade Contact Success Independently (`labels.contact`)
Follow the **Contact Decision Tree** (never infer contact solely from technique or runs):
1. Is bat-ball interaction visible? → **No** = `unknown`
2. Did the bat touch the ball? → **No** = `miss`
3. Did the ball hit the outer/inner/top/bottom **edge** of the blade? → **Yes** = `edge`
4. Did it strike the middle of the face cleanly in the intended direction with control? → **Yes** = `clean` | **No** (splice/toe/pop-up/jammed off-center) = `miscued`

### Step F — Delivery Context & Save
- Set `delivery.line`, `delivery.length`, and `delivery.pace_category` when visible (leave `unknown` if unsure).
- Set `review_status = approved` and press **`Ctrl+Enter`** (**Save & Next**).

---

## 3. Shot-Specific Technique Checklists (Quick Reference)

### 3.1 Cover Drive (`cover_drive`)
- **`2 — Good`**: Head leads stride level over off-side line; decisive front-foot stride toward pitch with toe pointed to cover; soft flexed front knee; backlift from slips into high-elbow straight bat path; shoulders stay side-on.
- **`1 — Acceptable`**: Slightly short stride causing mild reach with hands, or minor bat-face openness, while maintaining balance and head line.
- **`0 — Poor`**: Rooted feet ("cement boots"), head falling away to off-side, collapsing front elbow, hard-handed slash away from body.

### 3.2 Straight Drive (`straight_drive`)
- **`2 — Good`**: Rock-still head directly over front knee looking down the stumps; front foot planted beside ball line pointing straight; full vertical bat face swinging through the V; shoulders stay side-on.
- **`1 — Acceptable`**: Slight head drift or minor angle in bat path while still driving cleanly down the ground.
- **`0 — Poor`**: Closing bat face across the line, falling off-side, stiff locked front knee, or lifting head early.

### 3.3 Cut (`cut`)
- **`2 — Good`**: Crisp back-and-across footwork creating room; weight solidly on back foot; head balanced without flinching backward; hands start high and strike slightly downward on top of bounce; fast hip-shoulder unwind.
- **`1 — Acceptable`**: Slightly cramped width or mildly late weight shift while keeping hands above the ball.
- **`0 — Poor`**: Cutting too close to off stump without room, waving upward underneath the ball (catch risk), or falling onto heels.

### 3.4 Pull (`pull`)
- **`2 — Good`**: Head still and level (eyes locked on ball); decisive back-and-across or controlled front-foot pivot base; hands high swinging horizontally/slightly down with rolling wrists; sequential hip-then-shoulder rotation.
- **`1 — Acceptable`**: Slightly rushed pickup or mildly flat/upward plane while retaining head focus and pivot balance.
- **`0 — Poor`**: Head jerking away/eyes off ball, stumbling onto heels, swinging blindly upward underneath the ball (top-edge risk), or pulling a full ball.

### 3.5 Defensive (`defensive`)
- **`2 — Good`**: Head directly over contact point; decisive stride forward (or crisp back-foot line-up) keeping bat and pad tight together; soft hands angling bat face slightly down into the ground; disciplined side-on shoulders. *(A textbook defensive block scoring 0 runs is **`2 — Good`**, never downgraded for 0 runs!)*
- **`1 — Acceptable`**: Mildly hard hands, slight bat-pad gap, or slightly tentative footwork while meeting ball safely.
- **`0 — Poor`**: Stiff prod away from body, wide bat-pad gap ("open gate"), poking angled bat outside off, or head falling off line.

### 3.6 Flick (`flick`)
- **`2 — Good`**: Head stays balanced over front leg (does not fall across to off-side); front foot moves straight/slightly leg-side; bat comes down straight before rolling wrists late to work ball off pads.
- **`1 — Acceptable`**: Slightly early wrist closure or mild head lean while keeping ball grounded and controlled.
- **`0 — Poor`**: Violent early cross-bat closure (leading-edge risk), falling head-first to off-side (LBW risk), or off-balance heave around front pad.

---

## 4. Quality Control & Inter-Rater Calibration

1. **Calibration Pilot (First 20–30 Clips):** Have two reviewers independently grade the same 20–30 clips using distinct Reviewer IDs (`coach_01`, `coach_02`), then check `GET /api/annotation/agreement`.
2. **Targets before bulk labeling:**
   - Technique Overall quadratic weighted Cohen's kappa: **$\kappa_w \ge 0.70$**
   - Contact Success unweighted kappa: **$\kappa \ge 0.80$**
   - Shot Type unweighted kappa: **$\kappa \ge 0.85$**
   - `bat_ball_contact` median timestamp difference: **$\le 33\text{ ms}$**
3. **Ongoing Governance:** Maintain **20–30%** double-annotation overlap and adjudicate disagreements via `review_audit.jsonl`.
