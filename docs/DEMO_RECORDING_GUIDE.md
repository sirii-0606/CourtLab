# Court Lab Manual Demo Recording Guide

Use this checklist to record a complete product demo of Court Lab covering every feature with clean pacing and zero dead air.

## 1. Before You Hit Record

1. **Start the local dashboard:**
   - Double-click `Start Court Lab.cmd` or run:
     ```powershell
     python -m scripts.serve_dashboard --open
     ```
   - Confirm it opens at `http://127.0.0.1:8765/`.
2. **Display & browser setup:**
   - Set your browser window to **1920×1080** (100% zoom, bookmarks bar hidden).
   - Close unrelated tabs and silence desktop notifications.
   - *(Optional)* Keep a trimmed single-stroke `.mp4` ready on your Desktop (for example, a copy of `data/testing/videos/sabalenka-zheng-2024.mp4`) if you want to show a live upload.
3. **Recording software:**
   - Use **OBS Studio**, **FocuSee**, **CapCut**, or **Windows Snipping Tool / Xbox Game Bar (`Win + Alt + R`)**.
   - Record at **1080p, 30 or 60 fps**, with your microphone on a separate audio track if your recorder supports it.

---

## 2. Scene-by-Scene Shot List

### Scene 1 — Overview & Held-Out Results (`~15s`)
- **Where:** `http://127.0.0.1:8765/` (**Held-out results** tab).
- **What to show:**
  1. Point out the 5 summary cards (**132 Clips tested**, **Good shot**, **Not good shot**, **Out of distribution**, **No placement**).
  2. Hover and click 2–3 points on the **128D Embedding Projection (UMAP 2D)** scatter plot (`alcaraz-wu-2026` for `OUT_OF_DISTRIBUTION`, `sabalenka-zheng-2024` for `GOOD_SHOT`).
  3. In the **Clip summary** panel on the right, play the video, then expand **Scoring details** and **Nearest training references (5)** to show calibrated probabilities, OOD distance vs cutoff, and nearest cosine neighbors.
  4. Mention **Test manifest**, **Download results**, and **Rerun test set** in the top-right header.

### Scene 2 — Table Search & Filtering (`~10s`)
- **Where:** Bottom of **Held-out results** (**Test clips** table).
- **What to show:**
  1. Use the **Filter by assigned region** dropdown (`Good shot`, `Not good shot`, `Out of distribution`).
  2. Type a player or match name into **Search clips** (e.g., `sabalenka` or `davis`) and show the UMAP plot dimming non-matching points in real time.

### Scene 3 — Test a New Clip (Live Upload) (`~20s`)
- **Where:** Click **Test a new clip** in the left sidebar.
- **What to show:**
  1. Drag and drop your trimmed MP4 onto **Choose an MP4** (up to 200 MiB).
  2. Click **Analyze & explain clip**.
  3. Highlight the **Live video analysis** card showing real-time SAM 3D Body candidate pose frames (`live.jpg`) and progress bar.
  4. Once complete, show the **Placement result** card: predicted region badge, calibrated probabilities, OOD distance, and the individual UMAP placement plot.

### Scene 4 — Explainability Studio: Multi-Layer CV Canvas & DINOv3 (`~25s`)
- **Where:** Scroll down to the **Explainability Studio** on a completed upload (or open `#placement/96c5052f4bf348c884314cc9e902b228` from **Saved uploads**).
- **What to show:**
  1. Toggle the layer checkboxes on **Multi-Layer Video & CV Canvas**: **SAM 3D Mesh**, **Competing Tracks**, **MHR70 Pose**, **DINOv3 Patch Norms**, and **Court Lines**.
  2. Adjust the **Heatmap** opacity slider and hover over the hitter crop to show live DINOv3 patch L2 norm coordinates.
  3. Toggle **Raw | AI Split** on and off to compare the raw frame against the AI telemetry overlay side by side.
  4. In **DINOv3 Feature Explorer**, click **Prep vs Contact**, inspect the `2×2` quadrant deltas, and hover/click cells in the **Temporal CLS Cosine Matrix**.

### Scene 5 — Kinematics Scrubber, Tactical Court View & AI Narrative (`~20s`)
- **Where:** Lower half of **Explainability Studio**.
- **What to show:**
  1. Click **Play steps** (or scrub the slider / filmstrip) on **Interactive Shot Timeline & Kinematics Scrubber** to show the `PREP`, `LOAD`, `CONT`, and `FOLL` phase markers and wrist-velocity curves.
  2. Show **Top-Down Tactical Court View** (ITF `10.97m × 23.77m` homography projection, locked frames, and player travel distance) and click a projected trajectory dot to jump to that frame.
  3. Scroll to **How AI Sees This Shot** and briefly highlight the 4 evidence cards (**Scene Parsing**, **Visual Representation**, **Biomechanics & Shot Phases**, **128D Classification Rationale**).

### Scene 6 — Saved Uploads & Closing (`~10s`)
- **Where:** Bottom of **Test a new clip** (**Saved uploads**).
- **What to show:**
  1. Search **Saved uploads** to show that every run, video, contact overlay, and telemetry JSON is persisted locally and can be reopened anytime.
  2. End with a brief summary: *zero fabricated overlays—every mesh, heatmap, and score comes directly from pipeline tensors.*

---

## 3. Quick Recording Tips

- **Pause 1 second** before and after clicking major tabs or toggles—it makes trimming and voiceover syncing much easier.
- **Keep mouse movements deliberate** and avoid circling the cursor while speaking.
- **If you record voiceover separately**, use the scene durations above (~100s total) as your pacing guide.
