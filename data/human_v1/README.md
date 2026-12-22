# PitchLab Human Annotation Queue (`human_v1`)

This folder holds the **strictly blinded human-annotation queue** (`queue.jsonl`) built from locally extracted, Cricsheet-verified cricket batting clips (`>= 25 fps`, `>= 0.8 s`, SHA-256 verified, deduplicated, zero handedness conflicts, zero mirrored or cross-player duplicates).

## Governance & Blinding Rules

- **Strict blinding:** Every clip in `queue.jsonl` has `review_status = "pending"`, `split = "unassigned"`, empty `events`, empty `notes`, and `unknown` technique / contact / shot / delivery / outcome fields. Do **not** inspect `queue_report.json` or historical screening files while grading.
- **No overwrite protection:** `python -m scripts.build_human_v1_queue` refuses to overwrite `queue.jsonl` once any clip has been reviewed unless `--force` is explicitly passed.
- **Fresh held-out batters:** `queue_report.json` tracks which `player_id`s were never part of the historical `research_v2` evaluation so that a fresh, strictly player-disjoint and session-disjoint sealed test split can be formed after annotation.
- **Rubric:** Grade strictly from pre-contact and impact biomechanics per [docs/COACH_RUBRIC_V1.md](../../docs/COACH_RUBRIC_V1.md) — never from runs scored.

## Annotating via WSL

Launch the PitchLab Annotate Clips Studio in WSL (or double-click [Start Human Annotation.cmd](../../Start%20Human%20Annotation.cmd)) and open `http://127.0.0.1:8779/#annotate` in your browser:

```bash
wsl.exe bash scripts/start_human_v1_annotate_wsl.sh
```

This sets `PITCHLAB_ANNOTATION_MANIFEST=data/human_v1/queue.jsonl` and `PITCHLAB_JOBS_DIR=runs/human_v1_reviews` on port `8779` (override with `PITCHLAB_PORT=...`).

Keyboard shortcuts inside **Annotate Clips**:
- `Space` — Play / Pause (`0.25x` / `0.5x` / `1x`)
- `ArrowLeft` / `ArrowRight` — Step backward / forward one frame
- `C` — Mark **earliest plausible `bat_ball_contact` frame**
- `Ctrl+Enter` — Save & advance to next clip (atomically updates `queue.jsonl` and appends to `runs/human_v1_reviews/review_audit.jsonl`)

## Check Live Progress & Class Balance

Run anytime from PowerShell or WSL to see how many clips are graded and your exact `0 (Poor) / 1 (Acceptable) / 2 (Good)` balance:

```powershell
python -m scripts.build_human_v1_queue --status
```
