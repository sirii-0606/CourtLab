"""Build a stratified, blinded 24-clip Stage 1 pilot manifest for two-reviewer calibration.

Selects diverse deliveries strictly from `data/batter_cohort/train.jsonl` (leaving validation
and `data/analysis_testset` completely untouched), screens for re-encoded and horizontally
mirrored duplicates, copies exact video bytes into `data/stage1_pilot/videos/`, strips prior
labels/outcomes/timestamps for blinded review, and writes provenance + grading guide.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
import shutil

from cricketlab.schemas import (
    ActionLabels,
    ActionRecord,
    ContactLabel,
    OutcomeLabel,
    ReviewStatus,
    TECHNIQUE_ATTRIBUTES,
    TechniqueAssessment,
)
from cricketlab.splits import detect_reencoded_duplicates
from cricketlab.storage import read_actions, write_actions, write_json


ROOT = Path(__file__).resolve().parents[1]
COHORT_DIR = ROOT / "data" / "batter_cohort"
OUT_DIR = ROOT / "data" / "stage1_pilot"
TARGET_COUNT = 24


def select_pilot_ids(index_rows: list[dict[str, str]], valid_train_ids: set[str]) -> list[dict[str, str]]:
    """Deterministically select 24 diverse train clips covering dots/defensive, dismissals, 1-3s, boundaries, and same-batter contrasts."""
    train_rows = [r for r in index_rows if r["split"] == "train" and r["action_id"] in valid_train_ids]
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    per_player: Counter[str] = Counter()

    def _add(row: dict[str, str]) -> bool:
        aid = row["action_id"]
        if aid in seen or len(selected) >= TARGET_COUNT:
            return False
        seen.add(aid)
        selected.append(row)
        per_player[row["player_id"]] += 1
        return True

    # 1. All dismissals (out == True) — essential for Poor/edge/miscued/miss anchors
    for r in sorted(train_rows, key=lambda x: x["action_id"]):
        if r["out"] == "True":
            _add(r)

    # 2. Controlled defensive shots & dot balls (runs == 0), capping at 3 per batter for balance
    for r in sorted(train_rows, key=lambda x: (x["shot_type"] != "defensive", x["action_id"])):
        if r["runs"] == "0" and per_player[r["player_id"]] < 3:
            _add(r)
        if sum(1 for s in selected if s["runs"] == "0") >= 7:
            break

    # 3. Non-boundary scoring shots (runs in 1, 2, 3) — key Acceptable vs Good contrast
    for r in sorted(train_rows, key=lambda x: x["action_id"]):
        if r["runs"] in ("1", "2", "3") and per_player[r["player_id"]] < 4:
            _add(r)

    # 4. Ensure every shot family is represented (including straight_drive, cover_drive, cut, pull, flick, other)
    present_shots = {s["shot_type"] for s in selected}
    for desired_shot in ("straight_drive", "cover_drive", "cut", "pull", "flick", "defensive", "other"):
        if desired_shot in present_shots:
            continue
        for r in sorted(train_rows, key=lambda x: x["action_id"]):
            if r["shot_type"] == desired_shot and per_player[r["player_id"]] < 5:
                if _add(r):
                    present_shots.add(desired_shot)
                    break

    # 5. Add contrasting boundaries (4s and 6s, including lofted/pull/cut/cover_drive) from batters ALREADY selected
    # so reviewers grade contrasting strokes by the same batter.
    selected_players = [pid for pid, _ in per_player.most_common()]
    for desired_runs in ("6", "4"):
        for pid in selected_players:
            if len(selected) >= TARGET_COUNT:
                break
            candidates = [
                r
                for r in sorted(train_rows, key=lambda x: x["action_id"])
                if r["player_id"] == pid and r["runs"] == desired_runs and r["action_id"] not in seen
            ]
            # Prefer a shot family not yet seen for this batter
            existing_player_shots = {s["shot_type"] for s in selected if s["player_id"] == pid}
            candidates.sort(key=lambda r: (r["shot_type"] in existing_player_shots, r["action_id"]))
            for cand in candidates:
                if per_player[pid] < 4 and _add(cand):
                    break

    # 6. Top up remaining slots (if any) prioritizing contrasting shot families on recurring batters
    for r in sorted(train_rows, key=lambda x: (per_player[x["player_id"]] == 0, x["action_id"])):
        if len(selected) >= TARGET_COUNT:
            break
        if per_player[r["player_id"]] < 5:
            _add(r)

    # Deterministic order: interleave players so reviewers don't grade 4 clips of one batter back-to-back
    by_p: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in sorted(selected, key=lambda x: x["action_id"]):
        by_p[row["player_id"]].append(row)
    interleaved: list[dict[str, str]] = []
    while any(by_p.values()):
        for pid in sorted(by_p):
            if by_p[pid]:
                interleaved.append(by_p[pid].pop(0))
    return interleaved


def blind_action_record(action: ActionRecord, rel_video_path: str) -> ActionRecord:
    """Create a blinded pending ActionRecord with no prior grades, outcomes, or contact timestamps."""
    updated_cameras = {}
    for view, asset in action.cameras.items():
        updated_cameras[view] = asset.model_copy(
            update={
                "path": rel_video_path,
                "camera_angle": "oblique",  # broadcast match footage angle
            }
        )
    return action.model_copy(
        update={
            "split": "unassigned",
            "cameras": updated_cameras,
            "events": {},
            "labels": ActionLabels(
                technique=TechniqueAssessment(
                    overall="unknown",
                    attributes={attr: "unknown" for attr in TECHNIQUE_ATTRIBUTES},
                    rubric_version="1.0",
                    coach_id="",
                    confidence=0.85,
                    rationale="",
                ),
                contact=ContactLabel(
                    contact_class="unknown",
                    evidence_source="single_view_broadcast",
                    timestamp_interval_ms=None,
                ),
                outcome=OutcomeLabel(
                    outcome_class="other_unknown",
                    runs=None,
                    wicket=None,
                    scorer_verified=False,
                ),
                shot_type="other",
                switch_stance=False,
            ),
            "review_status": ReviewStatus.PENDING,
            "notes": "",
        }
    )


def main() -> None:
    train_actions = read_actions(COHORT_DIR / "train.jsonl")
    val_actions = read_actions(COHORT_DIR / "validation.jsonl")
    train_by_id = {a.action_id: a for a in train_actions}

    with (COHORT_DIR / "index.csv").open(encoding="utf-8") as fh:
        index_rows = list(csv.DictReader(fh))

    chosen_rows = select_pilot_ids(index_rows, set(train_by_id))
    assert len(chosen_rows) == TARGET_COUNT, f"Expected {TARGET_COUNT} clips, got {len(chosen_rows)}"

    videos_dir = OUT_DIR / "videos"
    manifests_dir = OUT_DIR / "manifests"
    videos_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    pilot_actions: list[ActionRecord] = []
    provenance_rows: list[dict[str, object]] = []
    for order_idx, row in enumerate(chosen_rows, start=1):
        aid = row["action_id"]
        src_action = train_by_id[aid]
        view = next(iter(src_action.cameras))
        src_video = src_action.resolve_camera_path(view, COHORT_DIR)
        if src_video is None or not src_video.is_file():
            raise FileNotFoundError(f"Missing video for {aid}: {src_video}")

        dest_rel = f"videos/{aid}_{view}.mp4"
        dest_abs = OUT_DIR / dest_rel
        shutil.copy2(src_video, dest_abs)

        blinded = blind_action_record(src_action, dest_rel)
        pilot_actions.append(blinded)
        provenance_rows.append(
            {
                "pilot_order": order_idx,
                "action_id": aid,
                "player_id": src_action.player.player_id,
                "session_id": src_action.session_id,
                "archive_shot_type": row["shot_type"],
                "source_class": row["source_class"],
                "runs": int(row["runs"]),
                "out": row["out"] == "True",
                "fps": round(src_action.max_camera_fps(), 2),
                "fps_eligible_200ms_plus": src_action.fps_eligible_for_horizon(200),
                "fps_eligible_100ms": src_action.fps_eligible_for_horizon(100),
                "camera_angle": "oblique",
                "sha256": src_action.cameras[view].sha256,
                "video": dest_rel,
            }
        )

    manifest_path = manifests_dir / "pilot_v1.jsonl"
    write_actions(manifest_path, pilot_actions)

    # Mirror-aware duplicate screening: within pilot AND against held-out validation
    internal_dups = detect_reencoded_duplicates(
        {"pilot": pilot_actions},
        base_dir=OUT_DIR,
        cross_partition_only=False,
        check_mirrored=True,
    )
    # Build validation actions with resolved paths so cross-partition scan works across directories
    val_abs = [
        a.model_copy(
            update={
                "cameras": {
                    v: asset.model_copy(update={"path": str(a.resolve_camera_path(v, COHORT_DIR))})
                    for v, asset in a.cameras.items()
                }
            }
        )
        for a in val_actions
    ]
    pilot_abs = [
        a.model_copy(
            update={
                "cameras": {
                    v: asset.model_copy(update={"path": str((OUT_DIR / asset.path).resolve())})
                    for v, asset in a.cameras.items()
                }
            }
        )
        for a in pilot_actions
    ]
    val_dups = detect_reencoded_duplicates(
        {"pilot": pilot_abs, "validation": val_abs},
        cross_partition_only=True,
        check_mirrored=True,
    )

    audit = {
        "pilot_version": "stage1_pilot_v1",
        "manifest_path": str(manifest_path.relative_to(ROOT).as_posix()),
        "total_clips": len(pilot_actions),
        "unique_players": len({a.player.player_id for a in pilot_actions}),
        "unique_sessions": len({a.session_id for a in pilot_actions}),
        "archive_shot_distribution": dict(Counter(r["archive_shot_type"] for r in provenance_rows)),
        "runs_distribution": dict(Counter(str(r["runs"]) for r in provenance_rows)),
        "dismissals_count": sum(1 for r in provenance_rows if r["out"]),
        "clips_per_player": dict(Counter(r["player_id"] for r in provenance_rows)),
        "fps_summary": {
            "min_fps": min(r["fps"] for r in provenance_rows),
            "max_fps": max(r["fps"] for r in provenance_rows),
            "eligible_200ms_plus": sum(1 for r in provenance_rows if r["fps_eligible_200ms_plus"]),
            "eligible_100ms_50fps": sum(1 for r in provenance_rows if r["fps_eligible_100ms"]),
        },
        "duplicate_screening": {
            "internal_duplicates_or_mirrors": internal_dups,
            "validation_overlap_duplicates_or_mirrors": val_dups,
            "passed": len(internal_dups) == 0 and len(val_dups) == 0,
        },
        "clips": provenance_rows,
    }
    write_json(OUT_DIR / "pilot_selection_audit.json", audit)

    print(f"Created {manifest_path} ({len(pilot_actions)} clips across {audit['unique_players']} batters)")
    print("Archive shots:", audit["archive_shot_distribution"])
    print("Runs:", audit["runs_distribution"], "Dismissals:", audit["dismissals_count"])
    print("Clips per player:", audit["clips_per_player"])
    print("FPS summary:", audit["fps_summary"])
    print("Internal dups/mirrors:", len(internal_dups), "| Validation overlap dups/mirrors:", len(val_dups))


if __name__ == "__main__":
    main()
