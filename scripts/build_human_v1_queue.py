"""Build and track the blinded human-annotation queue (`data/human_v1/queue.jsonl`).

Aggregates already-extracted, Cricsheet-verified cricket batting clips across local
stage2 and batter-cohort manifests, enforces >=25 fps protocol eligibility, verifies
on-disk video files and SHA-256 checksums, strips all prior AI/draft labels and
timestamps for strict blind human review, and audits within-queue visual similarity
(re-encodes and horizontal mirrors).

Historical manifests and videos are never modified. Re-running refuses to overwrite an
existing queue that already has approved or adjudicated human reviews unless `--force`
is explicitly passed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from cricketlab.schemas import (
    ActionLabels,
    ActionRecord,
    ContactLabel,
    DeliveryContext,
    OutcomeLabel,
    ReviewStatus,
    TECHNIQUE_ATTRIBUTES,
    TechniqueAssessment,
)
from cricketlab.splits import detect_reencoded_duplicates
from cricketlab.storage import read_actions, write_actions, write_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "human_v1"

CANDIDATE_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("taha_expansion", "data/stage2/taha_expansion/pending.jsonl", "data/stage2/taha_expansion"),
    ("stage2_real", "data/stage2/real/pending.jsonl", "data/stage2/real"),
    ("stage2_hierarchy", "data/stage2/hierarchy/pending.jsonl", "data/stage2/hierarchy"),
    ("batter_train", "data/batter_cohort/train.jsonl", "data/batter_cohort"),
    ("batter_val", "data/batter_cohort/validation.jsonl", "data/batter_cohort"),
)

HISTORICAL_RV2_SPLITS: tuple[tuple[str, str], ...] = (
    ("train", "data/stage2/research_v2/manifests/train.jsonl"),
    ("validation", "data/stage2/research_v2/manifests/validation.jsonl"),
    ("test", "data/stage2/research_v2/manifests/test.jsonl"),
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_rv2_history() -> tuple[dict[str, str], dict[str, str]]:
    rv2_actions: dict[str, str] = {}
    rv2_players: dict[str, str] = {}
    for split_name, rel_path in HISTORICAL_RV2_SPLITS:
        path = ROOT / rel_path
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rv2_actions[row["action_id"]] = split_name
            rv2_players[row["player"]["player_id"]] = split_name
    return rv2_actions, rv2_players


def _blind_action(raw: dict[str, Any], base_dir: Path) -> ActionRecord:
    """Normalize camera paths to repo-relative POSIX paths and strip all draft labels."""
    data = json.loads(json.dumps(raw))
    cameras = data.get("cameras") or {}
    for view, asset in cameras.items():
        raw_path = Path(asset["path"])
        resolved = (base_dir / raw_path) if (base_dir / raw_path).is_file() else (ROOT / raw_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"{data.get('action_id')}: missing {view} video at {raw_path}")
        resolved = resolved.resolve()
        actual_sha = _file_sha256(resolved)
        if asset.get("sha256") and actual_sha != asset["sha256"]:
            raise ValueError(
                f"{data.get('action_id')}: SHA-256 mismatch on {resolved.name} "
                f"(manifest={asset['sha256'][:12]}, disk={actual_sha[:12]})"
            )
        asset["sha256"] = actual_sha
        asset["path"] = resolved.relative_to(ROOT).as_posix()

    data["split"] = "unassigned"
    data["review_status"] = ReviewStatus.PENDING.value
    data["events"] = {}
    data["delivery"] = DeliveryContext(confidence=0.0).model_dump(mode="json")
    data["labels"] = ActionLabels(
        technique=TechniqueAssessment(
            overall="unknown",
            attributes={attr: "unknown" for attr in TECHNIQUE_ATTRIBUTES},
            rubric_version="1.0",
            coach_id="unreviewed",
            confidence=0.0,
            rationale="",
        ),
        contact=ContactLabel(
            contact_class="unknown",
            evidence_source="single_broadcast",
            timestamp_interval_ms=None,
        ),
        outcome=OutcomeLabel(),
        shot_type="unknown",
        switch_stance=False,
    ).model_dump(mode="json")
    data["notes"] = ""
    return ActionRecord.model_validate(data)


def build_queue(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    min_fps: float = 25.0,
    min_duration_sec: float = 0.8,
    seed: int = 20261221,
    skip_similarity_scan: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    queue_path = output_dir / "queue.jsonl"
    report_path = output_dir / "queue_report.json"

    if queue_path.is_file() and not force:
        existing = read_actions(queue_path)
        reviewed = [
            a.action_id
            for a in existing
            if a.review_status in (ReviewStatus.APPROVED, ReviewStatus.ADJUDICATED, ReviewStatus.REJECTED)
            or a.labels.technique.overall in (0, 1, 2)
        ]
        if reviewed:
            raise RuntimeError(
                f"Refusing to overwrite {queue_path}: found {len(reviewed)} already-reviewed clip(s) "
                f"(e.g. {reviewed[:5]}). Pass --force only if you intentionally want to wipe them."
            )

    rv2_actions, rv2_players = _load_rv2_history()

    seen_action_ids: set[str] = set()
    seen_video_ids: set[str] = set()
    seen_shas: set[str] = set()

    kept: list[ActionRecord] = []
    provenance: dict[str, dict[str, Any]] = {}
    excluded: list[dict[str, Any]] = []
    source_summary: dict[str, dict[str, int]] = {}

    for source_name, manifest_rel, base_rel in CANDIDATE_SOURCES:
        manifest_path = ROOT / manifest_rel
        base_dir = ROOT / base_rel
        if not manifest_path.is_file():
            source_summary[source_name] = {"raw": 0, "kept": 0, "excluded": 0}
            continue
        raw_rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        n_kept = 0
        n_excl = 0
        for raw in raw_rows:
            aid = raw["action_id"]
            if aid in seen_action_ids:
                excluded.append({"action_id": aid, "source": source_name, "reason": "duplicate_action_id"})
                n_excl += 1
                continue
            action = _blind_action(raw, base_dir)
            vids = [c.video_id for c in action.cameras.values()]
            shas = [c.sha256 for c in action.cameras.values()]
            if any(v in seen_video_ids for v in vids):
                excluded.append({"action_id": aid, "source": source_name, "reason": "duplicate_video_id"})
                n_excl += 1
                continue
            if any(s in seen_shas for s in shas):
                excluded.append({"action_id": aid, "source": source_name, "reason": "duplicate_sha256"})
                n_excl += 1
                continue

            max_fps = action.max_camera_fps()
            max_dur = max(c.frame_count / c.fps for c in action.cameras.values())
            if max_fps < min_fps:
                excluded.append(
                    {
                        "action_id": aid,
                        "source": source_name,
                        "reason": f"below_min_fps ({max_fps:.3f} < {min_fps})",
                    }
                )
                n_excl += 1
                continue
            if max_dur < min_duration_sec:
                excluded.append(
                    {
                        "action_id": aid,
                        "source": source_name,
                        "reason": f"below_min_duration ({max_dur:.3f}s < {min_duration_sec}s)",
                    }
                )
                n_excl += 1
                continue

            seen_action_ids.add(aid)
            seen_video_ids.update(vids)
            seen_shas.update(shas)
            kept.append(action)
            pid = action.player.player_id
            provenance[aid] = {
                "source": source_name,
                "player_id": pid,
                "session_id": action.session_id,
                "handedness": action.player.handedness.value,
                "max_fps": round(max_fps, 3),
                "duration_sec": round(max_dur, 3),
                "historical_rv2_action_split": rv2_actions.get(aid),
                "historical_rv2_player_split": rv2_players.get(pid),
                "is_fresh_player": pid not in rv2_players,
            }
            n_kept += 1
        source_summary[source_name] = {"raw": len(raw_rows), "kept": n_kept, "excluded": n_excl}

    # Check per-player handedness consistency across the full queue
    handedness_by_player: dict[str, set[str]] = defaultdict(set)
    for action in kept:
        hv = action.player.handedness.value
        if hv in ("left", "right"):
            handedness_by_player[action.player.player_id].add(hv)
    handedness_conflicts = {
        pid: sorted(vals) for pid, vals in sorted(handedness_by_player.items()) if len(vals) > 1
    }
    if handedness_conflicts:
        raise ValueError(f"Per-player handedness conflicts detected: {handedness_conflicts}")

    # Deterministic shuffle to prevent source/batter/order bias during human review
    rng = random.Random(seed)
    rng.shuffle(kept)

    similarity_flags: list[dict[str, Any]] = []
    if not skip_similarity_scan:
        raw_flags = detect_reencoded_duplicates(
            {"queue": kept},
            base_dir=ROOT,
            similarity_threshold=0.96,
            cross_partition_only=False,
            check_mirrored=True,
        )
        for flag in raw_flags:
            pa = provenance[str(flag["action_a"])]
            pb = provenance[str(flag["action_b"])]
            similarity_flags.append(
                {
                    **flag,
                    "same_player": pa["player_id"] == pb["player_id"],
                    "same_session": pa["session_id"] == pb["session_id"],
                    "source_a": pa["source"],
                    "source_b": pb["source"],
                }
            )

    mirrored_flags = [f for f in similarity_flags if f.get("mirrored")]
    cross_match_player_flags = [
        f for f in similarity_flags if (not f.get("same_player")) and (not f.get("same_session"))
    ]
    if mirrored_flags:
        raise ValueError(f"Mirrored duplicate(s) detected in queue: {mirrored_flags[:3]}")
    if cross_match_player_flags:
        raise ValueError(
            f"Cross-player/cross-session visual duplicate(s) detected in queue: {cross_match_player_flags[:3]}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_actions(queue_path, kept)

    player_counts = Counter(a.player.player_id for a in kept)
    session_counts = Counter(a.session_id for a in kept)
    fresh_players = sorted({pid for pid in player_counts if pid not in rv2_players})
    fresh_clips = sum(player_counts[pid] for pid in fresh_players)
    hist_by_split = Counter(
        rv2_players[a.player.player_id] for a in kept if a.player.player_id in rv2_players
    )

    report = {
        "queue_path": queue_path.relative_to(ROOT).as_posix(),
        "seed": seed,
        "min_fps": min_fps,
        "min_duration_sec": min_duration_sec,
        "total_clips": len(kept),
        "unique_players": len(player_counts),
        "unique_sessions": len(session_counts),
        "fresh_players_count": len(fresh_players),
        "fresh_player_clips": fresh_clips,
        "historical_rv2_player_clips_by_old_split": dict(hist_by_split),
        "source_summary": source_summary,
        "excluded_count": len(excluded),
        "excluded_by_reason": dict(Counter(item["reason"].split(" ")[0] for item in excluded)),
        "excluded": excluded,
        "handedness_conflicts": handedness_conflicts,
        "within_queue_similarity_flags_count": len(similarity_flags),
        "mirrored_flags_count": len(mirrored_flags),
        "cross_match_player_similarity_flags_count": len(cross_match_player_flags),
        "same_session_similarity_flags_count": sum(1 for f in similarity_flags if f.get("same_session")),
        "within_queue_similarity_flags": similarity_flags,
        "top_players": player_counts.most_common(20),
        "fresh_players": fresh_players,
        "provenance": provenance,
    }
    write_json(report_path, report)
    return report


def print_status(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    queue_path = output_dir / "queue.jsonl"
    report_path = output_dir / "queue_report.json"
    if not queue_path.is_file():
        raise FileNotFoundError(f"Queue not found at {queue_path}")
    actions = read_actions(queue_path)
    prov = json.loads(report_path.read_text(encoding="utf-8")).get("provenance", {}) if report_path.is_file() else {}

    status_counts = Counter(a.review_status.value for a in actions)
    approved = [a for a in actions if a.review_status in (ReviewStatus.APPROVED, ReviewStatus.ADJUDICATED)]
    grade_counts = Counter(str(a.labels.technique.overall) for a in approved)
    contact_counts = Counter(a.labels.contact.contact_class for a in approved)
    shot_counts = Counter(a.labels.shot_type for a in approved)
    with_contact_ts = sum(1 for a in approved if a.earliest_contact_time_ms() is not None)
    approved_players = {a.player.player_id for a in approved}
    approved_fresh_players = {
        a.player.player_id for a in approved if prov.get(a.action_id, {}).get("is_fresh_player")
    }

    summary = {
        "queue_path": queue_path.relative_to(ROOT).as_posix(),
        "total_clips": len(actions),
        "review_status": dict(status_counts),
        "approved_count": len(approved),
        "approved_with_contact_ms": with_contact_ts,
        "approved_players": len(approved_players),
        "approved_fresh_players": len(approved_fresh_players),
        "approved_technique_grades": {
            "0_poor": grade_counts.get("0", 0),
            "1_acceptable": grade_counts.get("1", 0),
            "2_good": grade_counts.get("2", 0),
            "unknown": grade_counts.get("unknown", 0),
        },
        "approved_contact_classes": dict(contact_counts),
        "approved_shot_types": dict(shot_counts),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or inspect PitchLab human_v1 blinded annotation queue.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-fps", type=float, default=25.0)
    parser.add_argument("--min-duration-sec", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--skip-similarity-scan", action="store_true")
    parser.add_argument("--force", action="store_true", help="Allow overwriting an already-reviewed queue.")
    parser.add_argument("--status", action="store_true", help="Print live annotation progress and class balance.")
    args = parser.parse_args()

    if args.status:
        print_status(args.output_dir)
        return

    report = build_queue(
        output_dir=args.output_dir,
        min_fps=args.min_fps,
        min_duration_sec=args.min_duration_sec,
        seed=args.seed,
        skip_similarity_scan=args.skip_similarity_scan,
        force=args.force,
    )
    compact = {k: v for k, v in report.items() if k not in ("provenance", "excluded", "within_queue_similarity_flags")}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
