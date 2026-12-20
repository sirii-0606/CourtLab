"""Ingest Stage 2 blinded double-rubric reviews, verify reliability gates, and assemble
a strictly player-disjoint, duplicate/mirror-free Research v2 dataset (train / val / sealed test).

All AI-double-reviewed consensus grades are tagged `coach_id="ai_consensus_v1"` (distinct from
human-verified ground truth). Grade disagreements are excluded. Disputed shot and
contact labels remain unknown and are masked in training.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import json
from pathlib import Path
from typing import Any

import yaml

from cricketlab.annotation import compute_pilot_report, save_action_annotation
from cricketlab.schemas import (
    ActionRecord,
    ContactLabel,
    Handedness,
    ReviewStatus,
    SHOT_TYPES,
    TemporalEvent,
    Visibility,
)
from cricketlab.splits import assert_player_disjoint_splits, check_dataset_readiness, detect_reencoded_duplicates
from cricketlab.storage import read_actions, read_json, write_actions, write_json

ROOT = Path(__file__).resolve().parents[1]
REVIEW_DIR = ROOT / "runs" / "stage2-review"
OUT_ROOT = ROOT / "data" / "stage2" / "research_v2"
PROTOCOL_PATH = ROOT / "configs" / "research_protocol_v1.yaml"


def _load_shard_reviews(suffix: str) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for p in sorted(REVIEW_DIR.glob(f"*_{suffix}.json")):
        data = read_json(p)
        for item in data.get("reviews", []):
            aid = str(item["action_id"])
            if aid in merged and merged[aid] != item:
                raise ValueError(f"Conflicting reviews for {aid} in reviewer group {suffix}")
            merged[aid] = item
    return merged


def _build_consensus_action(
    action: ActionRecord,
    base_dir: Path,
    rev_a: dict[str, Any],
    rev_b: dict[str, Any],
    *,
    effective_fps_override: float | None = None,
) -> tuple[ActionRecord | None, str | None]:
    """Merge two blinded reviews into a clean research action, or return (None, reason)."""
    if rev_a.get("visible_delivery_ok") is False or rev_b.get("visible_delivery_ok") is False:
        return None, "delivery_visibility_rejected"

    iv_a = rev_a.get("contact_interval_ms")
    iv_b = rev_b.get("contact_interval_ms")
    if not (isinstance(iv_a, list) and len(iv_a) == 2 and isinstance(iv_b, list) and len(iv_b) == 2):
        return None, "missing_contact_interval"
    lo_a, hi_a = float(iv_a[0]), float(iv_a[1])
    lo_b, hi_b = float(iv_b[0]), float(iv_b[1])
    if not all(math.isfinite(t) for t in (lo_a, hi_a, lo_b, hi_b)):
        return None, "invalid_contact_interval"
    if lo_a > hi_a or lo_b > hi_b:
        return None, "inverted_contact_interval"
    # The review protocol requires overlap, including a shared endpoint.
    gap = max(lo_a, lo_b) - min(hi_a, hi_b)
    if gap > 0:
        return None, f"disjoint_contact_intervals_gap_{gap:.0f}ms"
    earliest = min(lo_a, lo_b)
    latest = max(hi_a, hi_b)
    if earliest <= 240.0:
        return None, f"prefix_too_short_{earliest:.0f}ms"

    ga = rev_a.get("technique_overall", "unknown")
    gb = rev_b.get("technique_overall", "unknown")
    if ga not in (0, 1, 2) or gb not in (0, 1, 2):
        return None, "unknown_grade"
    if ga != gb:
        return None, f"grade_disagreement_{ga}_vs_{gb}"
    grade = int(ga)

    ca = str(rev_a.get("contact_class", "unknown"))
    cb = str(rev_b.get("contact_class", "unknown"))
    contact_class = ca if (ca == cb and ca in ("miss", "edge", "miscued", "clean")) else "unknown"

    sa = rev_a.get("shot_type")
    sb = rev_b.get("shot_type")
    shot_type = sa if sa == sb and sa in SHOT_TYPES else "unknown"

    # Resolve camera path to repo-root relative POSIX path so manifest is portable across Windows & WSL Linux
    rec = action.model_copy(deep=True)
    for view, cam in rec.cameras.items():
        abs_p = (base_dir / cam.path).resolve()
        if not abs_p.is_file():
            return None, f"missing_video_{view}"
        cam.path = abs_p.relative_to(ROOT.resolve()).as_posix()
        if cam.fps < 25.0:
            return None, f"fps_below_25_{cam.fps}"

    ref_cam = rec.cameras.get("front") or rec.cameras["side"]
    clip_dur_ms = 1000.0 * ref_cam.frame_count / ref_cam.fps
    if latest > clip_dur_ms or earliest >= clip_dur_ms:
        return None, f"contact_outside_clip_{earliest:.0f}_vs_{clip_dur_ms:.0f}"

    # Handedness consensus if observed
    ha = str(rev_a.get("handedness_observed", "unknown"))
    hb = str(rev_b.get("handedness_observed", "unknown"))
    if ha == hb and ha in ("left", "right"):
        rec.player.handedness = Handedness(ha)

    rec.events["bat_ball_contact"] = TemporalEvent(
        event_name="bat_ball_contact",
        timestamp_ms=earliest,
        frame_index=int(round(earliest * ref_cam.fps / 1000.0)),
        uncertainty_ms=round(max(20.0, (latest - earliest) / 2.0), 1),
        visibility=Visibility.VISIBLE,
        review_status=ReviewStatus.APPROVED,
    )
    rec.labels.technique.overall = grade
    rec.labels.technique.coach_id = "ai_consensus_v1"
    rec.labels.technique.confidence = 0.85
    rec.labels.technique.rationale = f"A: {rev_a.get('rationale', '')} | B: {rev_b.get('rationale', '')}"[:400]
    rec.labels.contact = ContactLabel(
        contact_class=contact_class,
        evidence_source="single_broadcast",
        timestamp_interval_ms=(earliest, latest),
    )
    rec.labels.shot_type = shot_type
    rec.review_status = ReviewStatus.APPROVED
    rec.notes = "Stage 2 blinded two-rubric AI consensus (pending human adjudication)."
    return rec, None


def _assign_stratified_player_splits(
    actions: list[ActionRecord],
    locked_train_players: set[str],
) -> tuple[list[ActionRecord], list[ActionRecord], list[ActionRecord], list[dict[str, str]]]:
    """Assign strictly player-AND-session-disjoint train / validation / sealed test splits.

    First removes any rare bridge clips where a locked training player appears inside an otherwise
    unseen-player international match (so those matches remain cleanly available for unseen
    validation/test evaluation), then groups all remaining actions into connected components over
    (player_id, session_id) so zero players and zero sessions ever cross partitions.
    """
    # Detect sessions dominated by unseen players (>=3 unseen players) that contain 1-3 locked-train bridge clips
    by_session: dict[str, list[ActionRecord]] = defaultdict(list)
    for a in actions:
        by_session[a.session_id].append(a)

    bridge_excluded: list[dict[str, str]] = []
    kept: list[ActionRecord] = []
    for sid, s_acts in sorted(by_session.items()):
        unseen_p = {a.player.player_id for a in s_acts if a.player.player_id not in locked_train_players}
        locked_p = {a.player.player_id for a in s_acts if a.player.player_id in locked_train_players}
        # Only prune bridge clips when an international match has >=4 unseen players and <=1 locked player
        if len(unseen_p) >= 4 and len(locked_p) == 1:
            for a in s_acts:
                if a.player.player_id in locked_p:
                    bridge_excluded.append(
                        {"action_id": a.action_id, "reason": f"session_bridge_pruned_{sid}_{a.player.player_id}"}
                    )
                else:
                    kept.append(a)
        else:
            kept.extend(s_acts)

    # Union-Find connected components over (player_id, session_id)
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(x: tuple[str, str]) -> tuple[str, str]:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: tuple[str, str], y: tuple[str, str]) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for a in kept:
        union(("P", a.player.player_id), ("S", a.session_id))

    comps: dict[tuple[str, str], list[ActionRecord]] = defaultdict(list)
    for a in kept:
        comps[find(("P", a.player.player_id))].append(a)

    train_a: list[ActionRecord] = []
    free_comps: list[list[ActionRecord]] = []
    for comp in comps.values():
        if any(a.player.player_id in locked_train_players for a in comp):
            train_a.extend(a.model_copy(update={"split": "train"}) for a in comp)
        else:
            free_comps.append(comp)

    # Sort free components largest-first so val & test both get strong multi-player, multi-grade coverage
    free_comps.sort(key=lambda c: (len(c), sum(1 for a in c if a.labels.technique.overall == 0)), reverse=True)
    val_a: list[ActionRecord] = []
    test_a: list[ActionRecord] = []
    for comp in free_comps:
        v_poor = sum(1 for a in val_a if a.labels.technique.overall == 0)
        t_poor = sum(1 for a in test_a if a.labels.technique.overall == 0)
        # Balance action counts and poor-execution counts between validation and sealed test
        if (len(val_a), v_poor) <= (len(test_a), t_poor):
            val_a.extend(a.model_copy(update={"split": "validation"}) for a in comp)
        else:
            test_a.extend(a.model_copy(update={"split": "test"}) for a in comp)

    return train_a, val_a, test_a, bridge_excluded


def build(output: Path) -> None:
    # Keep the source reviews, previous audits and frozen manifests immutable.
    if output.exists():
        raise FileExistsError(f"Choose a fresh --output directory. Refusing to replace {output}")

    # 1. Load Stage 2 pending pools
    s2_real = read_actions(ROOT / "data/stage2/real/pending.jsonl")
    s2_taha = read_actions(ROOT / "data/stage2/taha_expansion/pending.jsonl")
    all_pending: dict[str, tuple[ActionRecord, Path]] = {}
    for a in s2_real:
        all_pending[a.action_id] = (a, ROOT / "data/stage2/real")
    for a in s2_taha:
        all_pending[a.action_id] = (a, ROOT / "data/stage2/taha_expansion")

    rev_a_map = _load_shard_reviews("a")
    rev_b_map = _load_shard_reviews("b")
    both_ids = sorted(set(rev_a_map) & set(rev_b_map) & set(all_pending))
    print(f"Loaded Stage 2 blinded reviews: A={len(rev_a_map)}, B={len(rev_b_map)}, overlap={len(both_ids)}", flush=True)

    # 2. Record append-only review_audit.jsonl in runs/stage2-review/ and run compute_pilot_report
    if not both_ids:
        raise ValueError("No paired Stage 2 reviews found")
    output.mkdir(parents=True, exist_ok=False)
    combined_pending_manifest = output / "stage2_combined_pending.jsonl"
    write_actions(combined_pending_manifest, [all_pending[aid][0] for aid in both_ids])
    audit_path = output / "review_audit.jsonl"
    for reviewer_id, rmap in (("ai_rubric_a_biomech", rev_a_map), ("ai_rubric_b_control", rev_b_map)):
        for aid in both_ids:
            item = rmap[aid]
            payload: dict[str, Any] = {
                "reviewer_id": reviewer_id,
                "blind_mode": True,
                "technique_overall": item.get("technique_overall", "unknown"),
                "contact_class": item.get("contact_class", "unknown"),
                "shot_type": item.get("shot_type", "unknown"),
                "rationale": item.get("rationale", ""),
            }
            iv = item.get("contact_interval_ms")
            if isinstance(iv, list) and len(iv) == 2:
                payload["contact_interval_ms"] = [float(iv[0]), float(iv[1])]
            save_action_annotation(combined_pending_manifest, audit_path, aid, payload, blind_mode=True)

    protocol = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    gates = protocol["stage1_pilot_gates"]
    reliability = compute_pilot_report(
        audit_path,
        min_technique_kappa=gates["min_technique_weighted_kappa"],
        min_contact_kappa=gates["min_contact_kappa"],
        min_shot_kappa=gates["min_shot_type_kappa"],
        max_median_contact_delta_ms=gates["max_median_contact_delta_ms"],
        max_unknown_rate=gates["max_unknown_grade_rate"],
    )
    write_json(output / "stage2_reliability_report.json", reliability)
    print(
        f"Stage 2 Reliability ({reliability['overlap_actions']} clips): "
        f"tech_kappa={reliability['technique']['kappa']}, "
        f"contact_kappa={reliability['contact']['kappa']}, "
        f"shot_kappa={reliability['shot_type']['kappa']}, "
        f"median_dt={reliability['timing_agreement']['median_abs_delta_ms']}ms, "
        f"unknown_rate={reliability['unknown_grade_rate']}, "
        f"gates_passed={reliability['pilot_passed']}",
        flush=True,
    )

    # 3. Build consensus Stage 2 actions
    consensus_actions: list[ActionRecord] = []
    excluded: list[dict[str, str]] = []
    for aid in both_ids:
        act, bdir = all_pending[aid]
        rec, err = _build_consensus_action(act, bdir, rev_a_map[aid], rev_b_map[aid])
        if rec is None:
            excluded.append({"action_id": aid, "reason": err or "unknown"})
        else:
            consensus_actions.append(rec)

    # 4. Also merge eligible Stage 1 Pilot Round 2 consensus clips (>=25 fps)
    pilot_acts = read_actions(ROOT / "data/stage1_pilot/manifests/pilot_v1.jsonl")
    p_a = {r["action_id"]: r for r in read_json(ROOT / "runs/stage1-pilot/round2/subagent_a_biomech.json")["reviews"]}
    p_b = {r["action_id"]: r for r in read_json(ROOT / "runs/stage1-pilot/round2/subagent_b_control.json")["reviews"]}
    pilot_added = 0
    for act in pilot_acts:
        if act.action_id in p_a and act.action_id in p_b:
            ra = {**p_a[act.action_id], "visible_delivery_ok": True}
            rb = {**p_b[act.action_id], "visible_delivery_ok": True}
            rec, err = _build_consensus_action(act, ROOT / "data/stage1_pilot", ra, rb)
            if rec is not None:
                consensus_actions.append(rec)
                pilot_added += 1
            else:
                excluded.append({"action_id": act.action_id, "reason": f"pilot:{err}"})

    # 5. Enforce per-player handedness consistency (majority vote per player)
    by_p_hand: dict[str, Counter] = defaultdict(Counter)
    for a in consensus_actions:
        if a.player.handedness.value in ("left", "right"):
            by_p_hand[a.player.player_id][a.player.handedness.value] += 1
    for a in consensus_actions:
        cnt = by_p_hand.get(a.player.player_id)
        if cnt:
            a.player.handedness = Handedness(cnt.most_common(1)[0][0])

    # 6. Lock all existing batter_cohort/train players into train (never val/test)
    cohort_train_pids = {a.player.player_id for a in read_actions(ROOT / "data/batter_cohort/train.jsonl")}
    cohort_val_pids = {a.player.player_id for a in read_actions(ROOT / "data/batter_cohort/validation.jsonl")}
    # Ensure ZERO cohort_val players accidentally appear
    consensus_actions = [a for a in consensus_actions if a.player.player_id not in cohort_val_pids]

    train_a, val_a, test_a, bridge_excl = _assign_stratified_player_splits(consensus_actions, cohort_train_pids)
    excluded.extend(bridge_excl)

    # 7. Run full governance checks (split disjointness, handedness, re-encode + mirror scan)
    readiness = check_dataset_readiness(train_a, val_a, test_a, ood_k=3)
    dups = detect_reencoded_duplicates({"train": train_a, "validation": val_a, "test": test_a}, base_dir=ROOT, check_mirrored=True)
    summary = {
        "purpose": "Stage 2/3 real-footage research development & sealed holdout dataset (AI double-reviewed consensus; pending human verification).",
        "pilot_consensus_added": pilot_added,
        "stage2_consensus_added": len(consensus_actions) - pilot_added,
        "excluded_count": len(excluded),
        "excluded": excluded,
        "splits": {
            name: {
                "actions": len(part),
                "players": len({a.player.player_id for a in part}),
                "sessions": len({a.session_id for a in part}),
                "grades": dict(Counter(str(a.labels.technique.overall) for a in part)),
                "shots": dict(Counter(a.labels.shot_type for a in part)),
                "contacts": dict(Counter(a.labels.contact.contact_class for a in part)),
            }
            for name, part in (("train", train_a), ("validation", val_a), ("test", test_a))
        },
        "readiness_blockers": readiness["blockers"],
        "review_gates": reliability["gates"],
        "training_ready": readiness["training_ready"] and not dups and reliability["pilot_passed"],
        "cross_partition_duplicate_or_mirror_flags": dups,
    }
    write_json(output / "dataset_summary.json", summary)
    if not summary["training_ready"]:
        raise ValueError(f"Review or split checks failed. See {output / 'dataset_summary.json'}")
    manifests_dir = output / "manifests"
    manifests_dir.mkdir()
    for name, part in (("train", train_a), ("validation", val_a), ("test", test_a)):
        write_actions(manifests_dir / f"{name}.jsonl", part)
    print("\n=== Research v2 Split Summary ===", flush=True)
    for name, info in summary["splits"].items():
        print(f"  {name:10s}: {info['actions']:3d} actions, {info['players']:2d} players, grades={info['grades']}", flush=True)
    print(f"Blockers: {summary['readiness_blockers']}, dup/mirror flags: {len(dups)}, training_ready: {summary['training_ready']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT_ROOT, help="New version directory")
    build(parser.parse_args().output)
