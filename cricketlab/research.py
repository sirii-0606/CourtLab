"""Read-only planning from blind reviews. No labels are published to a split."""
from collections import Counter, defaultdict

from .annotation import estimate_sample_size_from_pilot
from .storage import read_review_audits


def pilot_readiness(actions, audit_file, protocol):
    latest = defaultdict(dict)
    for entry in read_review_audits(audit_file):
        latest[entry.action_id][entry.reviewer_id] = entry.updated_labels
    ids = {a.action_id for a in actions}
    if len(ids) != len(actions) or set(latest) - ids:
        raise ValueError("Review audit and manifest action IDs do not match")
    thresholds = protocol["stage4_rq2_movement_criteria"]
    boundary = protocol["prediction_boundary"]
    counts = Counter()
    cells = defaultdict(list)
    reviewed, rows = [], []
    for action in actions:
        labels = list(latest[action.action_id].values())
        def consensus(field):
            values = {v.get(field, "unknown") for v in labels}
            return values.pop() if len(labels) >= 2 and len(values) == 1 else "unknown"

        grade = consensus("technique_overall")
        shot = consensus("shot_type")
        intervals = [v.get("contact_interval_ms") for v in labels]
        reference = None
        if len(labels) >= 2 and all(intervals):
            if max(i[0] for i in intervals) <= min(i[1] for i in intervals):
                reference = min(i[0] for i in intervals)
        reasons = []
        if grade not in (0, 1, 2):
            reasons.append("unresolved_grade")
        if shot == "unknown":
            reasons.append("unresolved_shot")
        if consensus("contact_class") == "unknown":
            reasons.append("unresolved_contact")
        if reference is None:
            reasons.append("missing_or_disjoint_intervals")
        eligible = []
        if grade in (0, 1, 2):
            copy = action.model_copy(deep=True)
            copy.labels.technique.overall = grade
            reviewed.append(copy)
            for h in protocol["horizons_ms"]:
                minimum = boundary["min_fps_for_100ms_horizon" if h <= 100 else "min_fps_for_200ms_plus_horizons"]
                if reference is not None and any(
                    cam.fps >= minimum and 1000 / cam.fps < reference - h
                    for cam in action.cameras.values()
                ):
                    eligible.append(h)
                    counts[h] += 1
            if shot != "unknown" and protocol["primary_horizon_ms"] in eligible:
                cells[action.player.player_id, shot, action.camera_angle_bucket()].append(grade)
        rows.append(dict(action_id=action.action_id, grade=grade, shot_type=shot,
                         earliest_ms=reference, eligible_horizons_ms=eligible, review_reasons=reasons))
    qualifying = defaultdict(set)
    for (player, shot, _), grades in cells.items():
        if (len(grades) >= thresholds["min_actions_per_batter_shot"] and
                len(set(grades)) >= thresholds["min_distinct_grades_per_batter_shot"]):
            qualifying[shot].add(player)
    return {
        "purpose": "Planning only. Reviewer agreement does not establish verified ground truth.",
        "complete_review_pairs": sum(len(latest[a.action_id]) >= 2 for a in actions),
        "manifest_actions": len(actions),
        "grade_counts": dict(Counter(str(r["grade"]) for r in rows)),
        "sample_size_estimate": estimate_sample_size_from_pilot(reviewed),
        "grade_timing_fps_screen": {str(h): counts[h] for h in protocol["horizons_ms"]},
        "qualifying_batters_by_family": {s: len(qualifying[s]) for s in sorted({k[1] for k in cells})},
        "families_meeting_count_gate": sorted(s for s, players in qualifying.items()
            if len(players) >= thresholds["min_qualifying_batters_per_shot_type"]),
        "actions": rows,
    }
