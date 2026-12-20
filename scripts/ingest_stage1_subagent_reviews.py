"""Ingest blinded JSON reviews from both Stage 1 reviewer subagents into review_audit.jsonl
and compute the Stage 1 pilot reliability report, disagreement table, and rubric comparison."""

from __future__ import annotations

import argparse
import tempfile
import json
from pathlib import Path
from typing import Any

from cricketlab.annotation import compute_pilot_report, estimate_sample_size_from_pilot, save_action_annotation
from cricketlab.schemas import ActionRecord
from cricketlab.storage import read_actions, read_json, write_json, read_review_audits, append_review_audit


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "stage1_pilot" / "manifests" / "pilot_v1.jsonl"
PILOT_RUN_DIR = ROOT / "runs" / "stage1-pilot"


def _ingest_file(path: Path, audit_path: Path) -> int:
    data = read_json(path)
    reviewer_id = str(data["reviewer_id"])
    reviews: list[dict[str, Any]] = data["reviews"]
    count = 0
    for item in reviews:
        payload: dict[str, Any] = {
            "reviewer_id": reviewer_id,
            "blind_mode": True,
            "technique_overall": item.get("technique_overall", "unknown"),
            "technique_attributes": item.get("technique_attributes") or {},
            "contact_class": item.get("contact_class", "unknown"),
            "shot_type": item.get("shot_type", "other"),
            "rationale": item.get("rationale", ""),
        }
        iv = item.get("contact_interval_ms")
        if isinstance(iv, (list, tuple)) and len(iv) == 2:
            payload["contact_interval_ms"] = [float(iv[0]), float(iv[1])]
        save_action_annotation(
            MANIFEST,
            audit_path,
            str(item["action_id"]),
            payload,
            blind_mode=True,
        )
        count += 1
    return count


def import_round(file_a: Path, file_b: Path, audit_path: Path) -> tuple[int, int]:
    """Validate both complete batches before appending new or corrected reviews."""
    expected = {a.action_id for a in read_actions(MANIFEST)}
    sources = [read_json(f) for f in (file_a, file_b)]
    reviewers = {s["reviewer_id"].strip() for s in sources}
    if len(reviewers) != 2 or "" in reviewers:
        raise ValueError("Two distinct reviewers required")
    for source in sources:
        rows = source["reviews"]
        if len(rows) != len(expected) or {r["action_id"] for r in rows} != expected:
            raise ValueError("Each reviewer must cover the pilot exactly once")
    latest = {(a.action_id, a.reviewer_id): a for a in read_review_audits(audit_path)}
    if any(aid not in expected or rid not in reviewers for aid, rid in latest):
        raise ValueError("Mixed rounds. Use an independent directory for each reviewer pair.")
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "audit.jsonl"
        for source in (file_a, file_b):
            _ingest_file(source, staged)
        entries = read_review_audits(staged)
    counts = {r: 0 for r in reviewers}
    for entry in entries:
        previous = latest.get((entry.action_id, entry.reviewer_id))
        if previous and (entry.updated_labels, entry.rationale, entry.annotation_version) == (
                previous.updated_labels, previous.rationale, previous.annotation_version):
            continue
        append_review_audit(audit_path, entry)
        counts[entry.reviewer_id] += 1
    return tuple(counts[s["reviewer_id"].strip()] for s in sources)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=PILOT_RUN_DIR)
    parser.add_argument("--round-label", default="Round 1")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    audit_path = run_dir / "review_audit.jsonl"
    report_path = run_dir / "pilot_report.json"


    file_a = run_dir / "subagent_a_biomech.json"
    file_b = run_dir / "subagent_b_control.json"
    n_a, n_b = import_round(file_a, file_b, audit_path)

    report = compute_pilot_report(audit_path)

    # Estimate Stage 2 sample size & ICC from agreed pilot grades (strictly non-mutating)
    a_map = {r["action_id"]: r for r in read_json(file_a)["reviews"]}
    b_map = {r["action_id"]: r for r in read_json(file_b)["reviews"]}
    pilot_actions = read_actions(MANIFEST)
    consensus_actions: list[ActionRecord] = []
    for act in pilot_actions:
        ga = a_map[act.action_id]["technique_overall"]
        gb = b_map[act.action_id]["technique_overall"]
        grade = ga if ga == gb else "unknown"
        consensus_actions.append(
            act.model_copy(
                update={
                    "labels": act.labels.model_copy(
                        update={
                            "technique": act.labels.technique.model_copy(update={"overall": grade})
                        }
                    )
                }
            )
        )
    report["sample_size_estimate"] = estimate_sample_size_from_pilot(consensus_actions)
    write_json(report_path, report)

    print(f"[{args.round_label}] Ingested {n_a} Rubric A + {n_b} Rubric B reviews into {audit_path}")
    print(f"Overlap actions: {report['overlap_actions']}")
    print("Technique agreement:", report["technique"])
    print("Contact agreement:", report["contact"])
    print("Shot type agreement:", report["shot_type"])
    print("Timing agreement:", report["timing_agreement"])
    print("Unknown grade rate:", report["unknown_grade_rate"])
    print(f"Disagreements: {report['disagreement_count']} (severe technique 0-vs-2: {report['severe_disagreement_count']})")
    print("Pilot passed all Stage 1 gates:", report["pilot_passed"])
    for gate_name, gate in report["gates"].items():
        print(f"  - {gate_name}: value={gate['value']} threshold={gate['threshold']} passed={gate['passed']}")
    print("Stage 2 sample-size / ICC estimate:", report["sample_size_estimate"])

    from collections import Counter

    prov_map = {r["action_id"]: r for r in read_json(ROOT / "data" / "stage1_pilot" / "pilot_selection_audit.json")["clips"]}
    dist_a = Counter(r["technique_overall"] for r in a_map.values())
    dist_b = Counter(r["technique_overall"] for r in b_map.values())

    lines = [
        f"# Stage 1 Pilot Report ({args.round_label}) — Two-Subagent Blinded Rubric Stress-Test",
        "",
        "> **Governance Notice**: Both reviewers below are blinded AI vision subagents (`ai_rubric_a_biomech` and `ai_rubric_b_control`). Use these results to verify rubric clarity, timing precision, and Stage 2 sample-size planning; human adjudication is still required before claiming human-verified ground truth.",
        "",
        "## 1. Stage 1 Reliability Gates",
        "",
        "| Gate | Value | Threshold | Result |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for gname, g in report["gates"].items():
        lines.append(f"| `{gname}` | `{g['value']}` | `{g['threshold']}` | **{'PASS' if g['passed'] else 'FAIL'}** |")

    sse = report["sample_size_estimate"]
    lines += [
        "",
        f"- **Overall Stage 1 Gate Status**: `{'PASSED ALL GATES' if report['pilot_passed'] else 'FAILED (needs refinement)'}`",
        f"- **Technique exact agreement**: `{report['technique']['exact_agreement']*100:.1f}%` · Quadratic weighted $\\kappa_w = {report['technique']['kappa']}$ · Severe `0`-vs-`2` disagreements: `{report['severe_disagreement_count']}`",
        f"- **Contact exact agreement**: `{report['contact']['exact_agreement']*100:.1f}%` (`{report['contact']['pairs']}/{len(pilot_actions)}`) · $\\kappa = {report['contact']['kappa']}$",
        f"- **Shot family exact agreement**: `{report['shot_type']['exact_agreement']*100:.1f}%` · $\\kappa = {report['shot_type']['kappa']}$",
        f"- **Timing interval overlap**: `{report['timing_agreement']['interval_overlap_rate']*100:.1f}%` (`{report['timing_agreement']['interval_pairs']}/{len(pilot_actions)}` interval pairs) · Median $|\\Delta t|$ = `{report['timing_agreement']['median_abs_delta_ms']} ms` · Max = `{report['timing_agreement']['max_abs_delta_ms']} ms`",
        f"- **Grade distribution**: Rubric A (Biomechanics) = `{dict(dist_a)}` | Rubric B (Style-Neutral Control) = `{dict(dist_b)}`",
        "",
        "## 2. Technique Disagreements (Rubric A vs. Rubric B)",
        "",
        "| Action | Player | Rubric A (Biomech) | Rubric B (Control) | Archive Runs / Out |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for aid in sorted(a_map):
        if a_map[aid]["technique_overall"] != b_map[aid]["technique_overall"]:
            pr = prov_map[aid]
            lines.append(
                f"| `{aid}` | `{pr['player_id']}` | `{a_map[aid]['technique_overall']}` | `{b_map[aid]['technique_overall']}` | "
                f"`{pr['runs']}` / `{pr['out']}` |"
            )

    lines += [
        "",
        "## 3. Shot-Family Disagreements (Rubric A vs. Rubric B)",
        "",
        "| Action | Rubric A | Rubric B | Archive Label (Unblinded Check) |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for aid in sorted(a_map):
        if a_map[aid]["shot_type"] != b_map[aid]["shot_type"]:
            pr = prov_map[aid]
            lines.append(
                f"| `{aid}` | `{a_map[aid]['shot_type']}` | `{b_map[aid]['shot_type']}` | `{pr['archive_shot_type']}` (`{pr['source_class']}`) |"
            )

    lines += [
        "",
        "## 4. Largest Contact-Timing Deltas (> 33 ms)",
        "",
        "| Action | Rubric A Interval (ms) | Rubric B Interval (ms) | |Δ Earliest| (ms) | Intervals Overlap? |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for row in report["disagreement_table"]:
        if (row["contact_delta_ms"] or 0) > 33:
            lines.append(
                f"| `{row['action_id']}` | `{row['contact_interval_a_ms']}` | `{row['contact_interval_b_ms']}` | "
                f"`{row['contact_delta_ms']}` | `{row['intervals_overlap']}` |"
            )

    lines += [
        "",
        "## 5. Stage 2 Sample-Size & ICC Estimate (from Agreed Pilot Grades)",
        "",
        f"- Agreed usable pilot actions: `{sse.get('usable_pilot_actions')}` across `{sse.get('pilot_players')}` batters",
        f"- Grade counts (`0 / 1 / 2`): `{sse.get('grade_counts')}` · Mean = `{sse.get('grade_mean')}`, SD = `{sse.get('grade_sd')}`",
        f"- Between-batter ICC: `{sse.get('icc_batter')}` · Design effect (`m={sse.get('assumed_actions_per_player')}`): `{sse.get('design_effect')}`",
        f"- Recommended held-out test size (`±{sse.get('target_mae_half_width')}` MAE 95% half-width): **`{sse.get('recommended_heldout_actions')}` actions** across **`{sse.get('recommended_heldout_players')}` unseen batters** (≈ `{sse.get('recommended_total_players_70_15_15')}` total players for a 70/15/15 split).",
    ]

    summary_md = run_dir / "STAGE1_PILOT_SUMMARY.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_md}")


if __name__ == "__main__":
    main()
