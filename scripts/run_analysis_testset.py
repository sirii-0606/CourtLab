"""Run PitchLab's upload-a-video analysis over the separate analysis test set.

For every clip this does exactly what the app does for an uploaded video (shared code path
`cricketlab.video_analysis.analyze_video_clip`): auto-detect impact, score the batsman strictly
before impact, and return a Good / Acceptable / Bad verdict. No annotation is involved.

Usage (GPU, WSL):
  python -m scripts.run_analysis_testset \
      --bundle artifacts/cricket-real-pilot-84/ablations/baseline_5.joblib \
      --testset data/analysis_testset --output artifacts/analysis-testset-run

Outputs: results.jsonl (incremental, resumable), results.csv, summary.json, REPORT.md

Honesty notes baked into the report:
  * The set has shot-type labels only; there is no good/bad ground truth, so no good/bad accuracy
    is reported. Verdict counts are behaviour statistics, not correctness.
  * Disjointness from all training/validation/test material is re-verified here (SHA-256).
  * Causality is asserted per clip: the prediction time must be strictly before detected impact.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cricketlab.inference import CricketPredictor  # noqa: E402
from cricketlab.storage import digest_file  # noqa: E402
from cricketlab.video_analysis import analyze_video_clip  # noqa: E402
from scripts.build_analysis_testset import _collect_used  # noqa: E402


def _pctl(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def _flatten(item: dict, analysis: dict | None, error: str | None, seconds: float) -> dict:
    row = {
        "clip_id": item["clip_id"],
        "source_class": item["source_class"],
        "mapped_shot_type": item["mapped_shot_type"],
        "status": "error" if error else "ok",
        "error": error,
        "seconds": round(seconds, 2),
    }
    if analysis is None:
        return row
    pred = analysis["prediction"]
    shot_probs = pred.get("shot_type") or {}
    top_shot = max(shot_probs.items(), key=lambda kv: kv[1])[0] if shot_probs else None
    contact_probs = pred.get("contact") or {}
    iq = pred.get("input_quality") or {}
    row.update(
        {
            "verdict": pred.get("shot_verdict"),
            "prediction_status": pred.get("status"),
            "good_vs_bad_score": pred.get("good_vs_bad_score"),
            "p_good": (pred.get("technique") or {}).get("good"),
            "p_acceptable": (pred.get("technique") or {}).get("acceptable"),
            "p_poor": (pred.get("technique") or {}).get("poor"),
            "p_clean_contact": contact_probs.get("clean"),
            "predicted_shot": top_shot,
            "ood_distance": pred.get("ood_distance"),
            "ood_threshold": pred.get("ood_threshold"),
            "pose_coverage": iq.get("pose_coverage"),
            "bat_coverage": iq.get("bat_coverage"),
            "ball_coverage": iq.get("ball_coverage"),
            "contact_ms": analysis.get("contact_ms"),
            "contact_source": analysis.get("contact_source"),
            "prediction_time_ms": pred.get("prediction_time_ms"),
            "lead_time_ms": pred.get("estimated_time_to_contact_ms"),
        }
    )
    pt, cm = row["prediction_time_ms"], row["contact_ms"]
    row["causal_ok"] = bool(pt is not None and cm is not None and float(pt) < float(cm))
    return row


def _summarize(rows: list[dict], disjoint: dict, bundle: Path) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    failed = [r for r in rows if r["status"] != "ok"]
    verdicts: dict[str, int] = {}
    for r in ok:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    scored = [r for r in ok if r["verdict"] in ("GOOD_TECHNIQUE", "ACCEPTABLE_TECHNIQUE", "POOR_TECHNIQUE")]
    abstained = [r for r in ok if r not in scored]
    auto = [r for r in ok if r.get("contact_source") == "auto_estimated"]
    causal = [r for r in ok if r.get("causal_ok")]
    seconds = [r["seconds"] for r in ok]
    shot_match = [r for r in ok if r.get("predicted_shot") == r["mapped_shot_type"]]

    by_class: dict[str, dict] = {}
    for cls in sorted({r["source_class"] for r in rows}):
        sub = [r for r in ok if r["source_class"] == cls]
        sc = [r for r in sub if r["verdict"] in ("GOOD_TECHNIQUE", "ACCEPTABLE_TECHNIQUE", "POOR_TECHNIQUE")]
        by_class[cls] = {
            "clips": len([r for r in rows if r["source_class"] == cls]),
            "analyzed": len(sub),
            "scored": len(sc),
            "abstained": len(sub) - len(sc),
            "mean_good_vs_bad": round(statistics.fmean([r["good_vs_bad_score"] for r in sc]), 3) if sc else None,
            "good": sum(r["verdict"] == "GOOD_TECHNIQUE" for r in sc),
            "acceptable": sum(r["verdict"] == "ACCEPTABLE_TECHNIQUE" for r in sc),
            "poor": sum(r["verdict"] == "POOR_TECHNIQUE" for r in sc),
            "shot_type_top1_agreement": (
                round(sum(r["predicted_shot"] == r["mapped_shot_type"] for r in sub) / len(sub), 3) if sub else None
            ),
        }

    def mean(key: str) -> float | None:
        vals = [r[key] for r in ok if r.get(key) is not None]
        return round(statistics.fmean(vals), 3) if vals else None

    return {
        "bundle": str(bundle),
        "clips_total": len(rows),
        "analyzed_ok": len(ok),
        "failed": len(failed),
        "failures": [{"clip_id": r["clip_id"], "error": r["error"]} for r in failed],
        "disjointness": disjoint,
        "verdict_counts": verdicts,
        "scored_rate": round(len(scored) / len(ok), 3) if ok else None,
        "abstention_rate": round(len(abstained) / len(ok), 3) if ok else None,
        "auto_impact_detected_rate": round(len(auto) / len(ok), 3) if ok else None,
        "causality_ok_rate": round(len(causal) / len(ok), 3) if ok else None,
        "causality_violations": [r["clip_id"] for r in ok if not r.get("causal_ok")],
        "mean_pose_coverage": mean("pose_coverage"),
        "mean_bat_coverage": mean("bat_coverage"),
        "mean_ball_coverage": mean("ball_coverage"),
        "latency_seconds": {
            "p50": _pctl(seconds, 0.5),
            "p95": _pctl(seconds, 0.95),
            "mean": round(statistics.fmean(seconds), 2) if seconds else None,
        },
        "shot_type_top1_agreement": round(len(shot_match) / len(ok), 3) if ok else None,
        "by_source_class": by_class,
    }


def _report(summary: dict) -> str:
    d = summary["disjointness"]
    lines = [
        "# PitchLab Video Analysis Test-Set Report",
        "",
        f"- Bundle: `{summary['bundle']}`",
        f"- Clips: **{summary['clips_total']}** | analyzed OK: **{summary['analyzed_ok']}** | failed: **{summary['failed']}**",
        f"- Disjoint from all earlier data: **{d['disjoint']}** "
        f"({d['overlapping_sha256']} overlapping SHA-256 of {d['testset_clips']} clips vs {d['reference_digests']} reference digests)",
        f"- Impact auto-detected on **{summary['auto_impact_detected_rate']}** of clips",
        f"- Prediction strictly before impact on **{summary['causality_ok_rate']}** of clips "
        f"(violations: {summary['causality_violations'] or 'none'})",
        f"- Verdict counts: `{summary['verdict_counts']}`",
        f"- Scored (Good/Acceptable/Bad): **{summary['scored_rate']}** | abstained (OOD / insufficient evidence): **{summary['abstention_rate']}**",
        f"- Mean coverage: pose **{summary['mean_pose_coverage']}**, bat **{summary['mean_bat_coverage']}**, ball **{summary['mean_ball_coverage']}**",
        f"- Latency per clip (s): {summary['latency_seconds']}",
        f"- Shot-type top-1 agreement vs archive label (coarse 7-class mapping): **{summary['shot_type_top1_agreement']}**",
        "",
        "## By source class",
        "",
        "| Class | Clips | Scored | Abstained | Good | Acc | Poor | Mean good-vs-bad | Shot top-1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cls, v in summary["by_source_class"].items():
        lines.append(
            f"| {cls} | {v['clips']} | {v['scored']} | {v['abstained']} | {v['good']} | {v['acceptable']} | "
            f"{v['poor']} | {v['mean_good_vs_bad']} | {v['shot_type_top1_agreement']} |"
        )
    lines += [
        "",
        "## How to read this honestly",
        "",
        "- This set has **no coach good/bad labels**, so there is **no good-vs-bad accuracy** here. "
        "Verdict counts describe model behaviour, not correctness.",
        "- Shot-type agreement uses the archive's class (sweep/lofted map to `other`), a weak but real label.",
        "- Models were trained on AI-assisted draft labels from a small, single-camera pool, so treat the verdicts as a "
        "prototype signal until coach-graded clips are added as a separate labelled set.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/cricket-real-pilot-84/ablations/baseline_5.joblib"))
    parser.add_argument("--testset", type=Path, default=Path("data/analysis_testset"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/analysis-testset-run"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    testset = args.testset.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((testset / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"][: args.limit] if args.limit else manifest["items"]

    # Independent disjointness re-verification (recomputes digests from the files on disk).
    _, ref_digests = _collect_used(args.data_dir.resolve())
    own = {item["clip_id"]: digest_file(testset / item["video"]) for item in items}
    if any(own[item["clip_id"]] != item["sha256"] for item in items):
        raise ValueError("Clip content differs from test manifest")
    overlap = sorted(cid for cid, dg in own.items() if dg in ref_digests)
    disjoint = {
        "disjoint": not overlap and len(set(own.values())) == len(own),
        "testset_clips": len(own),
        "reference_digests": len(ref_digests),
        "overlapping_sha256": len(overlap),
        "overlapping_clip_ids": overlap,
        "duplicate_digests_inside_set": len(own) - len(set(own.values())),
    }
    print(json.dumps({"disjointness": disjoint}, indent=2), file=sys.stderr, flush=True)
    if not disjoint["disjoint"]:
        raise SystemExit("Test set is not disjoint from earlier data; refusing to run.")

    results_path = out / "results.jsonl"
    done: dict[str, dict] = {}
    if results_path.is_file() and not args.no_resume:
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["status"] == "ok":
                    done[row["clip_id"]] = row
    elif results_path.is_file():
        results_path.unlink()

    predictor = CricketPredictor(args.bundle.resolve())
    with results_path.open("a", encoding="utf-8") as sink:
        for n, item in enumerate(items, 1):
            if item["clip_id"] in done:
                continue
            started = time.perf_counter()
            analysis, error = None, None
            try:
                analysis = analyze_video_clip(
                    predictor,
                    action_id=item["clip_id"],
                    side_video=testset / item["video"],
                    collect_telemetry=False,
                )
            except Exception as exc:  # keep going; failures are reported, never hidden
                error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc(file=sys.stderr)
            row = _flatten(item, analysis, error, time.perf_counter() - started)
            if analysis:
                snapshots = analysis["horizon_predictions"]
                assert all(p["prediction_time_ms"] < analysis["contact_ms"] - int(h) for h,p in snapshots.items())
                with (out / "snapshots.jsonl").open("a", encoding="utf-8") as audit:
                    audit.write(json.dumps({k:analysis[k] for k in ("action_id","contact_ms","prediction","horizon_predictions")})+"\n")
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            done[item["clip_id"]] = row
            print(f"[{n}/{len(items)}] {item['clip_id']}: {row.get('verdict') or row['status']}", file=sys.stderr, flush=True)

    rows = [done[item["clip_id"]] for item in items if item["clip_id"] in done]
    if rows:
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("clip_id", "source_class"), k))
        with (out / "results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    summary = _summarize(rows, disjoint, args.bundle)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "REPORT.md").write_text(_report(summary), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_source_class"}, indent=2))


if __name__ == "__main__":
    main()
