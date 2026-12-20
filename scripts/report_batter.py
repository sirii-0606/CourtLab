"""Summarize both tasks without combining their evidence or denominators."""
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np

from scripts.compare_batter import OUT, metric, paired, table


def fmt(d):
    return f"{d['correct']}/{d['n']} ({d['pct']}%)" if d["n"] else "No calls"


def main():
    summary = json.loads((OUT/"comparison.json").read_text())
    base = json.loads((OUT/"base/summary.json").read_text())
    train = json.loads((OUT/"training.json").read_text())
    replay = json.loads((OUT/"offline_validation.json").read_text())
    prior = json.loads((OUT/"prior_overlap.json").read_text()) if (OUT/"prior_overlap.json").exists() else []
    train_ids = {json.loads(line)["action_id"] for line in Path("data/batter_cohort/train.jsonl").read_text().splitlines()}
    for key in ("candidate","offline_replay"):
        with np.load(OUT/(key+".npz")) as z:
            assert set(z["actions"]) <= train_ids
            assert not set(z["actions"]) & {"BS_0008","BS_0126"}
    rows = list(table(OUT/"comparison.csv").values())
    post = table(OUT/"offline_replay.csv")
    for r in rows:
        p=post[r["clip_id"]]
        assert p["truth"]==r["truth"]
        r.update(replay=p.get("raw_shot_type"), released_replay=p.get("shot_type"))
    by_name = dict(previous="Previous forecast",control="Fresh frozen control",
                   raw_shot_type="Retrained forecast",replay="Offline replay")
    labels = {"raw_shot_type":"shot_type","replay":"released_replay"}
    lines = ["# 60-clip real GPU comparison","",
             "The control uses baseline_5.joblib with automatic impact detection. The candidate uses the new DINOv3 shot head and the same fresh timestamps. Replay sees the follow-through and has a different task. No production bundle was replaced.","",
             "| Model | Raw matches / available | After candidate abstention |",
             "|---|---|---|"]
    for k,name in by_name.items():
        lines.append(f"| {name} | {fmt(metric(rows,k))} | {fmt(metric(rows,labels[k])) if k in labels else 'See control verdicts'} |")
    lines += ["","Raw matches include guesses suppressed by evidence checks. The 60 labels describe shot families. They cannot verify contact quality, scoring or good versus bad technique.","","## Paired forecast changes",""]
    for k in ("previous","control"):
        d=paired(rows,k,"raw_shot_type")
        lines.append(f"- Against {by_name[k].lower()} on common clips, agreement went from {fmt(d['old'])} to {fmt(d['new'])}. The candidate gained {d['gained']} and lost {d['lost']}.")
    d=paired([r for r in rows if r["clip_id"]!="AT_HOOK_04"],"previous","raw_shot_type")
    lines += ["",f"AT_HOOK_04 repeats part of AT_HOOK_01 despite a different file hash. Both are included as requested. Excluding AT_HOOK_04 alone gives {fmt(d['old'])} previous and {fmt(d['new'])} candidate on paired clips."]
    lines += ["",f"Forecast statuses were {summary['statuses']}. Replay statuses were {dict(Counter(r['status'] for r in post.values()))}.",
              "", "Missing impact estimates occurred on "+", ".join(r["clip_id"] for r in rows if not r["impact"])+".",
              "", "## Raw top choice by archive label","",
              "| Archive class | Previous | Control | Candidate | Replay |","|---|---|---|---|---|"]
    for s in sorted({r["source"] for r in rows}):
        group=[r for r in rows if r["source"]==s]
        lines.append("| "+s+" | "+" | ".join(fmt(metric(group,k)) for k in by_name)+" |")
    lines += ["","## Coverage and timing","",
              f"The frozen control analyzed {base['analyzed_ok']}/60. Its verdict counts were {base['verdict_counts']}. These are the existing technique outputs.",
              "",f"Mean pose, bat and ball coverage were {base['mean_pose_coverage']:.1%}, {base['mean_bat_coverage']:.1%} and {base['mean_ball_coverage']:.1%}. These are frame coverage measures. They cannot establish continuous tracking. Single-view footage has no measurable camera synchronization uncertainty.",
              "",f"Control median elapsed time was {base['latency_seconds']['p50']} s and p95 was {base['latency_seconds']['p95']} s. Candidate times below include cumulative GPU feature extraction to the last sample plus head computation, excluding model loading and impact estimation. Some GPU work overlapped. These are offline measurements.",
              "", "| Lead target | Raw matches | After abstention | Median ms | p95 ms |", "|---|---|---|---|---|"]
    for h,r in summary["timing"].items():
        lines.append(f"| {h} ms | {fmt(r['raw'])} | {fmt(r['released'])} | {r['median_ms']:.1f} | {r['p95_ms']:.1f} |")
    lines += ["","Each forecast sample preceded its estimated cutoff. Automatic impact scouting sees the full clip independently. Estimated impact may differ from actual contact, so this is an offline evaluation. Zero lead uses only frames strictly before that estimate.",
              "","## Training and limits","",
              f"Of 106 additional clips, 92 were assigned to training. The forecast trained on {train['train']} usable clips and matched {train['correct']}/14 validation shots. The separate replay fit used {replay['training']} and matched {fmt(metric(replay['validation'],'raw_shot_type'))}. The run bucket head matched {train['run_correct']}/14 validation outcomes. Boundaries dominate the sample.",
              "",f"Unique scorecard joins linked {len(set(v['player_id'] for v in prior))} training batters to earlier pilot footage in the reviewed subset. IDs and impacts are provisional. The 14 training batters and three validation batters are disjoint. Some external IDs are unknown. All 60 were evaluated anonymously and excluded from fitting. These results cannot establish personal improvement.",
              "","Source clips came from [rokmr/cricket-shot](https://huggingface.co/datasets/rokmr/cricket-shot). Contains information from [Cricsheet](https://cricsheet.org/) which is made available under the ODC Attribution License.",
              "","The per-clip files are [forecast comparison](comparison.csv), [forecast horizons](horizons.csv) and [replay](offline_replay.csv)."]
    with (OUT/"tracks.csv").open() as f:
        tracks=list(csv.DictReader(f))
    assert {r["clip_id"] for r in tracks} == {r["clip_id"] for r in rows if r["impact"]}
    lines += ["","## Track continuity","",
              "A separate causal tracker pass used the candidate's sample times before estimated impact. A gap is a consecutive sequence of absent mask values. See [per-clip gaps](tracks.csv)."]
    for key in ("bat","ball"):
        lengths=[int(r[key+"_max_gap"]) for r in tracks]
        lines.append(f"- {key.title()} had at least one gap in {sum(n>0 for n in lengths)}/{len(tracks)} clips. The median longest gap was {np.median(lengths):g} samples and the maximum was {max(lengths)}.")
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
