"""Locked, anonymous comparison of all 60 archive clips."""
from collections import Counter
import csv
import json
from pathlib import Path
import time

import numpy as np

from cricketlab.batter_model import HORIZONS, prefix, predict
from cricketlab.storage import digest_file, write_json
from scripts.extract_batter import OUT, TEST, BUNDLE
from scripts.train_batter import load_features

PREVIOUS = Path("artifacts/analysis-testset-rerun-20261218")


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_id = {r["clip_id"]:r for r in rows}
    if len(by_id) != 60 or len(rows)!=60:
        raise ValueError(path)
    return by_id


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def score(model, data, h):
    start = time.perf_counter()
    x, audit = prefix(data, h)
    result = predict(model,x)
    head = (time.perf_counter()-start)*1000
    if audit["last_ms"] is not None and audit["last_ms"] >= data["cutoff"]-h:
        raise ValueError("Cutoff violation")
    return dict(horizon=h, head_ms=head, total_ms=head+audit["feature_ms"], **audit, **result)


def metric(rows, key):
    values = [r for r in rows if r.get(key)]
    n = len(values)
    correct = sum(r[key] == r["truth"] for r in values)
    return dict(correct=correct,n=n,pct=round(100*correct/n,1) if n else None)


def paired(rows, old, new):
    matched = [r for r in rows if r.get(old) and r.get(new)]
    return dict(old=metric(matched,old), new=metric(matched,new),
                gained=sum(r[old]!=r["truth"]==r[new] for r in matched),
                lost=sum(r[old]==r["truth"]!=r[new] for r in matched))


def main():
    prev, base = table(PREVIOUS/"results.csv"), table(OUT/"base/results.csv")
    items = json.loads((TEST/"manifest.json").read_text())["items"]
    if len(items)!=60 or set(prev)!=set(base) or set(base)!={i["clip_id"] for i in items}:
        raise ValueError("Test sets differ")
    with np.load(OUT/"candidate.npz") as z:
        model = dict(z)
    bundle = digest_file(BUNDLE)
    if model["bundle"] != bundle:
        raise ValueError("Extractor changed")
    rows, horizons = [], []
    for item in items:
        k = item["clip_id"]
        p,b = prev[k],base[k]
        if digest_file(TEST/item["video"])!=item["sha256"] or not (
                p["mapped_shot_type"]==b["mapped_shot_type"]==item["mapped_shot_type"]):
            raise ValueError(k)
        r = dict(clip_id=k, truth=item["mapped_shot_type"], source=item["source_class"],
                 previous=p.get("predicted_shot"), control=b.get("predicted_shot"),
                 previous_verdict=p.get("verdict"), control_verdict=b.get("verdict"),
                 previous_impact=p.get("contact_ms"), impact=b.get("contact_ms"),
                 error=b.get("error"), status="unresolved_impact")
        if b["status"]=="ok":
            if b["causal_ok"]!="True":
                raise ValueError(k)
            data = load_features(k,item["sha256"],float(b["contact_ms"]),bundle)
            for h in HORIZONS:
                v = score(model,data,h)
                horizons.append(dict(clip_id=k,truth=r["truth"],**v))
                if h==0:
                    r.update(v)
        rows.append(r)
    keys = ("previous","control","raw_shot_type","shot_type")
    totals = {key:metric(rows,key) for key in keys}
    pairs = {key:paired(rows,key,"raw_shot_type") for key in keys[:2]}
    by_source = {s:{key:metric([r for r in rows if r["source"]==s],key) for key in keys}
                 for s in sorted({r["source"] for r in rows})}
    audit = {}
    for h in HORIZONS:
        group = [r for r in horizons if r["horizon"]==h]
        valid = [r for r in group if r.get("raw_shot_type")]
        audit[h] = dict(raw=metric(group,"raw_shot_type"), released=metric(group,"shot_type"),
                        median_ms=float(np.median([r["total_ms"] for r in valid])) if valid else None,
                        p95_ms=float(np.percentile([r["total_ms"] for r in valid],95)) if valid else None)
    coverage = {k:float(np.mean([float(r[k]) for r in base.values() if r.get(k)]))
                for k in ("pose_coverage","bat_coverage","ball_coverage")}
    summary = dict(totals=totals, paired=pairs, by_source=by_source,
                   statuses=dict(Counter(r["status"] for r in rows)), timing=audit,
                   control_coverage=coverage, candidate_sha256=digest_file(OUT/"candidate.npz"),
                   previous_sha256=digest_file(PREVIOUS/"results.csv"))
    write_table(OUT/"comparison.csv",rows)
    write_table(OUT/"horizons.csv",horizons)
    write_json(OUT/"comparison.json",summary)
    print(totals,pairs,summary["statuses"])


if __name__=="__main__":
    main()
