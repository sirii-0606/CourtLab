"""Stage expanded training and separate-match held-out clips from SNP + F3Set."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from math import isfinite
from pathlib import Path
import random

import cv2
from huggingface_hub import hf_hub_download

from shot_prototype.artifacts import atomic_write, read_manifest, write_json


SNP_REPO = "OpenSportsLab/soccernetpro-localization-tennis"
SNP_REVISION = "98b9eb70b0dfc60c7ae342309b466ba05d68765d"


def norm_tokens(name):
    return set(name.lower().replace("-", "_").split("_"))


def load_f3set_by_match(f3set_dir):
    by_match = defaultdict(list)
    for split in ("train", "val", "test"):
        path = Path(f3set_dir) / f"{split}.json"
        for rally in json.loads(path.read_text(encoding="utf-8")):
            match, start, end = rally["video"].rsplit("_", 2)
            by_match[match].append((split, int(start), int(end), rally))
    return by_match


def match_f3set_rally(base, seg_start, seg_end, shots, events, fps, f3_by_match):
    year, tourn = base.split("_")[1], base.split("_")[0]
    players = set(base.split("_")[-2:])
    cands = [
        m for m in f3_by_match
        if m.startswith(year) and players.issubset(norm_tokens(m)) and tourn[:4] in m.lower().replace("_", "")
    ]
    if not cands:
        return None, None
    f3_match = cands[0]
    best = max(f3_by_match[f3_match], key=lambda fr: min(seg_end, fr[2]) - max(seg_start, fr[1]))
    if min(seg_end, best[2]) - max(seg_start, best[1]) <= 0:
        return f3_match, None
    f_evs = sorted(best[3]["events"], key=lambda ev: ev["frame"])
    if len(f_evs) != len(shots):
        return f3_match, None
    if not all(fev["label"].split("_")[0] == events[si]["label"].split("_")[0] for fev, si in zip(f_evs, shots)):
        return f3_match, None
    for fev, shot in zip(f_evs, shots, strict=True):
        snp_frame = seg_start + round(int(events[shot]["position_ms"]) * fps / 1000)
        if abs(snp_frame - (best[1] + fev["frame"])) > 2:
            return f3_match, None
    return f3_match, f_evs


def stroke_type_from_labels(snp_label, f3_label=None):
    if f3_label:
        _, _, action, hand, technique, *_ = f3_label.split("_")
        if action == "serve":
            return "serve"
        if technique not in ("-", ""):
            return f"{hand}_{technique}" if hand in ("fh", "bh") else technique
        return action
    return "serve" if "serve" in snp_label else "swing"


def collect_candidates(f3set_dir, existing_ids):
    f3_by_match = load_f3set_by_match(f3set_dir)
    train_pool, test_pool = [], []
    seen_rallies = set()

    for snp_split in ("train", "valid", "test"):
        ann_path = hf_hub_download(
            SNP_REPO, f"annotations-localization-{snp_split}.json",
            revision=SNP_REVISION, repo_type="dataset",
        )
        items = json.loads(Path(ann_path).read_text(encoding="utf-8"))["data"]
        dest = test_pool if snp_split == "test" else train_pool
        for rally in items:
            rid = rally["id"]
            if rid in seen_rallies:
                continue
            seen_rallies.add(rid)
            meta = rally["metadata"]
            base = meta["base_video"]
            evs = sorted(rally["events"], key=lambda ev: int(ev["position_ms"]))
            shots = [i for i, ev in enumerate(evs) if "serve" in ev["label"] or "swing" in ev["label"]]
            if not shots:
                continue
            fps = float(meta["fps_raw"])
            num_frames = int(meta["num_frames"])
            if not isfinite(fps) or fps <= 0 or num_frames < 10:
                continue
            f3_match, f_evs = match_f3set_rally(
                base, meta["segment_start"], meta["segment_end"], shots, evs, fps, f3_by_match
            )
            group = f"f3set:{f3_match}" if f3_match else f"osl:{base}"
            shot_frames = [
                max(0, min(num_frames - 1, round(int(evs[si]["position_ms"]) / 1000.0 * fps)))
                for si in shots
            ]
            for idx, si in enumerate(shots):
                lbl = evs[si]["label"]
                if not lbl.startswith("near_court"):
                    continue
                is_last = idx == len(shots) - 1
                no_bounce = is_last and (si == len(evs) - 1)
                fev = f_evs[idx] if f_evs else None
                if fev:
                    outcome = fev["outcome"]
                    bucket = "err" if outcome in ("forced-err", "unforced-err") else "in"
                    source_outcome = f"f3set:{outcome}"
                    stype = stroke_type_from_labels(lbl, fev["label"])
                elif no_bounce:
                    outcome = "snp_no_bounce_err"
                    bucket = "err"
                    source_outcome = "snp:no_bounce_after_last_shot"
                    stype = stroke_type_from_labels(lbl)
                elif not is_last:
                    outcome = "snp_nonlast_in"
                    bucket = "in"
                    source_outcome = "snp:rally_continues"
                    stype = stroke_type_from_labels(lbl)
                else:
                    continue

                frame = shot_frames[idx]
                first = max(0, frame - round(fps * 0.6))
                stop = min(num_frames, frame + round(fps * 0.6) + 1)
                if idx > 0:
                    first = max(first, (shot_frames[idx - 1] + frame) // 2 + 1)
                if idx + 1 < len(shots):
                    stop = min(stop, (frame + shot_frames[idx + 1]) // 2 + 1)
                if stop - first < 8 or not first <= frame < stop:
                    continue

                clip_id = f"snp-{meta['video']}-e{idx:02d}"
                # Skip strokes already in rubric-v3
                v3_prefix = f"{meta['video']}__e{idx:02d}"
                if any(eid.endswith(v3_prefix) or v3_prefix in eid for eid in existing_ids):
                    continue

                dest.append({
                    "clip_id": clip_id,
                    "group": group,
                    "base_video": base,
                    "snp_split": snp_split,
                    "hf_video_path": rally["inputs"][0]["path"],
                    "stroke_id": clip_id,
                    "camera": "broadcast",
                    "stroke_type": stype,
                    "hitter_side": "near",
                    "source_outcome": source_outcome,
                    "bucket": bucket,
                    "outcome_tag": outcome,
                    "contact_frame": frame - first,
                    "start_frame": first,
                    "stop_frame": stop,
                    "fps": fps,
                })
    return train_pool, test_pool


def sample_balanced(pool, max_err_per_match, max_in_per_match, seed, only_f3_err_matches=False):
    rng = random.Random(seed)
    by_match = defaultdict(lambda: {"err": [], "in": []})
    for row in pool:
        by_match[row["base_video"]][row["bucket"]].append(row)

    selected = []
    for base in sorted(by_match):
        errs = by_match[base]["err"]
        ins = by_match[base]["in"]
        if only_f3_err_matches and not any(r["outcome_tag"].startswith(("forced", "unforced")) for r in errs):
            continue
        # Sample within an outcome tag while preserving priority between tags.
        priority = {"forced-err": 0, "unforced-err": 1, "snp_no_bounce_err": 2}
        errors = sorted(errs, key=lambda row: (priority.get(row["outcome_tag"], 3), row["clip_id"]))
        if max_err_per_match is not None and len(errors) > max_err_per_match:
            rng.shuffle(errors)
            errors.sort(key=lambda row: priority.get(row["outcome_tag"], 3))
            errors = sorted(errors[:max_err_per_match], key=lambda row: row["clip_id"])
        rng.shuffle(ins)
        # Encourage stroke type variety
        by_type = defaultdict(list)
        for r in ins:
            by_type[r["stroke_type"]].append(r)
        picked_in = []
        types = sorted(by_type)
        while len(picked_in) < max_in_per_match and any(by_type.values()):
            for t in types:
                if by_type[t] and len(picked_in) < max_in_per_match:
                    picked_in.append(by_type[t].pop())
        selected.extend(errors)
        selected.extend(picked_in)
    return selected


def download_rally(hf_path):
    return hf_hub_download(SNP_REPO, hf_path, revision=SNP_REVISION, repo_type="dataset")


def cut_clip(source_path, start_frame, stop_frame, target_path):
    cap = cv2.VideoCapture(str(source_path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if stop_frame > total:
            raise ValueError(f"stop {stop_frame} > total {total}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ok, first = cap.read()
        if not ok:
            raise ValueError("decode failed")
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(str(target_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        try:
            if not writer.isOpened():
                raise ValueError("VideoWriter open failed")
            writer.write(first)
            for _ in range(start_frame + 1, stop_frame):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("early EOF")
                writer.write(frame)
        finally:
            writer.release()
    finally:
        cap.release()


def build_contact_sheets(rows, clip_root, sheet_dir, prefix, per_sheet=24):
    sheet_dir.mkdir(parents=True, exist_ok=True)
    strips = []
    for row in rows:
        cap = cv2.VideoCapture(str(clip_root / row["path"]))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if len(frames) < 5:
            continue
        cf = min(len(frames) - 1, max(0, row["contact_frame"]))
        idxs = [
            0,
            cf // 2,
            cf,
            min(len(frames) - 1, (cf + len(frames)) // 2),
            len(frames) - 1,
        ]
        strip = cv2.hconcat([cv2.resize(frames[i], (192, 108)) for i in idxs])
        tag = f"{row['clip_id'][:38]} | {row['stroke_type']} | {row['outcome_tag']}"
        cv2.putText(strip, tag, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        strips.append(strip)
    paths = []
    for idx in range(0, len(strips), per_sheet):
        chunk = strips[idx:idx + per_sheet]
        out_path = sheet_dir / f"{prefix}_{idx // per_sheet:02d}.jpg"
        cv2.imwrite(str(out_path), cv2.vconcat(chunk))
        paths.append(str(out_path))
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f3set-dir", type=Path, default=Path("data/f3set-tennis"))
    parser.add_argument("--v3-train", type=Path, default=Path("data/rubric-v3/train.jsonl"))
    parser.add_argument("--v3-test", type=Path, default=Path("data/rubric-v3/independent-test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/rubric-v4"))
    parser.add_argument("--sheets", type=Path, default=Path("runs/rubric-v4/review_sheets"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    existing = {c.clip_id for c in read_manifest(args.v3_train)} | {c.clip_id for c in read_manifest(args.v3_test)}
    train_pool, test_pool = collect_candidates(args.f3set_dir, existing)

    train_sel = sample_balanced(train_pool, max_err_per_match=None, max_in_per_match=19, seed=args.seed)
    test_sel = sample_balanced(test_pool, max_err_per_match=12, max_in_per_match=12, seed=args.seed + 1, only_f3_err_matches=True)

    print(f"Selected train={len(train_sel)} (err={sum(r['bucket']=='err' for r in train_sel)}, in={sum(r['bucket']=='in' for r in train_sel)})")
    print(f"Selected test={len(test_sel)} (err={sum(r['bucket']=='err' for r in test_sel)}, in={sum(r['bucket']=='in' for r in test_sel)})")

    needed_paths = sorted({r["hf_video_path"] for r in train_sel + test_sel})
    print(f"Downloading {len(needed_paths)} unique SNP rally MP4s...", flush=True)
    local_map = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(download_rally, p): p for p in needed_paths}
        for done, fut in enumerate(as_completed(futures), 1):
            p = futures[fut]
            local_map[p] = fut.result()
            if done % 100 == 0 or done == len(needed_paths):
                print(f"  downloaded {done}/{len(needed_paths)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for split_name, sel in (("train", train_sel), ("test", test_sel)):
        manifest_rows = []
        failures = []
        for row in sel:
            rel = Path("clips") / split_name / f"{row['clip_id']}.mp4"
            target = args.output / rel
            try:
                if not target.exists():
                    atomic_write(target, lambda tmp: cut_clip(local_map[row["hf_video_path"]], row["start_frame"], row["stop_frame"], tmp))
                manifest_rows.append({
                    "clip_id": row["clip_id"],
                    "path": rel.as_posix(),
                    "group": row["group"],
                    "stroke_id": row["stroke_id"],
                    "camera": row["camera"],
                    "stroke_type": row["stroke_type"],
                    "hitter_side": row["hitter_side"],
                    "contact_frame": row["contact_frame"],
                    "source_outcome": row["source_outcome"],
                    "outcome_tag": row["outcome_tag"],
                    "bucket": row["bucket"],
                    "label": None,
                })
            except Exception as err:
                failures.append({"clip_id": row["clip_id"], "error": str(err)})
        manifest_path = args.output / f"{split_name}_snp.jsonl"
        # Save clean manifest rows (without extra keys not expected by read_manifest, though read_manifest ignores extra keys)
        clean_keys = ("clip_id", "path", "group", "stroke_id", "camera", "stroke_type", "hitter_side", "contact_frame", "source_outcome", "label")
        atomic_write(manifest_path, lambda tmp: tmp.write_text(
            "".join(json.dumps({k: r[k] for k in clean_keys}) + "\n" for r in manifest_rows), encoding="utf-8"
        ))
        err_sheets = build_contact_sheets([r for r in manifest_rows if r["bucket"] == "err"], args.output, args.sheets, f"{split_name}_err")
        in_sheets = build_contact_sheets([r for r in manifest_rows if r["bucket"] == "in"], args.output, args.sheets, f"{split_name}_in")
        results[split_name] = {
            "prepared": len(manifest_rows),
            "failures": len(failures),
            "err_count": sum(r["bucket"] == "err" for r in manifest_rows),
            "in_count": sum(r["bucket"] == "in" for r in manifest_rows),
            "err_sheets": err_sheets,
            "in_sheets": in_sheets,
            "metadata": manifest_rows,
        }
    write_json(args.sheets.parent / "prep_summary.json", results)
    print("Done! Train prepared:", results["train"]["prepared"], "Test prepared:", results["test"]["prepared"])


if __name__ == "__main__":
    main()
