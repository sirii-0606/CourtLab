"""Fit a fixed-size pilot from distinct reviewed strokes and a reusable raw feature cache."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from itertools import chain
import json
import os
from pathlib import Path
from random import Random

import cv2
import torch

from shot_prototype.artifacts import LABELS, atomic_write, read_manifest, reviewed_manifest, write_json
from shot_prototype.dataset import assert_held_out, check_training, clip_reference, distinct_stroke_count
from shot_prototype.extractor import ExtractionError, make_extractor
from shot_prototype.feature_cache import cached_features, feature_cache_path, load_cached_features
from shot_prototype.space import fit_space, save_space


def order_candidates(clips, references, cached, seed):
    shuffled = list(clips)
    Random(seed).shuffle(shuffled)
    seen_strokes, seen_videos = set(), set()
    negatives, positives = [], defaultdict(deque)
    for clip in sorted(shuffled, key=lambda row: (row.label != "not_good", row.clip_id not in cached)):
        stroke = ("stroke", clip.stroke_id) if clip.stroke_id else ("clip", clip.clip_id)
        digest = references[clip.clip_id]["sha256"]
        if stroke in seen_strokes or digest in seen_videos:
            continue
        seen_strokes.add(stroke)
        seen_videos.add(digest)
        if clip.label == "not_good":
            negatives.append(clip)
        else:
            positives[clip.group].append(clip)

    queues = [positives[group] for group in sorted(positives)]
    coverage = [queue.popleft() for queue in queues]
    yield from chain(negatives, coverage)
    for prefer_cached in (True, False):
        available = deque(queue for queue in queues if queue and (queue[0].clip_id in cached) == prefer_cached)
        while available:
            queue = available.popleft()
            yield queue.popleft()
            if queue and (queue[0].clip_id in cached) == prefer_cached:
                available.append(queue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--prefer", type=Path, help="Try the strokes from an earlier pilot first")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--selected-manifest", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 4 or args.bundle.exists():
        parser.error("Choose at least four training strokes and a new bundle path")

    clips = reviewed_manifest(args.manifest, args.reviews)
    held_out = read_manifest(args.held_out)
    reserved = [clip_reference(clip) for clip in clips]
    assert_held_out((clip_reference(clip) for clip in held_out), reserved)
    readiness = check_training(reserved, k=3, min_training_clips=args.count)
    if not readiness["training_ready"]:
        raise ValueError(". ".join(readiness["blockers"]))
    references = {row["clip_id"]: row for row in reserved if row["label"] in LABELS and row["sha256"]}
    eligible = [clip for clip in clips if clip.clip_id in references]
    preferred = []
    if args.prefer:
        by_id = {clip.clip_id: clip for clip in eligible}
        earlier = read_manifest(args.prefer)
        if len(earlier) != args.count or distinct_stroke_count([clip_reference(c) for c in earlier]) != args.count:
            raise ValueError("The preferred pilot must contain exactly the requested number of distinct strokes")
        for clip in earlier:
            current = by_id.get(clip.clip_id)
            if current is None or current.path.resolve() != clip.path.resolve() or current.label != clip.label:
                raise ValueError(f"Preferred clip {clip.clip_id!r} does not match the reviewed training pool")
            preferred.append(current)
    settings = {"dino_size": "vitb16", "dino_device": "cuda", "samples": 17}
    extractor = make_extractor("real", settings)
    cached = {clip_id for clip_id, row in references.items()
              if load_cached_features(feature_cache_path(extractor, row["sha256"], args.feature_cache)) is not None}

    selected, failures = [], []
    tried = set()
    reused = 0
    stage_file = args.output / "selection-progress.json"

    def try_clip(clip):
        nonlocal reused
        tried.add(clip.clip_id)
        try:
            cached_features(extractor, clip.path, references[clip.clip_id]["sha256"], args.feature_cache)
        except (ExtractionError, OSError, cv2.error) as error:
            failures.append({"clip_id": clip.clip_id, "label": clip.label, "group": clip.group,
                             "error": str(error)})
        else:
            selected.append(clip)
            reused += clip.clip_id in cached
        write_json(stage_file, {"selected": [row.clip_id for row in selected], "reused": reused,
                                "labels": dict(Counter(row.label for row in selected)), "failures": failures})

    if preferred:
        for clip in preferred:
            try_clip(clip)
        missing = Counter(row["label"] for row in failures)
        affected_groups = {(row["label"], row["group"]) for row in failures}
        preferred_ids = {clip.clip_id for clip in preferred}
        strokes = {clip.stroke_id for clip in selected if clip.stroke_id}
        candidates = [clip for clip in order_candidates(eligible, references, cached, seed=42)
                      if clip.clip_id not in preferred_ids and clip.stroke_id not in strokes]
        for clip in sorted(candidates, key=lambda c: (c.label, c.group) not in affected_groups):
            if missing[clip.label] and len(selected) < args.count:
                before = len(selected)
                try_clip(clip)
                missing[clip.label] -= len(selected) - before
        for clip in candidates:
            if len(selected) == args.count:
                break
            if clip.clip_id not in tried:
                try_clip(clip)
    else:
        for clip in order_candidates(eligible, references, cached, seed=42):
            try_clip(clip)
            if len(selected) == args.count:
                break
    del extractor
    torch.cuda.empty_cache()
    if len(selected) != args.count:
        raise ValueError(f"Found {len(selected)} usable strokes after extraction. Requested {args.count}.")

    rows = [{**asdict(clip), "path": os.path.relpath(clip.path, args.selected_manifest.parent)} for clip in selected]
    manifest = "".join(json.dumps(row) + "\n" for row in rows)
    atomic_write(args.selected_manifest, lambda temp: temp.write_text(manifest, encoding="utf-8"))
    state = fit_space(read_manifest(args.selected_manifest), "real", k=3, epochs=24, seed=42, held_out=held_out,
                      extractor_settings=settings, feature_cache=args.feature_cache, head_device="cuda",
                      min_training_clips=args.count)
    save_space(args.bundle, state)
    write_json(args.output / "training-result.json", {
        "training_count": len(state["references"]), "selected_epochs": state["selected_epochs"],
        "labels": dict(Counter(clip.label for clip in selected)), "groups": len({clip.group for clip in selected}),
        "stroke_types": dict(Counter(clip.stroke_type or "unknown" for clip in selected)),
        "head_device": state["head_device"], "reused": reused, "candidate_failures": failures,
        "preferred_reused": len({clip.clip_id for clip in selected} & {clip.clip_id for clip in preferred}),
        "projection_validation": state["projection_validation"], "ood_threshold": state["ood_threshold"],
        "bundle": str(args.bundle), "manifest": str(args.selected_manifest),
    })


if __name__ == "__main__":
    main()
