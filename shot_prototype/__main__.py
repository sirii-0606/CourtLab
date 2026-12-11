"""Command-line entry points for the tennis shot prototype."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from .annotator import annotate
from .artifacts import LABELS, atomic_write, read_manifest, reviewed_manifest, write_json
from .dataset import assert_held_out, check_training, clip_reference, distinct_stroke_count
from .extractor import ExtractionError, make_extractor


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m shot_prototype")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-nkust")
    prepare.add_argument("--archive", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--per-category", type=int, help="Stage this many paired strokes per category for review")
    broadcast = commands.add_parser("prepare-f3set")
    broadcast.add_argument("--annotations", type=Path, required=True)
    broadcast.add_argument("--videos", type=Path, required=True)
    broadcast.add_argument("--output", type=Path, required=True)
    broadcast.add_argument("--before", type=float, default=0.6)
    broadcast.add_argument("--after", type=float, default=0.5)
    broadcast.add_argument("--max-per-match", type=int, help="Prepare a small review batch from each match")
    for command in ("extract", "cache-features", "annotate", "check-data", "train", "evaluate", "place", "promote",
                    "inspect", "audit-pose"):
        sub = commands.add_parser(command)
        if command in ("cache-features", "annotate", "train", "evaluate", "check-data", "audit-pose"):
            sub.add_argument("--manifest", type=Path, required=True)
        if command in ("extract", "place", "promote", "inspect"):
            sub.add_argument("video", type=Path)
        if command in ("train", "evaluate", "place", "promote"):
            sub.add_argument("--bundle", type=Path, required=True)
        if command in ("extract", "cache-features", "annotate", "evaluate", "place", "inspect", "audit-pose"):
            sub.add_argument("--output", type=Path, required=True)
        if command in ("extract", "cache-features", "train", "annotate"):
            sub.add_argument("--backend", default="mock", choices=("mock", "real"),
                             required=command != "annotate")
        if command in ("extract", "cache-features", "train", "annotate", "inspect"):
            sub.add_argument("--dino-size", default="vitb16", choices=("vitb16", "vitl16"))
        if command in ("extract", "cache-features", "train"):
            sub.add_argument("--dino-device", default="auto", choices=("auto", "cuda", "cpu"))
        if command in ("extract", "cache-features", "train", "annotate", "inspect", "audit-pose"):
            sub.add_argument("--samples", type=int, default=17)
        if command == "inspect":
            sub.add_argument("--detector-only", action="store_true")
            sub.add_argument("--contact-frame", type=int, help="Known zero-based contact frame for audit")
        if command == "place":
            sub.add_argument("--hitter-roi", nargs=4, type=float, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                             help="Optional normalized region containing the hitter throughout the clip")
        if command == "annotate":
            focus = sub.add_mutually_exclusive_group()
            focus.add_argument("--group", help="Resume review within one manifest group")
            focus.add_argument("--revisit", action="append", metavar="CLIP_ID",
                               help="Reopen this clip for corrections. Repeat to revisit several clips")
        if command in ("train", "check-data", "evaluate"):
            sub.add_argument("--reviews", type=Path)
        if command in ("train", "cache-features", "check-data"):
            sub.add_argument("--held-out", type=Path)
        if command in ("train", "check-data"):
            sub.add_argument("--k", type=int, default=3)
            sub.add_argument("--min-training-clips", type=int, default=0,
                             help="Require this many distinct usable labeled strokes")
        if command == "check-data":
            sub.add_argument("--held-out-reviews", type=Path)
        if command in ("train", "cache-features"):
            sub.add_argument("--feature-cache", type=Path, required=command == "cache-features")
        if command == "train":
            sub.add_argument("--head-device", default="auto", choices=("auto", "cuda", "cpu"))
            sub.add_argument("--epochs", type=int, default=24)
            sub.add_argument("--seed", type=int, default=42)
        if command == "promote":
            sub.add_argument("--clip-id", required=True)
            sub.add_argument("--verified-label", choices=LABELS, required=True)
    return parser


def run(args):
    settings = None
    if hasattr(args, "samples"):
        settings = {"dino_size": getattr(args, "dino_size", "vitb16"), "samples": args.samples,
                    "dino_device": getattr(args, "dino_device", "cpu")}
    if args.command == "audit-pose":
        from .pilot import audit_pose_manifest

        return audit_pose_manifest(make_extractor("real", settings), read_manifest(args.manifest), args.output)
    if args.command == "prepare-nkust":
        from .nkust import prepare_nkust

        return prepare_nkust(args.archive, args.output, args.per_category)
    if args.command == "prepare-f3set":
        from .f3set import prepare_f3set

        return prepare_f3set(args.annotations, args.videos, args.output, args.before, args.after, args.max_per_match)
    if args.command == "check-data":
        references = [clip_reference(clip) for clip in reviewed_manifest(args.manifest, args.reviews)]
        summary = {"training": check_training(references, args.k, args.min_training_clips)}
        if args.held_out_reviews and not args.held_out:
            raise ValueError("--held-out-reviews requires --held-out")
        if args.held_out:
            held_out = reviewed_manifest(args.held_out, args.held_out_reviews)
            held_refs = [clip_reference(clip) for clip in held_out]
            assert_held_out(held_refs, references)
            summary["held_out"] = {
                "clips": len(held_refs),
                "readable_labeled": sum(row["label"] in LABELS and bool(row["sha256"]) for row in held_refs),
                "unreadable": [row["clip_id"] for row in held_refs if not row["sha256"]],
            }
        return summary
    if args.command == "inspect":
        from .pilot import inspect_video

        if args.contact_frame is not None and (args.contact_frame < 0 or args.detector_only):
            raise ValueError("--contact-frame requires a nonnegative frame number and a full inspection")
        return inspect_video(make_extractor("real", settings), args.video, args.output,
                             args.detector_only, args.contact_frame)
    if args.command == "extract":
        features = make_extractor(args.backend, settings).extract(args.video)
        # File handle lets NumPy honor any explicit output filename.
        def save(path):
            with path.open("wb") as target:
                np.savez(target, body=features.body, spatial=features.spatial, semantic=features.semantic)
        atomic_write(args.output, save)
        return {"features": str(args.output)}
    if args.command == "cache-features":
        from .feature_cache import cache_manifest_features

        held_out = read_manifest(args.held_out) if args.held_out else ()
        return cache_manifest_features(make_extractor(args.backend, settings), read_manifest(args.manifest),
                                       held_out, args.feature_cache, args.output)
    if args.command == "annotate":
        clips = read_manifest(args.manifest)
        if args.group:
            clips = [clip for clip in clips if clip.group == args.group]
            if not clips:
                raise ValueError(f"Review group {args.group!r} is absent from {args.manifest}")
        if args.revisit:
            selected = set(args.revisit)
            unknown = selected - {clip.clip_id for clip in clips}
            if unknown:
                raise ValueError(f"Review clip {min(unknown)!r} is absent from {args.manifest}")
            clips = [clip for clip in clips if clip.clip_id in selected]
        extractor = make_extractor(args.backend, settings) if args.backend == "real" else None
        reviews = annotate(clips, args.output, extractor, revisit=bool(args.revisit))
        return {"reviewed": len(reviews), "output": str(args.output)}

    from .space import ShotSpacePlacer, evaluate, fit_space, save_space

    if args.command == "train":
        clips = reviewed_manifest(args.manifest, args.reviews)
        held_out = read_manifest(args.held_out) if args.held_out else ()
        state = fit_space(clips, args.backend, args.k, args.epochs, args.seed, held_out, settings, args.feature_cache,
                          args.head_device, args.min_training_clips)
        save_space(args.bundle, state)
        return {"training_count": len(state["references"]),
                "distinct_training_strokes": distinct_stroke_count(state["references"]),
                "selected_epochs": state["selected_epochs"],
                "head_device": state["head_device"], "extraction_failures": state["extraction_failures"],
                "bundle": str(args.bundle)}

    placer = ShotSpacePlacer(args.bundle)
    if args.command == "evaluate":
        return evaluate(placer, reviewed_manifest(args.manifest, args.reviews), args.output)["summary"]
    if args.command == "promote":
        placer.promote(args.video, args.clip_id, args.verified_label)
        return {"promoted": args.clip_id, "gallery": str(placer.promotion_path)}

    args.output.mkdir(parents=True, exist_ok=True)
    try:
        result = placer.score(args.video, args.output / "placement.png", include_promoted=True,
                              hitter_roi=args.hitter_roi)
    except (ExtractionError, OSError, cv2.error) as error:
        result = {"status": "extraction_failure", "error": str(error)}
    write_json(args.output / "placement.json", result)
    return {key: value for key, value in result.items() if key != "embedding"}


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            result = run(args)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
