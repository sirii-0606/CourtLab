"""Run the frozen scorer and save the contact mesh from the same inference pass."""

import argparse
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import torch

from shot_prototype.artifacts import atomic_write, digest_file, reviewed_manifest, write_json
from shot_prototype.dataset import assert_held_out, clip_reference
from shot_prototype.pilot import save_image
from shot_prototype.real import mesh_frame
from shot_prototype.space import ShotSpacePlacer, evaluate


def plot_held_out(placer, rows, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    markers = {"GOOD_SHOT": ("o", "#18685f", "Predicted good"),
               "NOT_GOOD_SHOT": ("^", "#bc4b28", "Predicted not good"),
               "OUT_OF_DISTRIBUTION": ("x", "#63458a", "OOD")}
    points = placer.state["umap"].embedding_
    labels = np.array([row["label"] for row in placer.state["references"]])
    indexed = list(enumerate(rows))
    figure, axes = plt.subplots(1, 3, figsize=(14, 5.1), sharex=True, sharey=True, layout="constrained")
    negative_points = []
    try:
        for panel, (label, title) in zip(axes, (("good", "Reviewed good"), ("not_good", "Reviewed not good"),
                                                   (None, "Ungraded")), strict=True):
            panel.scatter(*points[labels == "good"].T, s=9, color="#a5c5be", alpha=.45)
            panel.scatter(*points[labels == "not_good"].T, s=14, color="#dfb8a3", alpha=.7, marker="s")
            subset = [(index, row) for index, row in indexed
                      if (row["label"] if row["label"] in ("good", "not_good") else None) == label]
            failed = sum(row["status"] != "ok" for _, row in subset)
            for index, row in subset:
                if row["status"] != "ok":
                    continue
                marker, color, _ = markers[row["region"]]
                xy = row["umap_coordinates"]
                panel.scatter(*xy, s=34, marker=marker, color=color, alpha=.88, zorder=3)
                if label == "not_good":
                    negative_points.append((index, xy))
            panel.set(title=f"{title} ({len(subset) - failed}/{len(subset)} placed)", xlabel="UMAP 1")
        axes[0].set_ylabel("UMAP 2")
        handles = [Line2D([], [], marker=marker, linestyle="none", color=color, label=title)
                   for marker, color, title in markers.values()]
        handles.extend([Line2D([], [], marker="o", linestyle="none", color="#a5c5be", label="Training good"),
                        Line2D([], [], marker="s", linestyle="none", color="#dfb8a3", label="Training not good")])
        figure.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
        figure.canvas.draw()
        panel = axes[1]
        used = []
        for index, xy in negative_points:
            x, y = panel.transData.transform(xy) * 72 / figure.dpi
            align = "right" if xy[0] > np.mean(panel.get_xlim()) else "left"
            for offset in (4, -9, 15, -20, 26, -31, 37):
                if not any(abs(x - last_x) < 25 and abs(y + offset - last_y) < 10 for last_x, last_y in used):
                    break
            used.append((x, y + offset))
            panel.annotate(str(index), xy, xytext=((-8 if align == "right" else 8), offset),
                           textcoords="offset points", fontsize=8, ha=align)
        atomic_write(path, lambda temporary: figure.savefig(temporary, dpi=150))
    finally:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    clips = reviewed_manifest(args.manifest, args.reviews)
    placer = ShotSpacePlacer(args.bundle)
    if placer.state["backend"] != "real":
        parser.error("A real-video bundle is required for a SAM 3D pose audit")
    assert_held_out((clip_reference(clip) for clip in clips), placer.state["reserved"])
    args.output.mkdir(parents=True, exist_ok=True)
    observe = placer.extractor.analyze
    diagnostics = {}
    index = 0

    def start_clip(position):
        nonlocal index
        index = position

    def analyze_and_save(path):
        clip = clips[index]
        analysis = observe(path)
        contact = analysis.phases[2]
        frame = mesh_frame(analysis.samples[contact].frame, analysis.poses[contact], placer.extractor.sam.faces)
        limit = max(frame.shape[:2])
        if limit > 640:
            scale = 640 / limit
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        save_image(args.output / "pose" / f"{index:06}.jpg", frame)
        diagnostics[clip.clip_id] = {"mesh_index": index, "expected_hitter_side": clip.hitter_side,
                                     **analysis.diagnostics(clip.contact_frame)}
        write_json(args.output / "pose" / "diagnostics.json", diagnostics)
        return analysis

    placer.extractor.analyze = analyze_and_save
    with (args.output / "evaluation.log").open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
        # Initialize before loading high-resolution frames into host memory.
        _ = placer.extractor.detector, placer.extractor.sam
        report = evaluate(placer, clips, args.output, before_clip=start_clip)
    plot_held_out(placer, report["clips"], args.output / "held-out-embeddings.png")
    write_json(args.output / "run.json", {
        "bundle_sha256": digest_file(args.bundle), "manifest_sha256": digest_file(args.manifest),
        "reviews_sha256": digest_file(args.reviews) if args.reviews else None, "gpu": torch.cuda.get_device_name(),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "summary": report["summary"],
    })
    print(report["summary"], flush=True)


if __name__ == "__main__":
    main()
