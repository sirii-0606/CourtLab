"""Train, persist, and query the frozen reference space."""

from collections import defaultdict
from errno import EACCES, EAGAIN
import json
import os
from pathlib import Path
from struct import Struct

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score, brier_score_loss
import torch

from .artifacts import LABELS, atomic_write, digest_file, write_json
from .dataset import assert_held_out, check_training, clip_reference, distinct_stroke_count, groups_for
from .extractor import ExtractionError, make_extractor
from .feature_cache import cached_features
from .model import (EMBEDDING_DIM, centroid_margin, centroids, fit_calibrated_model,
                    project, training_ood_threshold)


def reference_embeddings(state):
    count = len(state["references"])
    if state["format"] == 1:
        # Existing bundles contain a serialized Faiss IndexFlatIP: a fixed
        # little-endian header followed by an array of float32 components.
        encoded = state["index"].tobytes()
        header = Struct("<4siqqq?iQ")
        if len(encoded) >= header.size:
            kind, dimension, rows, _, _, trained, metric, size = header.unpack_from(encoded)
            if (kind, dimension, rows, trained, metric, size) == (
                b"IxFI", EMBEDDING_DIM, count, True, 0, count * EMBEDDING_DIM
            ) and len(encoded) == header.size + size * 4:
                return np.frombuffer(encoded, dtype="<f4", offset=header.size).reshape(count, dimension)
        raise ValueError("Invalid legacy IndexFlatIP reference data")
    matrix = np.asarray(state["reference_embeddings"], dtype=np.float32)
    if matrix.shape != (count, EMBEDDING_DIM) or not np.isfinite(matrix).all():
        raise ValueError("Invalid training reference embeddings")
    return matrix


def fit_space(clips, backend, k, epochs, seed, held_out=(), extractor_settings=None, feature_cache=None,
              head_device="cpu", min_training_clips=0):
    if k < 1 or epochs < 1:
        raise ValueError("k and epochs must be positive")
    clips = tuple(clips)
    reserved = [clip_reference(clip) for clip in clips]
    assert_held_out((clip_reference(clip) for clip in held_out), reserved)
    readiness = check_training(reserved, k, min_training_clips)
    if not readiness["training_ready"]:
        raise ValueError(". ".join(readiness["blockers"]))
    extractor = make_extractor(backend, extractor_settings)
    settings, extractor_version = extractor.settings, extractor.version
    if head_device == "auto":
        # The small projection head is usually faster on CPU for tiny review batches.
        head_device = "cuda" if readiness["usable_labeled"] >= 128 and torch.cuda.is_available() else "cpu"
    if head_device not in ("cpu", "cuda") or (head_device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose CPU or configure a CUDA-enabled PyTorch runtime for training")
    groups = groups_for(reserved)
    references, rows, failures, extracted_groups = [], [], [], []
    for clip, reference, group in zip(clips, reserved, groups, strict=True):
        if clip.label not in LABELS:
            continue
        try:
            digest = reference["sha256"]
            if digest is None:
                raise ExtractionError("Cannot read input file")
            features = cached_features(extractor, clip.path, digest, feature_cache)
        except (ExtractionError, OSError, cv2.error) as error:
            failures.append({"clip_id": clip.clip_id, "error": str(error)})
            continue
        references.append(reference)
        rows.append(features)
        extracted_groups.append(group)
    del extractor
    if head_device == "cuda":
        torch.cuda.empty_cache()
    if len(rows) < max(4, k + 1) or {row["label"] for row in references} != set(LABELS):
        raise ValueError("Supply both labels and at least max(4, k + 1) usable training clips")
    unique_strokes = distinct_stroke_count(references)
    if unique_strokes < min_training_clips:
        raise ValueError(f"Need at least {min_training_clips} distinct usable training strokes after feature "
                         f"extraction; extracted {unique_strokes} with {len(failures)} failures")
    features = np.stack(rows)
    labels = np.array([LABELS.index(row["label"]) for row in references])
    torch.set_num_threads(1)
    pipeline, calibrator, selected, validation = fit_calibrated_model(
        features, labels, extracted_groups, epochs, seed, head_device, k=k,
        protect_good=backend == "real" and extractor_version >= 5,
    )
    embeddings = np.ascontiguousarray(project(pipeline, features), dtype=np.float32)
    from umap import UMAP

    mapper = UMAP(n_components=2, n_neighbors=min(15, len(rows) - 1), metric="cosine",
                  random_state=seed, transform_seed=seed, init="random", n_jobs=1).fit(embeddings)
    return {
        "format": 2, "backend": backend, "extractor_version": extractor_version,
        "extractor_settings": settings, "head_device": head_device,
        "pipeline": pipeline, "calibrator": calibrator, "selected_epochs": selected["epochs"],
        "not_good_probability_threshold": selected.get("not_good_probability_threshold", .5),
        "projection_validation": {"selected": selected, "candidates": validation},
        "centroids": centroids(embeddings, labels), "reference_embeddings": embeddings,
        "k": k, "ood_threshold": training_ood_threshold(embeddings, k), "umap": mapper,
        "references": references, "reserved": reserved, "extraction_failures": failures, "seed": seed,
    }


def save_space(path, state):
    # A new filename gives each trained model its own promotion gallery.
    if Path(path).exists():
        raise ValueError("Bundle already exists. Choose a new output filename.")
    atomic_write(path, lambda temporary: joblib.dump(state, temporary, compress=3))


class ShotSpacePlacer:
    def __init__(self, path):
        self.path = Path(path)
        self.state = joblib.load(self.path)
        settings = dict(self.state.get("extractor_settings", {}))
        if self.state["backend"] == "real" and self.state["extractor_version"] == 3:
            settings["tracking"] = "legacy"
        if self.state["backend"] == "real" and self.state["extractor_version"] == 5:
            settings["tracking"] = "stroke_v5"
        self.extractor = make_extractor(self.state["backend"], settings)
        if self.state["format"] not in (1, 2) or self.extractor.version != self.state["extractor_version"]:
            raise ValueError("Incompatible training bundle or extractor version")
        self.reference_embeddings = reference_embeddings(self.state)
        self.promotion_path = self.path.with_suffix(self.path.suffix + ".promoted.json")

    def embedding(self, path, hitter_roi=None):
        if hitter_roi is not None and self.state["backend"] != "real":
            raise ValueError("A hitter region requires a real-video bundle")
        features = self.extractor.extract(path) if hitter_roi is None else self.extractor.extract(path, hitter_roi)
        features = features.fused()[None, :]
        return project(self.state["pipeline"], features)

    def promotions(self):
        if not self.promotion_path.exists():
            return []
        data = json.loads(self.promotion_path.read_text(encoding="utf-8"))
        if data["bundle_sha256"] != digest_file(self.path):
            raise ValueError("Promoted gallery belongs to a different training bundle")
        return data["clips"]

    def promote(self, path, clip_id, label):
        # The operating system releases the lock when the handle closes, even
        # if the worker exits before it can update the promotion gallery.
        with self.promotion_path.with_suffix(".lock").open("a+b") as handle:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno not in (EACCES, EAGAIN):
                    raise
                raise RuntimeError("Another gallery promotion is in progress") from error
            self._promote(path, clip_id, label)

    def _promote(self, path, clip_id, label):
        current = self.promotions()
        digest = digest_file(path)
        if any(row["clip_id"] == clip_id or row["sha256"] == digest
               for row in self.state["reserved"] + current):
            raise ValueError("Clip ID or video already exists in the gallery")
        current.append({"clip_id": clip_id, "sha256": digest, "label": label, "path": str(Path(path).resolve()),
                        "embedding": self.embedding(path)[0].tolist()})
        write_json(self.promotion_path, {"bundle_sha256": digest_file(self.path), "clips": current})

    def score(self, path, plot_path, include_promoted=False, hitter_roi=None):
        vector = self.embedding(path, hitter_roi)
        base = self.state["references"]
        base_similarities = self.reference_embeddings @ vector[0]
        neighbors = self._retrieve(vector, base_similarities, path, include_promoted)
        kth = np.partition(base_similarities, -self.state["k"])[-self.state["k"]]
        distance = float(np.clip(1 - kth, 0, 2))
        threshold = self.state["ood_threshold"]
        centers = self.state["centroids"]
        cosines = (vector @ centers.T)[0].clip(-1, 1)
        probabilities = self.state["calibrator"].predict_proba(centroid_margin(vector, centers))[0]
        class_threshold = self.state.get("not_good_probability_threshold", .5)
        region = "NOT_GOOD_SHOT" if probabilities[0] >= class_threshold else "GOOD_SHOT"
        if distance > threshold:
            region = "OUT_OF_DISTRIBUTION"
        coordinates = self.state["umap"].transform(vector)[0]
        self._plot(plot_path, coordinates, region)
        return {
            "status": "ok", "region": region, "embedding": vector[0].tolist(),
            "class_probabilities": dict(zip(LABELS, probabilities.tolist(), strict=True)),
            "not_good_probability_threshold": class_threshold,
            "centroid_cosine_similarities": dict(zip(LABELS, cosines.tolist(), strict=True)),
            "ood_distance": distance, "ood_threshold": threshold, "ood_k": self.state["k"],
            "neighbors": [
                {"clip_id": row["clip_id"], "path": row["path"], "label": row["label"],
                 "cosine": float(np.clip(score, -1, 1)),
                 "source": "training" if index < len(base) else "promoted"}
                for index, row, score in neighbors
            ],
            "umap_coordinates": coordinates.tolist(), "plot": str(plot_path),
            **({"hitter_roi": list(hitter_roi)} if hitter_roi is not None else {}),
        }

    def _retrieve(self, vector, similarities, path, include_promoted):
        base = self.state["references"]
        promoted = self.promotions() if include_promoted else []
        if promoted:
            promoted_matrix = np.asarray([row["embedding"] for row in promoted], dtype=np.float32)
            similarities = np.concatenate((similarities, promoted_matrix @ vector[0]))
        rows = base + promoted
        digest = digest_file(path) if include_promoted else None
        ranked = np.argsort(-similarities, kind="stable")
        return [(index, rows[index], similarities[index]) for index in ranked
                if digest is None or rows[index]["sha256"] != digest][:5]

    def _plot(self, path, coordinates, region):
        figure, axes = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
        try:
            points = self.state["umap"].embedding_
            labels = np.array([row["label"] for row in self.state["references"]])
            for label, color in zip(LABELS, ("#b75221", "#207c73"), strict=True):
                axes.scatter(*points[labels == label].T, s=24, alpha=0.65, color=color, label=label)
            axes.scatter(*coordinates, marker="*", s=200, color="#191d2a", label="Query")
            axes.set(xlabel="UMAP 1", ylabel="UMAP 2", title=region)
            axes.legend()
            atomic_write(path, lambda temporary: figure.savefig(temporary, dpi=130))
        finally:
            plt.close(figure)


def summarize(results):
    accepted = [row for row in results if row["status"] == "ok"]
    classified = [row for row in accepted if row["region"] != "OUT_OF_DISTRIBUTION"]
    labeled = [row for row in accepted if row["label"] in LABELS]
    scored = [row for row in classified if row["label"] in LABELS]
    truth = [row["label"] == "good" for row in scored]
    regions = ("GOOD_SHOT", "NOT_GOOD_SHOT", "OUT_OF_DISTRIBUTION")
    by_label = {}
    for label in LABELS:
        rows = [row for row in results if row["label"] == label]
        counts = {region: sum(row.get("region") == region for row in rows) for region in regions}
        counts["extraction_failure"] = sum(row["status"] != "ok" for row in rows)
        counts["recall_including_rejected"] = counts[label.upper() + "_SHOT"] / len(rows) if rows else None
        by_label[label] = counts
    return {
        "count": len(results),
        "extraction_failures": len(results) - len(accepted),
        "coverage": len(classified) / len(results) if results else None,
        "ood_rejection_rate": (len(accepted) - len(classified)) / len(accepted) if accepted else None,
        "labeled_count": len(labeled),
        "class_counts": {label: sum(row.get("label") == label for row in results) for label in LABELS},
        "by_label": by_label,
        "balanced_accuracy": float(balanced_accuracy_score(
            truth, [row["region"] == "GOOD_SHOT" for row in scored]
        )) if len(set(truth)) == 2 else None,
        "brier_score": float(brier_score_loss(
            [int(row["label"] == "good") for row in labeled],
            [row["class_probabilities"]["good"] for row in labeled],
        )) if labeled else None,
    }


def evaluate(placer, clips, directory, *, before_clip=None):
    clips = tuple(clips)
    assert_held_out((clip_reference(clip) for clip in clips), placer.state["reserved"])
    directory = Path(directory)
    results = []
    by_camera, by_stroke, by_group = defaultdict(list), defaultdict(list), defaultdict(list)
    for index, clip in enumerate(clips):
        write_json(directory / "progress.json", {"completed": index, "total": len(clips),
                                                  "current_clip": clip.clip_id, "status": "running"})
        if before_clip is not None:
            before_clip(index)
        try:
            if not clip.path.is_file():
                raise ExtractionError("Video file does not exist")
            result = placer.score(clip.path, directory / "plots" / f"{index:06}.png")
        except (ExtractionError, OSError, cv2.error) as error:
            result = {"status": "extraction_failure", "error": str(error)}
        result.update(clip_id=clip.clip_id, label=clip.label, camera=clip.camera, stroke_type=clip.stroke_type,
                      group=clip.group)
        results.append(result)
        by_camera[clip.camera or "unknown"].append(result)
        by_stroke[clip.stroke_type or "unknown"].append(result)
        by_group[clip.group].append(result)
    report = {
        "summary": summarize(results), "by_camera": {key: summarize(rows) for key, rows in by_camera.items()},
        "by_stroke": {key: summarize(rows) for key, rows in by_stroke.items()},
        "by_group": {key: summarize(rows) for key, rows in by_group.items()}, "clips": results,
    }
    write_json(directory / "evaluation.json", report)
    write_json(directory / "progress.json", {"completed": len(clips), "total": len(clips), "status": "complete"})
    return report
