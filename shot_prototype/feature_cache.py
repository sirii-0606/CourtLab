"""Store raw fused features by video bytes and extractor configuration."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .artifacts import atomic_write, write_json
from .dataset import assert_held_out, clip_reference
from .extractor import ExtractionError


def feature_cache_path(extractor, video_digest, directory, *, version=None, settings=None):
    identity = json.dumps({
        "video": video_digest, "backend": extractor.name,
        "version": extractor.version if version is None else version,
        "settings": extractor.settings if settings is None else settings,
    }, sort_keys=True).encode("utf-8")
    return Path(directory) / (sha256(identity).hexdigest() + ".npz")


def load_cached_features(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            vector = data["features"]
        if vector.ndim == 1 and vector.size and np.isfinite(vector).all():
            return vector
    except (OSError, ValueError, KeyError, BadZipFile, EOFError):
        pass
    return None


def cached_features(extractor, path, video_digest, directory=None):
    target = feature_cache_path(extractor, video_digest, directory) if directory is not None else None
    if target is not None:
        vector = load_cached_features(target)
        if vector is not None:
            return vector
    prior = None
    if target is not None and extractor.name == "real" and extractor.settings.get("tracking") == "stroke":
        prior = load_cached_features(feature_cache_path(
            extractor, video_digest, directory, version=4, settings={**extractor.settings, "tracking": "motion"}
        ))
    vector = extractor.extract(path).fused() if prior is None else extractor.extract_with_prior(path, prior)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ExtractionError("The backend did not produce a finite feature vector")
    if target is not None:
        atomic_write(target, lambda temporary: np.savez_compressed(temporary, features=vector))
    return vector


def cache_manifest_features(extractor, clips, held_out, directory, output):
    references = [clip_reference(clip) for clip in clips]
    assert_held_out((clip_reference(clip) for clip in held_out), references)
    results = []
    for clip, reference in zip(clips, references, strict=True):
        try:
            if reference["sha256"] is None:
                raise ExtractionError("Cannot read input file")
            vector = cached_features(extractor, clip.path, reference["sha256"], directory)
            results.append({"clip_id": clip.clip_id, "status": "ok", "dimensions": int(vector.size)})
        except (ExtractionError, OSError) as error:
            results.append({"clip_id": clip.clip_id, "status": "extraction_failure", "error": str(error)})
    summary = {"clips": len(results), "cached": sum(row["status"] == "ok" for row in results)}
    write_json(output, {"summary": summary, "backend": extractor.name, "version": extractor.version,
                        "settings": extractor.settings, "clips": results})
    return {**summary, "report": str(output)}
