"""Per-video feature extraction shared by training, evaluation, and placement."""

from dataclasses import dataclass

import cv2
import numpy as np


PHASES = ("preparation", "load", "contact", "follow_through")


class ExtractionError(ValueError):
    """The clip could not yield an embedding input."""


@dataclass(frozen=True)
class ShotFeatures:
    # Rows follow PHASES in each feature stream.
    body: np.ndarray
    spatial: np.ndarray
    semantic: np.ndarray

    def fused(self):
        return np.concatenate([self.body.ravel(), self.spatial.ravel(), self.semantic.ravel()])


class MockExtractor:
    name = "mock"
    version = 1
    settings = {}

    def extract(self, path):
        capture = cv2.VideoCapture(str(path))
        frames = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(cv2.resize(frame, (12, 12), interpolation=cv2.INTER_AREA))
        finally:
            capture.release()
        if len(frames) < len(PHASES):
            raise ExtractionError("At least four decodable video frames are required")

        # Mock phases stand in for event-aligned samples from the real backend.
        pixels = np.asarray([frames[i] for i in np.linspace(0, len(frames) - 1, 4, dtype=int)])
        pixels = pixels.astype(np.float32) / 255
        semantic = pixels.mean(axis=(1, 2))
        spatial = pixels.reshape(4, 3, 4, 3, 4, 3).mean(axis=(2, 4))
        body = np.column_stack([
            pixels[:, :6].mean(axis=(1, 2, 3)),
            pixels[:, 6:].mean(axis=(1, 2, 3)),
            pixels.std(axis=(1, 2, 3)),
        ])
        return ShotFeatures(body, spatial, semantic)


def make_extractor(backend, settings=None):
    if backend == "mock":
        return MockExtractor()
    if backend == "real":
        from .real import RealExtractor

        return RealExtractor(**(settings or {}))
    raise ValueError(f"Unsupported extraction backend {backend!r}")
