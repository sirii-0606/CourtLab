"""Optional frozen DINOv3 visual feature extractor (explicitly ablatable)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np


DINO_MODELS = {
    "vitb16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", "5931719e67bbdb9737e363e781fb0c67687896bc"),
    "vitl16": ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
}

MOCK_DINO_DIM = 24


def crop_region(frame: np.ndarray, box_xyxy: np.ndarray | None) -> tuple[np.ndarray, list[int]]:
    h, w = frame.shape[:2]
    if box_xyxy is None:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), [0, 0, w, h]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    margin = 0.18 * max(x2 - x1, y2 - y1)
    left = max(0, int(np.floor(x1 - margin)))
    top = max(0, int(np.floor(y1 - margin)))
    right = min(w, int(np.ceil(x2 + margin)))
    bottom = min(h, int(np.ceil(y2 + margin)))
    if left >= right or top >= bottom:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), [0, 0, w, h]
    return cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB), [left, top, right, bottom]


@dataclass
class VisualEmbedding:
    vector: np.ndarray          # 1D fused spatial (2x2) + semantic CLS vector
    cls_vector: np.ndarray      # 1D semantic vector for temporal cosine similarity
    patch_norms: np.ndarray     # 2D grid (H_p, W_p) for Explainability Studio heatmap
    pooled_2x2: np.ndarray      # (2, 2) quadrant norms
    crop_bbox_xyxy: list[int]
    layer: int


class MockVisualEncoder:
    """Deterministic single-frame visual feature extractor for DINOv3 ablation tests."""

    feature_dim = MOCK_DINO_DIM

    def encode(self, frame: np.ndarray, box_xyxy: np.ndarray | None) -> VisualEmbedding:
        rgb, crop_box = crop_region(frame, box_xyxy)
        resized = cv2.resize(rgb, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        # 8x8 patch grid (2x2 pixels per patch)
        grid = resized.reshape(8, 2, 8, 2, 3).mean(axis=(1, 3))
        patch_norms = np.linalg.norm(grid, axis=-1).astype(np.float32)
        spatial_2x2 = grid.reshape(2, 4, 2, 4, 3).mean(axis=(1, 3))  # (2, 2, 3)
        pooled_2x2 = np.linalg.norm(spatial_2x2, axis=-1).astype(np.float32)
        cls_mean = resized.mean(axis=(0, 1))
        cls_std = resized.std(axis=(0, 1))
        grad_x = np.abs(np.diff(resized, axis=1)).mean(axis=(0, 1))
        grad_y = np.abs(np.diff(resized, axis=0)).mean(axis=(0, 1))
        cls_vec = np.concatenate([cls_mean, cls_std, grad_x, grad_y]).astype(np.float32)  # 12 dims
        vec = np.concatenate([spatial_2x2.ravel(), cls_vec]).astype(np.float32)  # 24 dims
        return VisualEmbedding(
            vector=vec,
            cls_vector=cls_vec,
            patch_norms=patch_norms,
            pooled_2x2=pooled_2x2,
            crop_bbox_xyxy=crop_box,
            layer=6,
        )


class DinoV3Adapter:
    """Frozen Meta DINOv3 visual backbone (keep only when player-held-out ablation justifies it)."""

    def __init__(self, dino_size: str = "vitb16", dino_device: str = "auto") -> None:
        if dino_size not in DINO_MODELS:
            raise ValueError(f"Unsupported DINOv3 size {dino_size!r}; expected {tuple(DINO_MODELS)}")
        if dino_device not in ("auto", "cuda", "cpu"):
            raise ValueError("dino_device must be auto, cuda, or cpu")
        self.dino_size = dino_size
        self.dino_device = dino_device

    @cached_property
    def _runtime(self):
        import torch
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError
        from transformers import AutoImageProcessor, AutoModel

        repo, revision = DINO_MODELS[self.dino_size]
        try:
            directory = Path(
                snapshot_download(
                    repo_id=repo,
                    revision=revision,
                    allow_patterns=["config.json", "preprocessor_config.json", "*.safetensors"],
                )
            )
        except (HfHubHTTPError, OSError) as error:
            raise ValueError(
                f"Cannot fetch {repo}. Request access and authenticate with `hf auth login`."
            ) from error

        processor = AutoImageProcessor.from_pretrained(directory)
        model = AutoModel.from_pretrained(directory).eval().requires_grad_(False)
        if self.dino_device == "cuda" and not torch.cuda.is_available():
            raise ValueError("DINOv3 configured for CUDA but CUDA is unavailable")
        if self.dino_device != "cpu" and torch.cuda.is_available():
            try:
                model.to("cuda")
            except torch.cuda.OutOfMemoryError:
                if self.dino_device == "cuda":
                    raise
                model.to("cpu")
                torch.cuda.empty_cache()
        return processor, model

    def encode(self, frame: np.ndarray, box_xyxy: np.ndarray | None) -> VisualEmbedding:
        import torch

        processor, model = self._runtime
        rgb, crop_box = crop_region(frame, box_xyxy)
        device = next(model.parameters()).device
        inputs = processor(images=[rgb], return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs, output_hidden_states=True)
            middle_layer = int(model.config.num_hidden_layers // 2)
            patch_size = int(model.config.patch_size)
            reg_count = int(model.config.num_register_tokens)
            h_p, w_p = (side // patch_size for side in inputs["pixel_values"].shape[-2:])
            patches = outputs.hidden_states[middle_layer][:, 1 + reg_count :]
            grid = patches.transpose(1, 2).reshape(1, -1, h_p, w_p).float()
            spatial = torch.nn.functional.adaptive_avg_pool2d(grid, (2, 2)).permute(0, 2, 3, 1)[0]
            semantic = outputs.last_hidden_state[0, 0].float()
            patch_norms = torch.linalg.vector_norm(grid[0], dim=0).cpu().numpy().astype(np.float32)
            spatial_np = spatial.cpu().numpy().astype(np.float32)
            semantic_np = semantic.cpu().numpy().astype(np.float32)

        pooled_2x2 = np.linalg.norm(spatial_np, axis=-1).astype(np.float32)
        # Compact deterministic projection to keep sequence tensor size practical while retaining mid + CLS signal
        vec = np.concatenate([spatial_np.ravel(), semantic_np]).astype(np.float32)
        return VisualEmbedding(
            vector=vec,
            cls_vector=semantic_np,
            patch_norms=patch_norms,
            pooled_2x2=pooled_2x2,
            crop_bbox_xyxy=crop_box,
            layer=middle_layer,
        )
