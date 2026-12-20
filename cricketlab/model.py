"""Mask-aware multimodal fusion, strictly causal temporal encoders, and multi-task cricket heads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .schemas import CONTACT_CLASSES, OUTCOME_CLASSES, SHOT_TYPES, TECHNIQUE_ATTRIBUTES


EMBEDDING_DIM = 128
DYNAMICS_AUX_DIM = 8


@dataclass
class ModalityScalerState:
    """Training-only per-modality mean and std fitted strictly on mask > 0 timesteps."""

    means: dict[str, np.ndarray]
    stds: dict[str, np.ndarray]
    dims: dict[str, int]

    @classmethod
    def fit(
        cls,
        sequences: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
        active_modalities: tuple[str, ...],
    ) -> "ModalityScalerState":
        means: dict[str, np.ndarray] = {}
        stds: dict[str, np.ndarray] = {}
        dims: dict[str, int] = {}
        for name in active_modalities:
            valid_rows = []
            dim = None
            for mods, masks in sequences:
                if name not in mods:
                    continue
                arr = mods[name]
                dim = int(arr.shape[-1])
                keep = masks[name] > 0
                if keep.any():
                    valid_rows.append(arr[keep])
            if dim is None:
                raise ValueError(f"Active modality {name!r} missing from training sequences")
            dims[name] = dim
            if valid_rows:
                stacked = np.concatenate(valid_rows, axis=0).astype(np.float64)
                mean = stacked.mean(axis=0).astype(np.float32)
                std = stacked.std(axis=0).astype(np.float32)
                std = np.where(std < 1e-5, 1.0, std).astype(np.float32)
            else:
                mean = np.zeros(dim, dtype=np.float32)
                std = np.ones(dim, dtype=np.float32)
            means[name] = mean
            stds[name] = std
        return cls(means=means, stds=stds, dims=dims)

    def transform(
        self,
        mods: dict[str, np.ndarray],
        masks: dict[str, np.ndarray],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        out_mods: dict[str, np.ndarray] = {}
        out_masks: dict[str, np.ndarray] = {}
        num_steps = next(iter(mods.values())).shape[0]
        for name, dim in self.dims.items():
            if name not in mods:
                out_mods[name] = np.zeros((num_steps, dim), dtype=np.float32)
                out_masks[name] = np.zeros((num_steps,), dtype=np.float32)
                continue
            arr = mods[name].astype(np.float32)
            mask = masks[name].astype(np.float32)
            scaled = (arr - self.means[name]) / self.stds[name]
            scaled = np.where((mask > 0)[:, None], scaled, 0.0).astype(np.float32)
            scaled = np.clip(scaled, -10.0, 10.0)
            out_mods[name] = scaled
            out_masks[name] = mask
        return out_mods, out_masks


def hierarchical_probs(logits: torch.Tensor) -> torch.Tensor:
    """Logits represent good and acceptable conditional on non-good, respectively."""
    good, conditional = logits.sigmoid().unbind(-1)
    return torch.stack(((1 - good) * (1 - conditional), (1 - good) * conditional, good), -1)


def hierarchical_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Joint negative log likelihood. Only non-good shots supervise the second branch."""
    valid = targets >= 0
    if not valid.any():
        return logits[valid].sum()
    x, y = logits[valid], targets[valid]
    loss = F.binary_cross_entropy_with_logits(x[:, 0], (y == 2).float(), reduction="sum")
    lower = y < 2
    loss = loss + F.binary_cross_entropy_with_logits(x[lower, 1], y[lower].float(), reduction="sum")
    return loss / len(y)


def coral_logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    """Convert 2 ordinal cumulative logits [P(y>=1), P(y>=2)] to 3-class probs [poor, acceptable, good]."""
    cum = torch.sigmoid(logits)
    p_ge1 = cum[..., 0]
    p_ge2 = torch.minimum(p_ge1, cum[..., 1])
    p0 = torch.clamp(1.0 - p_ge1, 1e-6, 1.0)
    p1 = torch.clamp(p_ge1 - p_ge2, 1e-6, 1.0)
    p2 = torch.clamp(p_ge2, 1e-6, 1.0)
    probs = torch.stack([p0, p1, p2], dim=-1)
    return probs / probs.sum(dim=-1, keepdim=True)


def coral_ordinal_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked CORAL ordinal binary cross-entropy loss for levels {0, 1, 2}."""
    if not mask.any():
        return logits.sum() * 0.0
    valid_logits = logits[mask]
    valid_targets = targets[mask]
    levels = torch.stack([(valid_targets >= 1).float(), (valid_targets >= 2).float()], dim=-1)
    return F.binary_cross_entropy_with_logits(valid_logits, levels)


class ModalityProjector(nn.Module):
    """Projects one modality stream plus its explicit quality mask into shared dimension D."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D_in), mask: (B, T)
        mask_col = mask.unsqueeze(-1)
        out = self.proj(torch.cat([x, mask_col], dim=-1))
        return out * (mask_col > 0).float()


class MaskAwareFusion(nn.Module):
    """Combines modality embeddings via mask-aware learned gating or concatenation."""

    def __init__(
        self,
        modality_dims: dict[str, int],
        hidden_dim: int,
        mode: str = "gated",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if mode not in ("gated", "concat"):
            raise ValueError(f"Unsupported fusion mode {mode!r}; expected 'gated' or 'concat'")
        self.modality_names = tuple(modality_dims.keys())
        self.mode = mode
        self.projectors = nn.ModuleDict(
            {name: ModalityProjector(dim, hidden_dim, dropout=dropout) for name, dim in modality_dims.items()}
        )
        if mode == "gated":
            self.gate_scorers = nn.ModuleDict(
                {name: nn.Linear(hidden_dim + 1, 1) for name in self.modality_names}
            )
            self.post = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU())
        else:
            self.post = nn.Sequential(
                nn.Linear(hidden_dim * len(self.modality_names), hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

    def forward(
        self,
        modalities: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        projected = [self.projectors[name](modalities[name], masks[name]) for name in self.modality_names]
        if self.mode == "concat":
            fused = self.post(torch.cat(projected, dim=-1))
            weights = {name: masks[name] for name in self.modality_names}
            return fused, weights

        stacked = torch.stack(projected, dim=2)  # (B, T, M, H)
        gate_logits = []
        valid_flags = []
        for idx, name in enumerate(self.modality_names):
            m = masks[name].unsqueeze(-1)  # (B, T, 1)
            logit = self.gate_scorers[name](torch.cat([projected[idx], m], dim=-1)).squeeze(-1)
            gate_logits.append(logit)
            valid_flags.append(masks[name] > 0)

        logits_tensor = torch.stack(gate_logits, dim=2)  # (B, T, M)
        valid_tensor = torch.stack(valid_flags, dim=2)   # (B, T, M)
        any_valid = valid_tensor.any(dim=2, keepdim=True)
        masked_logits = logits_tensor.masked_fill(~valid_tensor, -1e9)
        alphas = torch.softmax(masked_logits, dim=2)
        alphas = torch.where(any_valid, alphas, torch.zeros_like(alphas))
        fused = (stacked * alphas.unsqueeze(-1)).sum(dim=2)
        fused = self.post(fused)
        weight_map = {name: alphas[:, :, idx] for idx, name in enumerate(self.modality_names)}
        return fused, weight_map


class CausalConvBlock(nn.Module):
    """Strictly causal 1D residual dilated convolution (left-side padding only)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        residual = x
        h = x.transpose(1, 2)
        h = self.conv1(F.pad(h, (self.pad, 0))).transpose(1, 2)
        h = self.drop(F.gelu(self.norm1(h)))
        h = h.transpose(1, 2)
        h = self.conv2(F.pad(h, (self.pad, 0))).transpose(1, 2)
        h = self.drop(F.gelu(self.norm2(h)))
        return residual + h


class CausalTCNEncoder(nn.Module):
    """Primary causal temporal encoder with dilated left-only convolutions."""

    def __init__(self, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                CausalConvBlock(hidden_dim, kernel_size=3, dilation=1, dropout=dropout),
                CausalConvBlock(hidden_dim, kernel_size=3, dilation=2, dropout=dropout),
                CausalConvBlock(hidden_dim, kernel_size=3, dilation=4, dropout=dropout),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for block in self.blocks:
            h = block(h)
        return h


class PooledMLPBaseline(nn.Module):
    """Non-temporal baseline using only per-step features (for Baseline 1 comparison)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalGRUEncoder(nn.Module):
    """Unidirectional (strictly causal) GRU temporal encoder."""

    def __init__(self, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout, bidirectional=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return out


class CausalTransformerEncoder(nn.Module):
    """Causal Transformer encoder with strict upper-triangular future attention mask."""

    def __init__(self, hidden_dim: int, dropout: float = 0.15, nhead: int = 4) -> None:
        super().__init__()
        heads = nhead if hidden_dim % nhead == 0 else 2
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        causal_mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        return self.encoder(x, mask=causal_mask)


class CricketMultiTaskNet(nn.Module):
    """Strictly causal multimodal pre-contact cricket batting predictor.

    Outputs at every timestep t depend ONLY on observations <= t:
    - technique_logits: (B, T, 2) cumulative ordinal or conditional hierarchical logits per bundle
    - attribute_logits: dict[attr, (B, T, 2)] ordinal CORAL logits for coach rubric attributes
    - contact_logits: (B, T, 4) logits for [miss, edge, miscued, clean]
    - shot_type_logits: (B, T, 7) logits for 6 shot types + other
    - outcome_logits: optional (B, T, 6) logits for [wicket, dot, 1_3, four, six, other_unknown]
    - embedding: (B, T, 128) L2-normalized auxiliary embedding for OOD & comparable action retrieval
    """

    def __init__(
        self,
        modality_dims: dict[str, int],
        *,
        hidden_dim: int = 96,
        embedding_dim: int = EMBEDDING_DIM,
        temporal_encoder: str = "tcn",
        fusion_mode: str = "gated",
        dropout: float = 0.15,
        enable_outcome_head: bool = False,
        enable_dynamics_aux_head: bool = False,
    ) -> None:
        super().__init__()
        self.modality_dims = dict(modality_dims)
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.temporal_encoder_name = temporal_encoder
        self.fusion_mode = fusion_mode
        self.enable_outcome_head = enable_outcome_head
        self.enable_dynamics_aux_head = enable_dynamics_aux_head

        self.fusion = MaskAwareFusion(modality_dims, hidden_dim, mode=fusion_mode, dropout=dropout)

        encoders = {
            "pooled_mlp": PooledMLPBaseline,
            "tcn": CausalTCNEncoder,
            "gru": CausalGRUEncoder,
            "transformer": CausalTransformerEncoder,
        }
        if temporal_encoder not in encoders:
            raise ValueError(f"Unsupported temporal_encoder {temporal_encoder!r}; expected {tuple(encoders)}")
        self.temporal = encoders[temporal_encoder](hidden_dim, dropout=dropout)

        self.shared_norm = nn.LayerNorm(hidden_dim)
        self.technique_head = nn.Linear(hidden_dim, 2)  # Ordinal CORAL for 3 classes (0, 1, 2)
        self.attribute_heads = nn.ModuleDict({name: nn.Linear(hidden_dim, 2) for name in TECHNIQUE_ATTRIBUTES})
        self.contact_head = nn.Linear(hidden_dim, len(CONTACT_CLASSES))
        self.shot_type_head = nn.Linear(hidden_dim, len(SHOT_TYPES))
        self.outcome_head = nn.Linear(hidden_dim, len(OUTCOME_CLASSES)) if enable_outcome_head else None
        self.dynamics_aux_head = nn.Linear(hidden_dim, DYNAMICS_AUX_DIM) if enable_dynamics_aux_head else None
        self.embedding_head = nn.Sequential(
            nn.Linear(hidden_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(
        self,
        modalities: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor] | None]:
        fused, modality_weights = self.fusion(modalities, masks)
        encoded = self.shared_norm(self.temporal(fused))
        embedding = F.normalize(self.embedding_head(encoded), dim=-1)
        return {
            "representation": encoded,
            "modality_weights": modality_weights,
            "embedding": embedding,
            "technique_logits": self.technique_head(encoded),
            "attribute_logits": {name: head(encoded) for name, head in self.attribute_heads.items()},
            "contact_logits": self.contact_head(encoded),
            "shot_type_logits": self.shot_type_head(encoded),
            "outcome_logits": self.outcome_head(encoded) if self.outcome_head is not None else None,
            "dynamics_aux_pred": self.dynamics_aux_head(encoded) if self.dynamics_aux_head is not None else None,
        }


def supervised_contrastive_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.12) -> torch.Tensor:
    """Auxiliary SupCon loss on valid labeled samples for OOD / comparable action space."""
    if len(labels) < 2:
        return embeddings.sum() * 0.0
    diag = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = (labels[:, None] == labels[None, :]) & ~diag
    has_pos = positives.any(dim=1)
    if not has_pos.any():
        return embeddings.sum() * 0.0
    logits = (embeddings @ embeddings.T) / temperature
    log_probs = logits - logits.masked_fill(diag, -1e9).logsumexp(dim=1, keepdim=True)
    per_row = -(log_probs.masked_fill(~positives, 0.0).sum(dim=1) / positives.sum(dim=1).clamp(min=1))
    return per_row[has_pos].mean()
