"""Lightweight RGB frame encoder for the SLT pipeline.

Encodes a sequence of RGB frames (B, T, C, H, W) into per-frame visual
embeddings (B, T, d_model) using a frozen EfficientNet-B0 backbone followed
by a trainable temporal projection.

Design choices:
  - EfficientNet-B0 (5.3 M params) is lightweight enough for limited GPU
    environments and produces 1280-dim features from the global average pool.
  - The backbone is frozen by default; only the projection layers are trained.
    This keeps GPU memory usage low and avoids overfitting on the small MoSL
    dataset.
  - Frames are processed in a flattened batch (B*T, C, H, W) then reshaped,
    so the temporal dimension is handled outside the CNN.
  - A temporal Transformer (2 layers) refines the per-frame features to
    capture motion context before pooling.

If torchvision is unavailable, the encoder falls back to a simple linear
projection of flattened pixel patches (for unit-testing without GPU).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from mosl.model.positional import SinusoidalPositionalEncoding

try:
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    _HAS_TORCHVISION = True
except ImportError:
    _HAS_TORCHVISION = False


@dataclass
class RGBEncoderConfig:
    d_model: int = 512
    backbone_out_dim: int = 1280       # EfficientNet-B0 global pool output
    freeze_backbone: bool = True
    temporal_layers: int = 2
    nhead: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 256
    img_size: int = 224                # standard ImageNet input size


class RGBEncoder(nn.Module):
    """Visual encoder: EfficientNet-B0 backbone + temporal Transformer.

    Input:
        frames  (B, T, 3, H, W)  — normalised RGB frames
        mask    (B, T) bool       — True for real frames

    Output:
        (B, d_model)  — mean-pooled visual representation
    """

    def __init__(self, cfg: RGBEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        if _HAS_TORCHVISION:
            backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            # Keep features + avgpool, drop the classifier head
            self.backbone = nn.Sequential(backbone.features, backbone.avgpool)
            if cfg.freeze_backbone:
                for p in self.backbone.parameters():
                    p.requires_grad_(False)
            backbone_dim = cfg.backbone_out_dim
        else:
            # Fallback: treat each frame as a flat vector (for testing only)
            self.backbone = None
            backbone_dim = 3 * cfg.img_size * cfg.img_size

        self.frame_proj = nn.Linear(backbone_dim, cfg.d_model)
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, max_len=cfg.max_seq_len)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_enc = nn.TransformerEncoder(enc_layer, num_layers=cfg.temporal_layers)
        self.norm = nn.LayerNorm(cfg.d_model)

        nn.init.normal_(self.frame_proj.weight, std=0.02)
        nn.init.zeros_(self.frame_proj.bias)

    def _extract_frame_features(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (B, T, 3, H, W) → (B, T, backbone_dim)."""
        B, T, C, H, W = frames.shape
        flat = frames.view(B * T, C, H, W)

        if self.backbone is not None:
            with torch.set_grad_enabled(not self.cfg.freeze_backbone):
                feat = self.backbone(flat)          # (B*T, backbone_dim, 1, 1)
            feat = feat.flatten(1)                  # (B*T, backbone_dim)
        else:
            feat = flat.flatten(1)                  # (B*T, C*H*W)

        return feat.view(B, T, -1)                  # (B, T, backbone_dim)

    def forward(
        self,
        frames: torch.Tensor,   # (B, T, 3, H, W)
        mask: torch.Tensor,     # (B, T) bool
    ) -> torch.Tensor:
        """Returns (B, d_model) mean-pooled visual representation."""
        feat = self._extract_frame_features(frames)         # (B, T, backbone_dim)
        x = self.frame_proj(feat) * (self.cfg.d_model ** 0.5)
        x = self.pos_enc(x)
        x = self.temporal_enc(x, src_key_padding_mask=~mask)
        x = self.norm(x)

        mask_f = mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return pooled                                        # (B, d_model)

    def encode_sequence(
        self,
        frames: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return full sequence encoding (B, T, d_model)."""
        feat = self._extract_frame_features(frames)
        x = self.frame_proj(feat) * (self.cfg.d_model ** 0.5)
        x = self.pos_enc(x)
        x = self.temporal_enc(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        return x
