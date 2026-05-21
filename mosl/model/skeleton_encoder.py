"""Skeleton encoder for the SLT pipeline.

Encodes OpenPose keypoint sequences (B, T, 150) into a fixed-size context
vector (B, d_model) suitable for projection into an LLM embedding space.

Architecture:
    per-frame linear projection  →  sinusoidal PE  →  N-layer Transformer Enc
    →  mean-pool over real frames  →  (B, d_model)

The 150-dim input is the same COORDS_PER_FRAME layout used by the existing
MoSLSkelsDataset: 50 joints × (x, y, z).  The time marker (dim 151) is
optionally concatenated to preserve temporal information from the .skels format.

This module is intentionally self-contained so it can be imported by both the
original SignLLM pipeline and the new SLT pipeline without circular deps.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from mosl.model.positional import SinusoidalPositionalEncoding

# Matches COORDS_PER_FRAME in mosl/data/dataset.py and mosl/model/signllm.py
COORDS_PER_FRAME = 150


@dataclass
class SkeletonEncoderConfig:
    pose_dim: int = COORDS_PER_FRAME   # 150 coords per frame
    use_time_marker: bool = True        # append the time scalar → input dim = 151
    d_model: int = 512
    nhead: int = 8
    d_ff: int = 2048
    n_layers: int = 4
    dropout: float = 0.1
    max_seq_len: int = 256             # observed max T = 236 (docs/STATS.md)


class SkeletonEncoder(nn.Module):
    """Temporal Transformer encoder over OpenPose keypoint sequences.

    Input:
        pose   (B, T, 150)  — per-frame joint coordinates
        time   (B, T)       — normalised frame-time markers ∈ (0, 1]
        mask   (B, T) bool  — True for real frames, False for padding

    Output:
        (B, d_model)  — mean-pooled sequence representation
    """

    def __init__(self, cfg: SkeletonEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.pose_dim + (1 if cfg.use_time_marker else 0)

        self.input_proj = nn.Linear(in_dim, cfg.d_model)
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, max_len=cfg.max_seq_len)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,   # pre-norm for training stability with LoRA
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.input_proj.weight, std=0.02)
        nn.init.zeros_(self.input_proj.bias)

    def forward(
        self,
        pose: torch.Tensor,   # (B, T, 150)
        time: torch.Tensor,   # (B, T)
        mask: torch.Tensor,   # (B, T) bool — True = real frame
    ) -> torch.Tensor:
        """Returns (B, d_model) mean-pooled skeleton representation."""
        if self.cfg.use_time_marker:
            x = torch.cat([pose, time.unsqueeze(-1)], dim=-1)  # (B, T, 151)
        else:
            x = pose

        x = self.input_proj(x) * (self.cfg.d_model ** 0.5)    # scale as Vaswani §3.4
        x = self.pos_enc(x)

        # PyTorch convention: src_key_padding_mask True = ignore (padding)
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = self.norm(x)

        # Mean-pool over real frames only
        mask_f = mask.unsqueeze(-1).to(x.dtype)                # (B, T, 1)
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return pooled                                           # (B, d_model)

    def encode_sequence(
        self,
        pose: torch.Tensor,
        time: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return full sequence encoding (B, T, d_model) — used by fusion module."""
        if self.cfg.use_time_marker:
            x = torch.cat([pose, time.unsqueeze(-1)], dim=-1)
        else:
            x = pose

        x = self.input_proj(x) * (self.cfg.d_model ** 0.5)
        x = self.pos_enc(x)
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        return x                                               # (B, T, d_model)
