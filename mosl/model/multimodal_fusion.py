"""Multimodal fusion module for the SLT pipeline.

Fuses skeleton and RGB sequence encodings into a single context representation
that is then projected into the LLM embedding space.

Fusion strategy — cross-modal attention:
    1. Skeleton sequence (B, T, d_model) acts as the primary query stream.
    2. RGB sequence (B, T, d_model) acts as key/value for cross-attention.
    3. A gating mechanism controls how much visual information is injected.
    4. The fused sequence is mean-pooled → (B, d_model).
    5. A final projection maps to the LLM hidden size.

When RGB frames are unavailable (skeleton-only mode), the module falls back
to using only the skeleton representation, making RGB optional at inference.

This design preserves the existing multimodal philosophy of the project while
adding the minimum necessary components for translation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mosl.model.positional import SinusoidalPositionalEncoding


@dataclass
class FusionConfig:
    d_model: int = 512          # shared encoder dimension
    llm_hidden_size: int = 2048  # target LLM embedding dim (overridden per model)
    nhead: int = 8
    d_ff: int = 2048
    n_fusion_layers: int = 2
    dropout: float = 0.1
    max_seq_len: int = 256
    # Number of soft visual tokens to prepend to the LLM context
    n_visual_tokens: int = 32


class CrossModalAttentionLayer(nn.Module):
    """Single cross-modal attention layer: skeleton queries RGB keys/values."""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        # Learnable gate: scalar per position controlling RGB injection
        self.gate = nn.Linear(d_model * 2, d_model)

    def forward(
        self,
        skel: torch.Tensor,          # (B, T, d)  skeleton features
        rgb: torch.Tensor,           # (B, T, d)  visual features
        skel_mask: torch.Tensor,     # (B, T) bool — True = real
        rgb_mask: torch.Tensor,      # (B, T) bool
    ) -> torch.Tensor:
        # Self-attention on skeleton
        residual = skel
        skel = self.norm1(skel)
        skel_sa, _ = self.self_attn(skel, skel, skel, key_padding_mask=~skel_mask)
        skel = residual + self.drop(skel_sa)

        # Cross-attention: skeleton queries RGB
        residual = skel
        skel_n = self.norm2(skel)
        cross_out, _ = self.cross_attn(
            skel_n, rgb, rgb,
            key_padding_mask=~rgb_mask,
        )
        # Gated fusion: learn how much visual info to inject
        gate = torch.sigmoid(self.gate(torch.cat([skel_n, cross_out], dim=-1)))
        skel = residual + self.drop(gate * cross_out)

        # Feed-forward
        residual = skel
        skel = residual + self.drop(self.ff(self.norm3(skel)))
        return skel


class MultimodalFusion(nn.Module):
    """Fuse skeleton + RGB sequences and project to LLM embedding space.

    Inputs:
        skel_seq  (B, T, d_model)  — from SkeletonEncoder.encode_sequence()
        rgb_seq   (B, T, d_model)  — from RGBEncoder.encode_sequence()  [optional]
        skel_mask (B, T) bool
        rgb_mask  (B, T) bool

    Output:
        visual_tokens  (B, n_visual_tokens, llm_hidden_size)
            — soft visual prefix tokens ready to prepend to LLM input embeddings
    """

    def __init__(self, cfg: FusionConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.fusion_layers = nn.ModuleList([
            CrossModalAttentionLayer(cfg.d_model, cfg.nhead, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_fusion_layers)
        ])

        # Skeleton-only path (when RGB unavailable)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.skel_only_enc = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_fusion_layers)

        self.norm = nn.LayerNorm(cfg.d_model)

        # Compress variable-length fused sequence → n_visual_tokens fixed tokens
        # via learned query vectors (perceiver-style resampler)
        self.query_tokens = nn.Parameter(
            torch.randn(1, cfg.n_visual_tokens, cfg.d_model) * 0.02
        )
        self.resampler_attn = nn.MultiheadAttention(
            cfg.d_model, cfg.nhead, dropout=cfg.dropout, batch_first=True
        )
        self.resampler_norm = nn.LayerNorm(cfg.d_model)

        # Final projection to LLM hidden size
        self.proj = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.llm_hidden_size),
            nn.GELU(),
            nn.Linear(cfg.llm_hidden_size, cfg.llm_hidden_size),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        skel_seq: torch.Tensor,          # (B, T, d_model)
        skel_mask: torch.Tensor,         # (B, T) bool
        rgb_seq: torch.Tensor | None = None,   # (B, T, d_model) or None
        rgb_mask: torch.Tensor | None = None,  # (B, T) bool or None
    ) -> torch.Tensor:
        """Returns visual_tokens (B, n_visual_tokens, llm_hidden_size)."""
        B = skel_seq.size(0)

        if rgb_seq is not None and rgb_mask is not None:
            # Full multimodal path
            fused = skel_seq
            for layer in self.fusion_layers:
                fused = layer(fused, rgb_seq, skel_mask, rgb_mask)
        else:
            # Skeleton-only fallback
            fused = self.skel_only_enc(skel_seq, src_key_padding_mask=~skel_mask)

        fused = self.norm(fused)

        # Perceiver resampler: n_visual_tokens learned queries attend to fused seq
        queries = self.query_tokens.expand(B, -1, -1)   # (B, n_visual_tokens, d)
        resampled, _ = self.resampler_attn(
            queries, fused, fused,
            key_padding_mask=~skel_mask,
        )
        resampled = self.resampler_norm(resampled)       # (B, n_visual_tokens, d)

        # Project to LLM embedding space
        visual_tokens = self.proj(resampled)             # (B, n_visual_tokens, llm_hidden_size)
        return visual_tokens
