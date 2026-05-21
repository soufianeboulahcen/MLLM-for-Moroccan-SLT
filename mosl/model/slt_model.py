"""Sign Language Translation model — multimodal encoder + LoRA-finetuned LLM.

This is the central model class for the SLT pipeline.  It wires together:

    SkeletonEncoder  →  (B, T, d_skel)
    RGBEncoder       →  (B, T, d_rgb)   [optional]
    MultimodalFusion →  (B, n_visual_tokens, llm_hidden_size)
    LLM (LoRA)       →  generated Arabic/French text

Two LLM backends are supported (selected via `llm_name`):
    "qwen"  →  Qwen2.5-3B-Instruct   (multilingual, lightweight)
    "jais"  →  JAIS-13B               (Arabic-specialised, high-capacity)

LoRA is applied via PEFT.  Only LoRA adapters + fusion/projection layers are
trained; the LLM backbone weights are frozen (or 4-bit quantised via QLoRA).

Training objective:
    Causal language modelling (cross-entropy) on the target Arabic label,
    conditioned on the visual prefix tokens prepended to the LLM input.

    Input to LLM:
        [visual_tokens (n_visual_tokens)] + [tokenised target label]
    Loss:
        Cross-entropy on the label tokens only (visual prefix is masked out).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from mosl.model.skeleton_encoder import SkeletonEncoder, SkeletonEncoderConfig
from mosl.model.rgb_encoder import RGBEncoder, RGBEncoderConfig
from mosl.model.multimodal_fusion import MultimodalFusion, FusionConfig

# Lazy imports — only loaded when the model is actually instantiated
# (avoids hard dependency on transformers/peft at import time)
_transformers = None
_peft = None


def _import_transformers():
    global _transformers
    if _transformers is None:
        import transformers as _t
        _transformers = _t
    return _transformers


def _import_peft():
    global _peft
    if _peft is None:
        import peft as _p
        _peft = _p
    return _peft


# ---------------------------------------------------------------------------
# LLM registry
# ---------------------------------------------------------------------------

LLM_REGISTRY = {
    "qwen": {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "hidden_size": 2048,
        "display_name": "Qwen2.5-3B-Instruct",
    },
    "jais": {
        "model_id": "core42/jais-13b",
        "hidden_size": 5120,
        "display_name": "JAIS-13B",
    },
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LoRAConfig:
    r: int = 16                        # LoRA rank
    lora_alpha: int = 32               # scaling factor
    lora_dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class SLTModelConfig:
    llm_name: str = "qwen"             # "qwen" or "jais"
    use_4bit: bool = True              # QLoRA 4-bit quantisation
    use_rgb: bool = False              # RGB encoder (requires frame data)
    n_visual_tokens: int = 32          # soft visual prefix length
    max_new_tokens: int = 64           # max tokens to generate at inference
    # Sub-configs
    skel_cfg: SkeletonEncoderConfig = field(default_factory=SkeletonEncoderConfig)
    rgb_cfg: RGBEncoderConfig = field(default_factory=RGBEncoderConfig)
    lora_cfg: LoRAConfig = field(default_factory=LoRAConfig)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class SLTModel(nn.Module):
    """Multimodal Sign Language Translation model.

    Parameters
    ----------
    config : SLTModelConfig
    llm_model_path : str, optional
        Local path or HuggingFace hub ID.  Defaults to the registry entry.
    device_map : str
        Passed to from_pretrained.  Use "auto" for multi-GPU, "cuda:0" for single.
    """

    def __init__(
        self,
        config: SLTModelConfig,
        llm_model_path: Optional[str] = None,
        device_map: str = "auto",
    ) -> None:
        super().__init__()
        self.config = config

        llm_info = LLM_REGISTRY[config.llm_name]
        llm_hidden = llm_info["hidden_size"]
        model_id = llm_model_path or llm_info["model_id"]

        # ── Multimodal encoders ──────────────────────────────────────────────
        # Align encoder d_model with fusion d_model
        config.skel_cfg.d_model = 512
        config.rgb_cfg.d_model = 512

        self.skeleton_encoder = SkeletonEncoder(config.skel_cfg)

        if config.use_rgb:
            self.rgb_encoder = RGBEncoder(config.rgb_cfg)
        else:
            self.rgb_encoder = None

        fusion_cfg = FusionConfig(
            d_model=512,
            llm_hidden_size=llm_hidden,
            n_visual_tokens=config.n_visual_tokens,
        )
        self.fusion = MultimodalFusion(fusion_cfg)

        # ── LLM + LoRA ───────────────────────────────────────────────────────
        transformers = _import_transformers()
        peft = _import_peft()

        # Tokenizer
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load LLM (with optional 4-bit quantisation)
        if config.use_4bit:
            bnb_cfg = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.llm = transformers.AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_cfg,
                device_map=device_map,
                trust_remote_code=True,
            )
        else:
            self.llm = transformers.AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                trust_remote_code=True,
            )

        # Prepare for k-bit training (required before adding LoRA)
        if config.use_4bit:
            self.llm = peft.prepare_model_for_kbit_training(
                self.llm, use_gradient_checkpointing=True
            )

        # Apply LoRA
        lora_cfg = config.lora_cfg
        peft_config = peft.LoraConfig(
            r=lora_cfg.r,
            lora_alpha=lora_cfg.lora_alpha,
            lora_dropout=lora_cfg.lora_dropout,
            target_modules=lora_cfg.target_modules,
            bias=lora_cfg.bias,
            task_type=lora_cfg.task_type,
        )
        self.llm = peft.get_peft_model(self.llm, peft_config)
        self.llm.print_trainable_parameters()

        # Cache the LLM's embedding layer for prefix injection
        self._llm_embed = self._get_embed_layer()

    def _get_embed_layer(self) -> nn.Embedding:
        """Retrieve the token embedding layer from the (possibly wrapped) LLM."""
        # Works for Qwen2, LLaMA-style, and JAIS (all use model.embed_tokens)
        base = self.llm
        # Unwrap PEFT wrapper
        if hasattr(base, "base_model"):
            base = base.base_model
        if hasattr(base, "model"):
            base = base.model
        # Qwen2 / LLaMA: model.embed_tokens
        if hasattr(base, "embed_tokens"):
            return base.embed_tokens
        # Fallback: search recursively
        for name, module in self.llm.named_modules():
            if isinstance(module, nn.Embedding) and module.num_embeddings > 1000:
                return module
        raise RuntimeError("Could not locate LLM embedding layer")

    # ── Training forward pass ────────────────────────────────────────────────

    def forward(
        self,
        pose: torch.Tensor,          # (B, T, 150)
        time: torch.Tensor,          # (B, T)
        pose_mask: torch.Tensor,     # (B, T) bool
        label_ids: torch.Tensor,     # (B, L) — tokenised target text
        label_mask: torch.Tensor,    # (B, L) bool
        frames: Optional[torch.Tensor] = None,   # (B, T, 3, H, W)
        frame_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """Teacher-forced forward pass.  Returns loss and logits.

        The LLM receives:
            [visual_prefix (n_visual_tokens)] + [label_ids]

        Loss is computed only on the label_ids positions.
        """
        B = pose.size(0)
        device = pose.device

        # ── Encode modalities ────────────────────────────────────────────────
        skel_seq = self.skeleton_encoder.encode_sequence(pose, time, pose_mask)

        rgb_seq = None
        rgb_mask_used = None
        if self.rgb_encoder is not None and frames is not None:
            rgb_seq = self.rgb_encoder.encode_sequence(frames, frame_mask)
            rgb_mask_used = frame_mask

        visual_tokens = self.fusion(skel_seq, pose_mask, rgb_seq, rgb_mask_used)
        # visual_tokens: (B, n_visual_tokens, llm_hidden_size)

        # ── Build LLM input embeddings ───────────────────────────────────────
        # Token embeddings for the label sequence
        label_embeds = self._llm_embed(label_ids)   # (B, L, llm_hidden_size)

        # Concatenate: [visual_prefix | label_tokens]
        inputs_embeds = torch.cat([visual_tokens, label_embeds], dim=1)
        # (B, n_visual_tokens + L, llm_hidden_size)

        # Attention mask: all visual tokens are real (1), label follows label_mask
        vis_attn = torch.ones(B, self.config.n_visual_tokens, device=device, dtype=torch.long)
        attn_mask = torch.cat([vis_attn, label_mask.long()], dim=1)

        # Labels: -100 for visual prefix (ignored in loss), real ids for label
        vis_labels = torch.full(
            (B, self.config.n_visual_tokens), -100, device=device, dtype=torch.long
        )
        # Mask padding in label_ids with -100
        label_ids_masked = label_ids.clone()
        label_ids_masked[~label_mask] = -100
        labels = torch.cat([vis_labels, label_ids_masked], dim=1)

        # ── LLM forward ─────────────────────────────────────────────────────
        out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            labels=labels,
            return_dict=True,
        )

        return {
            "loss": out.loss,
            "logits": out.logits,
        }

    # ── Inference ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        pose: torch.Tensor,
        time: torch.Tensor,
        pose_mask: torch.Tensor,
        frames: Optional[torch.Tensor] = None,
        frame_mask: Optional[torch.Tensor] = None,
        max_new_tokens: Optional[int] = None,
        num_beams: int = 4,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> list[str]:
        """Generate Arabic text from sign language input.

        Returns a list of decoded strings, one per batch item.
        """
        B = pose.size(0)
        device = pose.device
        max_new = max_new_tokens or self.config.max_new_tokens

        # Encode
        skel_seq = self.skeleton_encoder.encode_sequence(pose, time, pose_mask)
        rgb_seq = None
        rgb_mask_used = None
        if self.rgb_encoder is not None and frames is not None:
            rgb_seq = self.rgb_encoder.encode_sequence(frames, frame_mask)
            rgb_mask_used = frame_mask

        visual_tokens = self.fusion(skel_seq, pose_mask, rgb_seq, rgb_mask_used)

        # Attention mask for visual prefix
        vis_attn = torch.ones(B, self.config.n_visual_tokens, device=device, dtype=torch.long)

        # Generate
        generated = self.llm.generate(
            inputs_embeds=visual_tokens,
            attention_mask=vis_attn,
            max_new_tokens=max_new,
            num_beams=num_beams,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # Decode
        texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return texts

    # ── Checkpoint helpers ───────────────────────────────────────────────────

    def save_adapter(self, path: str) -> None:
        """Save LoRA adapter + fusion/encoder weights."""
        import os
        os.makedirs(path, exist_ok=True)
        # Save LoRA adapter
        self.llm.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        # Save multimodal weights
        torch.save({
            "skeleton_encoder": self.skeleton_encoder.state_dict(),
            "fusion": self.fusion.state_dict(),
            "rgb_encoder": self.rgb_encoder.state_dict() if self.rgb_encoder else None,
            "config": self.config,
        }, os.path.join(path, "multimodal_weights.pt"))

    @classmethod
    def load_adapter(
        cls,
        path: str,
        config: SLTModelConfig,
        device_map: str = "auto",
    ) -> "SLTModel":
        """Load a saved adapter checkpoint."""
        peft = _import_peft()
        model = cls(config, device_map=device_map)
        # Load LoRA adapter
        model.llm = peft.PeftModel.from_pretrained(model.llm.base_model, path)
        # Load multimodal weights
        mm_path = os.path.join(path, "multimodal_weights.pt")
        if os.path.exists(mm_path):
            ckpt = torch.load(mm_path, map_location="cpu")
            model.skeleton_encoder.load_state_dict(ckpt["skeleton_encoder"])
            model.fusion.load_state_dict(ckpt["fusion"])
            if model.rgb_encoder and ckpt.get("rgb_encoder"):
                model.rgb_encoder.load_state_dict(ckpt["rgb_encoder"])
        return model

    def trainable_parameters(self) -> list:
        """Return only the parameters that should be optimised."""
        params = []
        # LoRA adapters (already marked trainable by PEFT)
        params += [p for p in self.llm.parameters() if p.requires_grad]
        # Multimodal encoders + fusion
        params += list(self.skeleton_encoder.parameters())
        params += list(self.fusion.parameters())
        if self.rgb_encoder is not None:
            # Only projection layers, not frozen backbone
            params += [p for p in self.rgb_encoder.parameters() if p.requires_grad]
        return params

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())
