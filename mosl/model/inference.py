"""Inference pipeline for Moroccan Sign Language Translation.

End-to-end pipeline:
    Video file / NPZ keypoints
    → OpenPose skeleton extraction (reuses existing mosl.pose pipeline)
    → RGB frame extraction (optional)
    → SLTModel.generate()
    → formatted Arabic output template

Output templates (configurable):
    "هكذا نعبر عن {text} بلغة الإشارة المغربية"
    "الترجمة بلغة الإشارة المغربية: {text}"
    "هذا الفيديو يمثل الإشارة الخاصة بـ: {text}"
    "النص المترجم من لغة الإشارة المغربية هو: {text}"

Usage:
    from mosl.model.inference import SLTInferencePipeline, OutputTemplate
    pipeline = SLTInferencePipeline.from_checkpoint("runs_slt/qwen_lora/best_checkpoint")
    result = pipeline.translate_npz("data/processed/keypoints_2d/Pronouns/أنا.npz")
    print(result.formatted)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Output templates
# ---------------------------------------------------------------------------

TEMPLATES = {
    "educational_1": "هكذا نعبر عن {text} بلغة الإشارة المغربية",
    "educational_2": "الترجمة بلغة الإشارة المغربية: {text}",
    "educational_3": "هذا الفيديو يمثل الإشارة الخاصة بـ: {text}",
    "educational_4": "النص المترجم من لغة الإشارة المغربية هو: {text}",
    "plain": "{text}",
    "formal": "ترجمة الإشارة: {text}",
    "caption": "[إشارة مغربية] {text}",
}


class OutputTemplate:
    """Configurable output template for translation results."""

    def __init__(self, template_key: str = "educational_2") -> None:
        if template_key not in TEMPLATES:
            raise ValueError(
                f"Unknown template {template_key!r}. "
                f"Available: {list(TEMPLATES.keys())}"
            )
        self.template_key = template_key
        self.template = TEMPLATES[template_key]

    def format(self, text: str) -> str:
        return self.template.format(text=text.strip())

    @classmethod
    def all_formats(cls, text: str) -> dict[str, str]:
        """Return the translation formatted with every available template."""
        return {key: tmpl.format(text=text.strip()) for key, tmpl in TEMPLATES.items()}


# ---------------------------------------------------------------------------
# Translation result
# ---------------------------------------------------------------------------

@dataclass
class TranslationResult:
    raw_text: str                          # model output, no template
    formatted: str                         # with selected template
    template_key: str
    all_formats: dict[str, str]            # all template variants
    clip_id: str = ""
    inference_time_ms: float = 0.0
    n_frames: int = 0
    confidence: Optional[float] = None    # future: beam score


# ---------------------------------------------------------------------------
# Skeleton loading helpers (reuse existing NPZ format)
# ---------------------------------------------------------------------------

COORDS_PER_FRAME = 150   # 50 joints × (x, y, z)


def _load_npz_as_tensor(npz_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a keypoints NPZ file → (pose, time) tensors.

    The NPZ format is the one written by mosl.pose.extract_dataset:
        pose_keypoints_2d   (T, 54)   — 18 body joints × (x, y, c)
        hand_left_keypoints_2d  (T, 63)
        hand_right_keypoints_2d (T, 63)

    We concatenate body + hands → (T, 180) then take only the (x, y) coords
    and zero-pad to 150 dims to match the .skels format used in training.

    If the NPZ already has a "pose_flat" key (pre-processed), use it directly.
    """
    z = np.load(npz_path)

    if "pose_flat" in z:
        # Pre-processed format: (T, 150)
        pose_np = z["pose_flat"].astype(np.float32)
    else:
        # Raw extraction format
        body = z["pose_keypoints_2d"].astype(np.float32)    # (T, 54)
        hl = z["hand_left_keypoints_2d"].astype(np.float32)  # (T, 63)
        hr = z["hand_right_keypoints_2d"].astype(np.float32) # (T, 63)
        T = body.shape[0]

        # Take x, y from body (18 joints × 2 = 36), hands (21 × 2 = 42 each)
        body_xy = body.reshape(T, 18, 3)[:, :, :2].reshape(T, 36)
        hl_xy = hl.reshape(T, 21, 3)[:, :, :2].reshape(T, 42)
        hr_xy = hr.reshape(T, 21, 3)[:, :, :2].reshape(T, 42)

        # Concatenate → (T, 120); zero-pad to 150
        combined = np.concatenate([body_xy, hl_xy, hr_xy], axis=1)  # (T, 120)
        pose_np = np.zeros((T, COORDS_PER_FRAME), dtype=np.float32)
        pose_np[:, :combined.shape[1]] = combined

    T = pose_np.shape[0]
    time_np = np.linspace(1.0 / T, 1.0, T, dtype=np.float32)

    pose = torch.from_numpy(pose_np)    # (T, 150)
    time = torch.from_numpy(time_np)    # (T,)
    return pose, time


def _load_skels_line(line: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Parse a single .skels line → (pose, time) tensors."""
    FLOATS_PER_FRAME = COORDS_PER_FRAME + 1
    floats = np.fromstring(line.strip(), sep=" ", dtype=np.float32)
    frames = floats.reshape(-1, FLOATS_PER_FRAME)
    pose = torch.from_numpy(frames[:, :COORDS_PER_FRAME])
    time = torch.from_numpy(frames[:, COORDS_PER_FRAME])
    return pose, time


# ---------------------------------------------------------------------------
# Inference pipeline
# ---------------------------------------------------------------------------

class SLTInferencePipeline:
    """End-to-end inference pipeline for Moroccan SLT.

    Parameters
    ----------
    model : SLTModel
        Loaded and ready model.
    template_key : str
        Default output template.
    device : torch.device
    """

    def __init__(
        self,
        model,
        template_key: str = "educational_2",
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.template = OutputTemplate(template_key)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        config=None,
        template_key: str = "educational_2",
        device_map: str = "auto",
    ) -> "SLTInferencePipeline":
        """Load a saved checkpoint and return a ready pipeline."""
        from mosl.model.slt_model import SLTModel, SLTModelConfig
        import os

        if config is None:
            # Try to load config from checkpoint
            cfg_path = os.path.join(checkpoint_path, "..", "config.json")
            if os.path.exists(cfg_path):
                import json
                with open(cfg_path) as f:
                    cfg_dict = json.load(f)
                mc = cfg_dict.get("model", {})
                config = SLTModelConfig(
                    llm_name=mc.get("llm_name", "qwen"),
                    use_4bit=mc.get("use_4bit", True),
                    use_rgb=mc.get("use_rgb", False),
                    n_visual_tokens=mc.get("n_visual_tokens", 32),
                )
            else:
                config = SLTModelConfig()

        model = SLTModel.load_adapter(checkpoint_path, config, device_map=device_map)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model, template_key=template_key, device=device)

    # ── Core translation ─────────────────────────────────────────────────────

    def _translate_tensors(
        self,
        pose: torch.Tensor,   # (T, 150)
        time: torch.Tensor,   # (T,)
        clip_id: str = "",
        template_key: Optional[str] = None,
        num_beams: int = 4,
    ) -> TranslationResult:
        """Translate a single pose sequence."""
        tmpl = OutputTemplate(template_key) if template_key else self.template

        # Add batch dimension
        pose_b = pose.unsqueeze(0).to(self.device)       # (1, T, 150)
        time_b = time.unsqueeze(0).to(self.device)       # (1, T)
        mask_b = torch.ones(1, pose.size(0), dtype=torch.bool, device=self.device)

        t0 = time.perf_counter() if hasattr(time, "perf_counter") else __import__("time").perf_counter()
        t0 = __import__("time").perf_counter()

        with torch.no_grad():
            texts = self.model.generate(
                pose=pose_b,
                time=time_b,
                pose_mask=mask_b,
                num_beams=num_beams,
            )

        elapsed_ms = (__import__("time").perf_counter() - t0) * 1000
        raw_text = texts[0] if texts else ""

        return TranslationResult(
            raw_text=raw_text,
            formatted=tmpl.format(raw_text),
            template_key=tmpl.template_key,
            all_formats=OutputTemplate.all_formats(raw_text),
            clip_id=clip_id,
            inference_time_ms=round(elapsed_ms, 1),
            n_frames=int(pose.size(0)),
        )

    def translate_npz(
        self,
        npz_path: str | Path,
        template_key: Optional[str] = None,
        num_beams: int = 4,
    ) -> TranslationResult:
        """Translate from a keypoints NPZ file."""
        npz_path = Path(npz_path)
        pose, time_t = _load_npz_as_tensor(npz_path)
        return self._translate_tensors(
            pose, time_t,
            clip_id=npz_path.stem,
            template_key=template_key,
            num_beams=num_beams,
        )

    def translate_skels_line(
        self,
        line: str,
        clip_id: str = "",
        template_key: Optional[str] = None,
        num_beams: int = 4,
    ) -> TranslationResult:
        """Translate from a single .skels format line."""
        pose, time_t = _load_skels_line(line)
        return self._translate_tensors(
            pose, time_t,
            clip_id=clip_id,
            template_key=template_key,
            num_beams=num_beams,
        )

    def translate_batch_npz(
        self,
        npz_paths: list[str | Path],
        template_key: Optional[str] = None,
        num_beams: int = 4,
        batch_size: int = 4,
    ) -> list[TranslationResult]:
        """Translate a list of NPZ files in batches."""
        results: list[TranslationResult] = []
        for i in range(0, len(npz_paths), batch_size):
            chunk = npz_paths[i: i + batch_size]
            for path in chunk:
                results.append(
                    self.translate_npz(path, template_key=template_key, num_beams=num_beams)
                )
        return results

    def translate_dataset_split(
        self,
        split_file_path: str | Path,
        skels_file_path: str | Path,
        text_file_path: str | Path,
        template_key: Optional[str] = None,
        max_clips: Optional[int] = None,
    ) -> list[dict]:
        """Translate all clips in a dataset split and return results with references.

        Parameters
        ----------
        split_file_path : Path to <mode>.files
        skels_file_path : Path to <mode>.skels
        text_file_path  : Path to <mode>.text
        """
        with open(split_file_path, encoding="utf-8") as f:
            clip_ids = [ln.strip() for ln in f if ln.strip()]
        with open(skels_file_path, encoding="utf-8") as f:
            skels_lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        with open(text_file_path, encoding="utf-8") as f:
            text_lines = [ln.rstrip("\n") for ln in f if ln.strip()]

        results = []
        n = min(len(clip_ids), max_clips or len(clip_ids))
        for i in range(n):
            result = self.translate_skels_line(
                skels_lines[i],
                clip_id=clip_ids[i],
                template_key=template_key,
            )
            results.append({
                "clip_id": clip_ids[i],
                "reference": text_lines[i],
                "hypothesis": result.raw_text,
                "formatted": result.formatted,
                "all_formats": result.all_formats,
                "inference_time_ms": result.inference_time_ms,
                "n_frames": result.n_frames,
                "exact_match": text_lines[i].strip() == result.raw_text.strip(),
            })

        return results

    # ── Template management ──────────────────────────────────────────────────

    def set_template(self, template_key: str) -> None:
        self.template = OutputTemplate(template_key)

    @staticmethod
    def list_templates() -> dict[str, str]:
        return dict(TEMPLATES)

    # ── Batch generation report ──────────────────────────────────────────────

    @staticmethod
    def save_translation_report(
        results: list[dict],
        path: str | Path,
    ) -> None:
        """Save translation results to JSON."""
        import json
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[inference] saved {len(results)} translations to {path}")

    @staticmethod
    def print_examples(results: list[dict], n: int = 10) -> None:
        """Print side-by-side reference vs hypothesis."""
        print("\n" + "=" * 70)
        print("TRANSLATION EXAMPLES")
        print("=" * 70)
        for r in results[:n]:
            print(f"Clip:      {r['clip_id']}")
            print(f"Reference: {r['reference']}")
            print(f"Generated: {r['hypothesis']}")
            print(f"Formatted: {r['formatted']}")
            print(f"Match:     {'✓' if r['exact_match'] else '✗'}  "
                  f"({r['inference_time_ms']:.0f} ms, {r['n_frames']} frames)")
            print("-" * 70)
