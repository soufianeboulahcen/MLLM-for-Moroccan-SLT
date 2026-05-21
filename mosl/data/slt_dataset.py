"""SLT dataset — extends MoSLSkelsDataset for translation training.

Reads the same three line-aligned files as MoSLSkelsDataset:
    <mode>.skels   — OpenPose keypoint sequences
    <mode>.text    — Arabic sign labels (ground-truth translation targets)
    <mode>.files   — clip identifiers

Additionally tokenises the target text using the LLM tokenizer (Qwen or JAIS)
so each sample is ready for supervised causal LM training.

Each sample dict:
    {
        "pose":        FloatTensor (T, 150)
        "time":        FloatTensor (T,)
        "n_frames":    int
        "clip_id":     str
        "raw_label":   str              — original Arabic label
        "label_ids":   LongTensor (L,)  — LLM-tokenised label
        "label_mask":  BoolTensor (L,)  — True for real tokens
    }

The collate function pads both pose sequences and label sequences and returns
attention masks for both.

Design note: we deliberately keep the existing MoSLSkelsDataset untouched and
subclass it here, so the original generation pipeline remains fully functional.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset

from mosl.data.dataset import MoSLSkelsDataset, COORDS_PER_FRAME


# Maximum label token length — Arabic sign labels are short (1–6 words)
MAX_LABEL_LEN = 32


class SLTDataset(Dataset):
    """Translation dataset: OpenPose sequences → Arabic text labels.

    Parameters
    ----------
    mode : str
        "train", "dev", or "test"
    llm_tokenizer
        A HuggingFace tokenizer (Qwen or JAIS).  Must be loaded before
        constructing this dataset.
    final_data_dir : Path, optional
        Directory containing <mode>.{skels,text,files}.
    repo_root : Path, optional
        Project root.
    max_label_len : int
        Maximum number of tokens for the label sequence.
    """

    def __init__(
        self,
        mode: str,
        llm_tokenizer,
        final_data_dir: Optional[Path] = None,
        repo_root: Optional[Path] = None,
        max_label_len: int = MAX_LABEL_LEN,
    ) -> None:
        if mode not in {"train", "dev", "test"}:
            raise ValueError(f"mode must be train/dev/test, got {mode!r}")
        self.mode = mode
        self.llm_tokenizer = llm_tokenizer
        self.max_label_len = max_label_len

        repo_root = repo_root or Path(__file__).resolve().parents[2]
        if final_data_dir is None:
            final_data_dir = (
                repo_root / "third_party" / "Prompt2Sign" / "tools" / "2D_to_3D" / "final_data"
            )

        skels_path = final_data_dir / f"{mode}.skels"
        text_path = final_data_dir / f"{mode}.text"
        files_path = final_data_dir / f"{mode}.files"
        for p in (skels_path, text_path, files_path):
            if not p.exists():
                raise FileNotFoundError(f"missing pipeline output: {p}")

        import numpy as np
        self._np = np

        with open(skels_path, encoding="utf-8") as f:
            self._skels_lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        with open(text_path, encoding="utf-8") as f:
            self._text_lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        with open(files_path, encoding="utf-8") as f:
            self._file_ids = [ln.rstrip("\n") for ln in f if ln.strip()]

        if not (len(self._skels_lines) == len(self._text_lines) == len(self._file_ids)):
            raise ValueError(
                f"length mismatch in {mode}: "
                f"skels={len(self._skels_lines)} text={len(self._text_lines)} "
                f"files={len(self._file_ids)}"
            )

    def __len__(self) -> int:
        return len(self._skels_lines)

    def __getitem__(self, idx: int) -> dict:
        # Parse skeleton sequence
        FLOATS_PER_FRAME = COORDS_PER_FRAME + 1  # 151
        floats = self._np.fromstring(
            self._skels_lines[idx], sep=" ", dtype=self._np.float32
        )
        if floats.size % FLOATS_PER_FRAME != 0:
            raise ValueError(
                f"clip {self._file_ids[idx]}: skels line has {floats.size} floats, "
                f"not divisible by {FLOATS_PER_FRAME}"
            )
        frames = floats.reshape(-1, FLOATS_PER_FRAME)
        pose = torch.from_numpy(frames[:, :COORDS_PER_FRAME])   # (T, 150)
        time = torch.from_numpy(frames[:, COORDS_PER_FRAME])    # (T,)

        # Tokenise the Arabic label using the LLM tokenizer
        raw_label = self._text_lines[idx]
        enc = self.llm_tokenizer(
            raw_label,
            max_length=self.max_label_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
            add_special_tokens=True,
        )
        label_ids = enc["input_ids"].squeeze(0)    # (L,)
        label_mask = enc["attention_mask"].squeeze(0).bool()  # (L,)

        return {
            "pose": pose,
            "time": time,
            "n_frames": int(pose.shape[0]),
            "clip_id": self._file_ids[idx],
            "raw_label": raw_label,
            "label_ids": label_ids,
            "label_mask": label_mask,
        }


def slt_collate(batch: list[dict]) -> dict:
    """Pad variable-length pose and label sequences; return attention masks.

    Pose padding: zeros, distinguished by pose_mask.
    Label padding: tokenizer pad_token_id (handled by caller via pad_token_id).
    """
    B = len(batch)
    T_max = max(s["n_frames"] for s in batch)
    L_max = max(s["label_ids"].size(0) for s in batch)

    pose = torch.zeros(B, T_max, COORDS_PER_FRAME, dtype=torch.float32)
    time = torch.zeros(B, T_max, dtype=torch.float32)
    pose_mask = torch.zeros(B, T_max, dtype=torch.bool)

    # Use 0 as pad id — will be overridden by the actual pad_token_id at
    # training time if needed; the label_mask distinguishes real tokens.
    label_ids = torch.zeros(B, L_max, dtype=torch.long)
    label_mask = torch.zeros(B, L_max, dtype=torch.bool)

    n_frames = torch.empty(B, dtype=torch.long)
    clip_ids: list[str] = []
    raw_labels: list[str] = []

    for b, s in enumerate(batch):
        T = s["n_frames"]
        L = s["label_ids"].size(0)
        pose[b, :T] = s["pose"]
        time[b, :T] = s["time"]
        pose_mask[b, :T] = True
        label_ids[b, :L] = s["label_ids"]
        label_mask[b, :L] = s["label_mask"]
        n_frames[b] = T
        clip_ids.append(s["clip_id"])
        raw_labels.append(s["raw_label"])

    return {
        "pose": pose,
        "time": time,
        "pose_mask": pose_mask,
        "n_frames": n_frames,
        "label_ids": label_ids,
        "label_mask": label_mask,
        "clip_ids": clip_ids,
        "raw_labels": raw_labels,
    }


# ---------------------------------------------------------------------------
# Shape-validation smoke test — NOT for training
# ---------------------------------------------------------------------------

class _ShapeCheckDataset(Dataset):
    """Random-tensor dataset for verifying tensor shapes and collate logic ONLY.

    This class exists solely for unit tests and CI shape checks.
    It MUST NOT be used for training or evaluation — the pose tensors are
    random noise and carry no sign language information.

    Labels are real Arabic words from data/labels.csv so that tokenisation
    paths are exercised, but the (pose, label) pairs are meaningless.

    Raises RuntimeError if instantiated with allow_shape_check=False (default),
    so accidental training use is caught immediately.
    """

    def __init__(
        self,
        labels_csv: str | Path,
        llm_tokenizer,
        n_samples: int = 8,
        min_frames: int = 30,
        max_frames: int = 60,
        max_label_len: int = MAX_LABEL_LEN,
        seed: int = 0,
        allow_shape_check: bool = False,   # must be True to instantiate
    ) -> None:
        if not allow_shape_check:
            raise RuntimeError(
                "_ShapeCheckDataset is for shape validation only and must not "
                "be used for training or evaluation.  Pass allow_shape_check=True "
                "only in unit tests."
            )
        import csv, unicodedata, random

        with open(labels_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        labels = sorted({unicodedata.normalize("NFC", r["word_arabic"]) for r in rows})

        rng = random.Random(seed)
        self._samples = [
            (rng.randint(min_frames, max_frames), rng.choice(labels))
            for _ in range(n_samples)
        ]
        self.llm_tokenizer = llm_tokenizer
        self.max_label_len = max_label_len

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        T, raw_label = self._samples[idx]
        # Random tensors — shape check only, not supervision
        pose = torch.zeros(T, COORDS_PER_FRAME)   # zeros, not randn, to be explicit
        time_t = torch.linspace(1.0 / T, 1.0, T)
        enc = self.llm_tokenizer(
            raw_label, max_length=self.max_label_len,
            truncation=True, padding=False,
            return_tensors="pt", add_special_tokens=True,
        )
        return {
            "pose": pose,
            "time": time_t,
            "n_frames": T,
            "clip_id": f"shape_check_{idx:04d}",
            "raw_label": raw_label,
            "label_ids": enc["input_ids"].squeeze(0),
            "label_mask": enc["attention_mask"].squeeze(0).bool(),
        }
