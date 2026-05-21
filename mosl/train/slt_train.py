"""Training loop for the SLT (Sign Language Translation) pipeline.

Trains only:
    - LoRA adapters on the LLM
    - SkeletonEncoder weights
    - MultimodalFusion weights
    - RGBEncoder projection layers (if enabled)

The LLM backbone weights are frozen (or 4-bit quantised via QLoRA).

Objective: causal language modelling (cross-entropy) on the real dataset
Arabic labels, conditioned on the visual prefix tokens.

IMPORTANT — supervision source:
    Training data comes exclusively from the real MoSL dataset:
        <p2s_final_data_dir>/train.skels  — OpenPose keypoint sequences
        <p2s_final_data_dir>/train.text   — real Arabic labels from data/labels.csv
        <p2s_final_data_dir>/train.files  — clip identifiers
    No synthetic poses, no synthetic labels, no artificial augmentation.
    If the .skels files are not present, training raises FileNotFoundError
    rather than silently falling back to synthetic data.

Outputs written to <out_dir>/<run_name>/:
    config.json          — full config serialised
    log.jsonl            — per-step + per-epoch metrics
    best_checkpoint/     — best-on-dev checkpoint (LoRA adapter + multimodal)
    last_checkpoint/     — most-recent checkpoint
    training_history.json
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader

from mosl.data.slt_dataset import SLTDataset, slt_collate
from mosl.model.slt_model import SLTModel, SLTModelConfig
from mosl.train.scheduler import NoamLR


@dataclass
class SLTTrainConfig:
    out_dir: str = "runs_slt"
    run_name: str = "qwen_lora"
    batch_size: int = 4                # small batch for limited GPU memory
    grad_accum_steps: int = 8          # effective batch = 32
    max_epochs: int = 30
    early_stop_patience: int = 5
    log_every_steps: int = 20
    warmup_steps: int = 200
    learning_rate: float = 2e-4        # LoRA standard LR
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    num_workers: int = 2
    device: str = "cuda"
    fp16: bool = False                 # mixed precision (use bf16 instead for modern GPUs)
    bf16: bool = True
    # Training always uses real .skels data from the Prompt2Sign pipeline output.
    # There is no synthetic fallback — if the data directory is missing,
    # train_slt() raises FileNotFoundError with a clear message.


def _move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def train_slt(
    model_config: SLTModelConfig,
    train_config: SLTTrainConfig,
    repo_root: Optional[Path] = None,
) -> dict:
    """Run end-to-end SLT training.  Returns best-dev metrics dict."""
    torch.manual_seed(train_config.seed)
    repo_root = repo_root or Path(__file__).resolve().parents[2]

    run_dir = Path(train_config.out_dir) / train_config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── Build model ──────────────────────────────────────────────────────────
    device = torch.device(
        train_config.device if torch.cuda.is_available() else "cpu"
    )
    print(f"[slt_train] building model on {device}...")
    model = SLTModel(model_config, device_map=str(device))
    n_trainable = model.count_trainable()
    print(f"[slt_train] trainable parameters: {n_trainable:,}")

    # ── Datasets — real data only ────────────────────────────────────────────
    # Training requires the Prompt2Sign pipeline to have been run first so that
    # train.skels / train.text / train.files exist under p2s_dir.
    # Run: python scripts/extract_dataset.py  then the Prompt2Sign 2D→3D pipeline.
    p2s_dir = repo_root / "third_party" / "Prompt2Sign" / "tools" / "2D_to_3D" / "final_data"
    if not p2s_dir.exists():
        raise FileNotFoundError(
            f"Prompt2Sign final_data directory not found: {p2s_dir}\n"
            "Run the OpenPose extraction and Prompt2Sign 2D→3D pipeline first.\n"
            "See docs/PIPELINE.md for instructions."
        )
    train_ds = SLTDataset("train", model.tokenizer, final_data_dir=p2s_dir)
    dev_ds   = SLTDataset("dev",   model.tokenizer, final_data_dir=p2s_dir)

    train_dl = DataLoader(
        train_ds,
        batch_size=train_config.batch_size,
        shuffle=True,
        collate_fn=slt_collate,
        num_workers=train_config.num_workers,
        pin_memory=True,
    )
    dev_dl = DataLoader(
        dev_ds,
        batch_size=train_config.batch_size,
        shuffle=False,
        collate_fn=slt_collate,
        num_workers=train_config.num_workers,
        pin_memory=True,
    )
    print(f"[slt_train] train={len(train_ds)}  dev={len(dev_ds)}")

    # ── Optimiser ────────────────────────────────────────────────────────────
    trainable_params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    total_steps = (
        len(train_dl) // train_config.grad_accum_steps * train_config.max_epochs
    )
    # Linear warmup + cosine decay
    try:
        from transformers import get_cosine_schedule_with_warmup
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=train_config.warmup_steps,
            num_training_steps=total_steps,
        )
    except ImportError:
        # Fallback to Noam schedule
        scheduler = NoamLR(optimizer, d_model=512, warmup_steps=train_config.warmup_steps)

    # Mixed precision scaler
    use_amp = (train_config.fp16 or train_config.bf16) and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if train_config.bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=train_config.fp16)

    # ── Logging ──────────────────────────────────────────────────────────────
    log_path = run_dir / "log.jsonl"
    log_path.unlink(missing_ok=True)
    history = {"train_loss": [], "dev_loss": [], "epochs": []}

    def _log(record: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Persist config
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": {
                    "llm_name": model_config.llm_name,
                    "use_4bit": model_config.use_4bit,
                    "use_rgb": model_config.use_rgb,
                    "n_visual_tokens": model_config.n_visual_tokens,
                    "lora_r": model_config.lora_cfg.r,
                    "lora_alpha": model_config.lora_cfg.lora_alpha,
                },
                "train": {
                    k: v for k, v in vars(train_config).items()
                    if not k.startswith("_")
                },
            },
            f, indent=2, ensure_ascii=False,
        )

    # ── Training loop ────────────────────────────────────────────────────────
    best_dev_loss = float("inf")
    best_epoch = -1
    no_improve = 0
    global_step = 0
    train_start = time.time()

    for epoch in range(train_config.max_epochs):
        model.train()
        # Ensure LLM is in train mode (PEFT wraps it)
        model.llm.train()

        epoch_start = time.time()
        running_loss = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_in_epoch, batch in enumerate(train_dl):
            batch = _move_batch(batch, device)

            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                out = model(
                    pose=batch["pose"],
                    time=batch["time"],
                    pose_mask=batch["pose_mask"],
                    label_ids=batch["label_ids"],
                    label_mask=batch["label_mask"],
                )
                loss = out["loss"] / train_config.grad_accum_steps

            if train_config.fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += loss.item() * train_config.grad_accum_steps

            # Gradient accumulation step
            if (step_in_epoch + 1) % train_config.grad_accum_steps == 0:
                if train_config.fp16:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, train_config.grad_clip)
                if train_config.fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                n_steps += 1

                if global_step % train_config.log_every_steps == 0:
                    avg_loss = running_loss / max(n_steps, 1)
                    lr = optimizer.param_groups[0]["lr"]
                    _log({
                        "kind": "step",
                        "epoch": epoch,
                        "step": global_step,
                        "lr": lr,
                        "train_loss": avg_loss,
                    })

        # ── Epoch-end evaluation ─────────────────────────────────────────────
        epoch_train_loss = running_loss / max(n_steps, 1)
        dev_loss = _evaluate_dev(model, dev_dl, device, use_amp, amp_dtype)
        epoch_time = time.time() - epoch_start

        is_best = dev_loss < best_dev_loss
        history["train_loss"].append(epoch_train_loss)
        history["dev_loss"].append(dev_loss)
        history["epochs"].append(epoch)

        _log({
            "kind": "epoch",
            "epoch": epoch,
            "step": global_step,
            "train_loss": epoch_train_loss,
            "dev_loss": dev_loss,
            "epoch_time_s": epoch_time,
            "is_best": is_best,
        })

        # Save checkpoints
        last_ckpt = str(run_dir / "last_checkpoint")
        model.save_adapter(last_ckpt)
        if is_best:
            best_ckpt = str(run_dir / "best_checkpoint")
            model.save_adapter(best_ckpt)
            best_dev_loss = dev_loss
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"[slt_train] epoch {epoch:>3}  step {global_step:>6}  "
            f"train_loss={epoch_train_loss:.4f}  dev_loss={dev_loss:.4f}  "
            f"{'(best)' if is_best else f'(no improve {no_improve})'}  "
            f"[{epoch_time:.1f}s]"
        )

        if no_improve >= train_config.early_stop_patience:
            print(f"[slt_train] early stop at epoch {epoch}")
            break

    total_time = time.time() - train_start
    print(
        f"[slt_train] done.  best epoch={best_epoch}  "
        f"best dev_loss={best_dev_loss:.4f}  "
        f"total time={total_time / 60:.1f} min"
    )

    summary = {
        "best_epoch": best_epoch,
        "best_dev_loss": best_dev_loss,
        "total_time_min": total_time / 60,
        "history": history,
    }
    with open(run_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


@torch.no_grad()
def _evaluate_dev(
    model: SLTModel,
    dev_dl: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> float:
    """Compute mean cross-entropy loss on the dev set."""
    model.eval()
    model.llm.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in dev_dl:
        batch = _move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
            out = model(
                pose=batch["pose"],
                time=batch["time"],
                pose_mask=batch["pose_mask"],
                label_ids=batch["label_ids"],
                label_mask=batch["label_mask"],
            )
        total_loss += out["loss"].item()
        n_batches += 1

    model.train()
    model.llm.train()
    return total_loss / max(n_batches, 1)
