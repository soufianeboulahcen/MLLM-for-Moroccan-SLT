"""Ablation study framework: Qwen2.5-3B-Instruct vs JAIS-13B.

Runs both models through the same evaluation protocol and produces:
    - Metric comparison tables (BLEU, ROUGE, METEOR, BERTScore, SacreBLEU, ChrF, WER)
    - Inference speed benchmarks (tokens/sec, latency)
    - GPU memory usage (peak allocated)
    - Training stability curves
    - Side-by-side qualitative translation examples
    - Saved JSON report

Usage:
    from mosl.train.ablation import AblationStudy
    study = AblationStudy(results_dir="runs_slt")
    report = study.run(test_dataloader, device)
    study.save_report(report, "outputs/ablation_report.json")
    study.plot_comparison(report, "outputs/")
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import torch


class AblationStudy:
    """Compare two trained SLT models on the same test set.

    Parameters
    ----------
    qwen_checkpoint : str
        Path to the saved Qwen2.5-3B-Instruct adapter checkpoint.
    jais_checkpoint : str
        Path to the saved JAIS-13B adapter checkpoint.
    results_dir : str
        Directory where training logs are stored (for stability curves).
    """

    def __init__(
        self,
        qwen_checkpoint: Optional[str] = None,
        jais_checkpoint: Optional[str] = None,
        results_dir: str = "runs_slt",
    ) -> None:
        self.qwen_checkpoint = qwen_checkpoint
        self.jais_checkpoint = jais_checkpoint
        self.results_dir = Path(results_dir)

    # ── Inference speed benchmark ────────────────────────────────────────────

    @torch.no_grad()
    def benchmark_speed(
        self,
        model,
        dataloader,
        device: torch.device,
        n_warmup: int = 2,
        n_measure: int = 10,
    ) -> dict:
        """Measure inference latency and throughput.

        Returns:
            {
                "latency_ms_mean": float,
                "latency_ms_std": float,
                "tokens_per_sec": float,
                "samples_per_sec": float,
            }
        """
        model.eval()
        latencies: list[float] = []
        total_tokens = 0
        total_samples = 0

        for i, batch in enumerate(dataloader):
            if i >= n_warmup + n_measure:
                break

            pose = batch["pose"].to(device)
            time_t = batch["time"].to(device)
            pose_mask = batch["pose_mask"].to(device)
            B = pose.size(0)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            generated = model.generate(pose=pose, time=time_t, pose_mask=pose_mask)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            if i >= n_warmup:
                elapsed_ms = (t1 - t0) * 1000
                latencies.append(elapsed_ms)
                total_tokens += sum(len(g.split()) for g in generated)
                total_samples += B

        import numpy as np
        lat_arr = np.array(latencies)
        total_time_s = sum(latencies) / 1000.0

        return {
            "latency_ms_mean": float(lat_arr.mean()) if len(lat_arr) > 0 else 0.0,
            "latency_ms_std": float(lat_arr.std()) if len(lat_arr) > 0 else 0.0,
            "tokens_per_sec": total_tokens / max(total_time_s, 1e-6),
            "samples_per_sec": total_samples / max(total_time_s, 1e-6),
        }

    # ── GPU memory usage ─────────────────────────────────────────────────────

    @staticmethod
    def measure_gpu_memory(model, dataloader, device: torch.device) -> dict:
        """Measure peak GPU memory during a forward pass."""
        if not torch.cuda.is_available():
            return {"peak_gpu_mb": 0.0, "allocated_gpu_mb": 0.0}

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

        model.eval()
        batch = next(iter(dataloader))
        pose = batch["pose"].to(device)
        time_t = batch["time"].to(device)
        pose_mask = batch["pose_mask"].to(device)

        with torch.no_grad():
            _ = model.generate(pose=pose, time=time_t, pose_mask=pose_mask)

        peak_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        alloc_mb = torch.cuda.memory_allocated(device) / 1024 ** 2

        return {
            "peak_gpu_mb": round(peak_mb, 1),
            "allocated_gpu_mb": round(alloc_mb, 1),
        }

    # ── Training stability ───────────────────────────────────────────────────

    def load_training_history(self, run_name: str) -> dict:
        """Load training history from a run's log.jsonl."""
        log_path = self.results_dir / run_name / "log.jsonl"
        if not log_path.exists():
            return {"train_loss": [], "dev_loss": [], "epochs": []}

        train_loss, dev_loss, epochs = [], [], []
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("kind") == "epoch":
                    epochs.append(rec["epoch"])
                    train_loss.append(rec.get("train_loss", 0.0))
                    dev_loss.append(rec.get("dev_loss", 0.0))

        return {"train_loss": train_loss, "dev_loss": dev_loss, "epochs": epochs}

    # ── Qualitative examples ─────────────────────────────────────────────────

    @torch.no_grad()
    def collect_examples(
        self,
        model,
        dataloader,
        device: torch.device,
        n_examples: int = 20,
    ) -> list[dict]:
        """Collect side-by-side reference vs hypothesis examples."""
        model.eval()
        examples: list[dict] = []

        for batch in dataloader:
            if len(examples) >= n_examples:
                break
            pose = batch["pose"].to(device)
            time_t = batch["time"].to(device)
            pose_mask = batch["pose_mask"].to(device)

            generated = model.generate(pose=pose, time=time_t, pose_mask=pose_mask)

            for ref, hyp, clip_id in zip(
                batch["raw_labels"], generated, batch["clip_ids"]
            ):
                examples.append({
                    "clip_id": clip_id,
                    "reference": ref,
                    "hypothesis": hyp,
                    "exact_match": ref.strip() == hyp.strip(),
                })
                if len(examples) >= n_examples:
                    break

        return examples

    # ── Full comparison run ──────────────────────────────────────────────────

    def compare_models(
        self,
        qwen_model,
        jais_model,
        test_dataloader,
        device: torch.device,
        evaluator=None,
        n_examples: int = 20,
        skip_bertscore: bool = False,
    ) -> dict:
        """Run full comparison between Qwen and JAIS models.

        Parameters
        ----------
        qwen_model : SLTModel
            Loaded Qwen2.5-3B-Instruct model.
        jais_model : SLTModel
            Loaded JAIS-13B model.
        test_dataloader : DataLoader
        device : torch.device
        evaluator : SLTEvaluator, optional
            If None, a new one is created.
        n_examples : int
            Number of qualitative examples to collect.

        Returns
        -------
        dict with keys: "qwen", "jais", "comparison_table"
        """
        from mosl.train.slt_eval import SLTEvaluator
        if evaluator is None:
            evaluator = SLTEvaluator(lang="ar")

        report = {}

        for name, model in [("qwen", qwen_model), ("jais", jais_model)]:
            print(f"\n[ablation] evaluating {name}...")

            # Translation quality metrics
            eval_result = evaluator.evaluate_model(
                model, test_dataloader, device,
                skip_bertscore=skip_bertscore,
            )

            # Speed benchmark
            speed = self.benchmark_speed(model, test_dataloader, device)

            # GPU memory
            mem = self.measure_gpu_memory(model, test_dataloader, device)

            # Qualitative examples
            examples = self.collect_examples(model, test_dataloader, device, n_examples)

            report[name] = {
                "metrics": eval_result["metrics"],
                "speed": speed,
                "memory": mem,
                "examples": examples,
                "n_samples": eval_result["n_samples"],
            }

        # Build comparison table
        report["comparison_table"] = self._build_comparison_table(
            report["qwen"]["metrics"],
            report["jais"]["metrics"],
            report["qwen"]["speed"],
            report["jais"]["speed"],
            report["qwen"]["memory"],
            report["jais"]["memory"],
        )

        return report

    def _build_comparison_table(
        self,
        qwen_metrics: dict,
        jais_metrics: dict,
        qwen_speed: dict,
        jais_speed: dict,
        qwen_mem: dict,
        jais_mem: dict,
    ) -> list[dict]:
        """Build a flat comparison table for display."""
        rows = []

        # Translation quality
        metric_keys = [
            ("bleu", "BLEU-4"),
            ("bleu_1", "BLEU-1"),
            ("bleu_2", "BLEU-2"),
            ("sacrebleu", "SacreBLEU"),
            ("chrf", "ChrF"),
            ("rouge1", "ROUGE-1"),
            ("rouge2", "ROUGE-2"),
            ("rougeL", "ROUGE-L"),
            ("meteor", "METEOR"),
            ("bertscore_f1", "BERTScore F1"),
            ("wer", "WER ↓"),
        ]
        for key, display in metric_keys:
            qval = qwen_metrics.get(key)
            jval = jais_metrics.get(key)
            if qval is None and jval is None:
                continue
            rows.append({
                "metric": display,
                "qwen": qval,
                "jais": jval,
                "winner": (
                    "qwen" if (qval is not None and jval is not None and
                               (qval > jval if key != "wer" else qval < jval))
                    else "jais" if (qval is not None and jval is not None)
                    else "n/a"
                ),
            })

        # Speed
        rows.append({
            "metric": "Latency (ms/batch) ↓",
            "qwen": round(qwen_speed.get("latency_ms_mean", 0), 1),
            "jais": round(jais_speed.get("latency_ms_mean", 0), 1),
            "winner": (
                "qwen" if qwen_speed.get("latency_ms_mean", 0) <
                          jais_speed.get("latency_ms_mean", 0)
                else "jais"
            ),
        })
        rows.append({
            "metric": "Tokens/sec ↑",
            "qwen": round(qwen_speed.get("tokens_per_sec", 0), 1),
            "jais": round(jais_speed.get("tokens_per_sec", 0), 1),
            "winner": (
                "qwen" if qwen_speed.get("tokens_per_sec", 0) >
                          jais_speed.get("tokens_per_sec", 0)
                else "jais"
            ),
        })

        # Memory
        rows.append({
            "metric": "Peak GPU (MB) ↓",
            "qwen": qwen_mem.get("peak_gpu_mb", 0),
            "jais": jais_mem.get("peak_gpu_mb", 0),
            "winner": (
                "qwen" if qwen_mem.get("peak_gpu_mb", 0) <
                          jais_mem.get("peak_gpu_mb", 0)
                else "jais"
            ),
        })

        return rows

    # ── Persistence ──────────────────────────────────────────────────────────

    @staticmethod
    def save_report(report: dict, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[ablation] report saved to {path}")

    # ── Visualisation ────────────────────────────────────────────────────────

    @staticmethod
    def plot_comparison(report: dict, out_dir: str = "outputs/") -> None:
        """Generate comparison plots and save to out_dir."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # ── 1. Metric bar chart ──────────────────────────────────────────────
        table = report.get("comparison_table", [])
        quality_metrics = [
            r for r in table
            if r["metric"] not in ("Latency (ms/batch) ↓", "Tokens/sec ↑", "Peak GPU (MB) ↓")
            and r["qwen"] is not None and r["jais"] is not None
        ]
        if quality_metrics:
            labels = [r["metric"] for r in quality_metrics]
            qwen_vals = [r["qwen"] for r in quality_metrics]
            jais_vals = [r["jais"] for r in quality_metrics]

            x = np.arange(len(labels))
            width = 0.35
            fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.2), 5))
            bars1 = ax.bar(x - width / 2, qwen_vals, width, label="Qwen2.5-3B-Instruct",
                           color="#4C72B0", alpha=0.85)
            bars2 = ax.bar(x + width / 2, jais_vals, width, label="JAIS-13B",
                           color="#DD8452", alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
            ax.set_ylabel("Score")
            ax.set_title("Translation Quality: Qwen2.5-3B-Instruct vs JAIS-13B")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(out_path / "ablation_quality_comparison.png", dpi=150)
            plt.close()

        # ── 2. Training curves ───────────────────────────────────────────────
        for name in ("qwen", "jais"):
            hist = report.get(name, {}).get("training_history", {})
            if hist.get("epochs"):
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                axes[0].plot(hist["epochs"], hist["train_loss"], label="Train Loss")
                axes[0].set_xlabel("Epoch")
                axes[0].set_ylabel("Loss")
                axes[0].set_title(f"{name.upper()} — Training Loss")
                axes[0].grid(alpha=0.3)

                axes[1].plot(hist["epochs"], hist["dev_loss"], label="Dev Loss",
                             color="orange")
                axes[1].set_xlabel("Epoch")
                axes[1].set_ylabel("Loss")
                axes[1].set_title(f"{name.upper()} — Dev Loss")
                axes[1].grid(alpha=0.3)

                plt.tight_layout()
                plt.savefig(out_path / f"{name}_training_curves.png", dpi=150)
                plt.close()

        # ── 3. Speed & memory radar ──────────────────────────────────────────
        speed_metrics = [
            r for r in table
            if r["metric"] in ("Latency (ms/batch) ↓", "Tokens/sec ↑", "Peak GPU (MB) ↓")
            and r["qwen"] is not None and r["jais"] is not None
        ]
        if speed_metrics:
            labels_s = [r["metric"] for r in speed_metrics]
            qwen_s = [r["qwen"] for r in speed_metrics]
            jais_s = [r["jais"] for r in speed_metrics]

            x = np.arange(len(labels_s))
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(x - 0.2, qwen_s, 0.4, label="Qwen2.5-3B-Instruct", color="#4C72B0")
            ax.bar(x + 0.2, jais_s, 0.4, label="JAIS-13B", color="#DD8452")
            ax.set_xticks(x)
            ax.set_xticklabels(labels_s, fontsize=9)
            ax.set_title("Speed & Memory Comparison")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(out_path / "ablation_speed_memory.png", dpi=150)
            plt.close()

        print(f"[ablation] plots saved to {out_path}/")

    @staticmethod
    def print_comparison_table(report: dict) -> None:
        """Print a formatted comparison table to stdout."""
        table = report.get("comparison_table", [])
        if not table:
            print("No comparison table available.")
            return

        col_w = 28
        print("\n" + "=" * (col_w + 20 + 20 + 10))
        print(f"{'Metric':<{col_w}} {'Qwen2.5-3B':>18} {'JAIS-13B':>18} {'Winner':>8}")
        print("=" * (col_w + 20 + 20 + 10))
        for row in table:
            q = f"{row['qwen']:.4f}" if isinstance(row["qwen"], float) else str(row["qwen"])
            j = f"{row['jais']:.4f}" if isinstance(row["jais"], float) else str(row["jais"])
            print(f"{row['metric']:<{col_w}} {q:>18} {j:>18} {row['winner']:>8}")
        print("=" * (col_w + 20 + 20 + 10))
