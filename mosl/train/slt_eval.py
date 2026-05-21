"""Evaluation metrics for the SLT pipeline.

Implements all required language generation metrics:
    BLEU        — sacrebleu (corpus-level)
    ROUGE       — rouge-score (R-1, R-2, R-L)
    METEOR      — nltk
    BERTScore   — bert-score
    SacreBLEU   — sacrebleu (sentence-level + corpus-level)
    ChrF        — sacrebleu ChrF
    WER         — jiwer

All metrics are computed against the REAL dataset labels (ground-truth
translations).  No synthetic references are used.

Usage:
    from mosl.train.slt_eval import SLTEvaluator
    evaluator = SLTEvaluator()
    results = evaluator.compute(hypotheses=["أنا"], references=["أنا"])
"""
from __future__ import annotations

import warnings
from typing import Optional

# ---------------------------------------------------------------------------
# Lazy imports — only loaded when actually used
# ---------------------------------------------------------------------------

def _try_import(name: str):
    try:
        import importlib
        return importlib.import_module(name)
    except ImportError:
        return None


class SLTEvaluator:
    """Compute all SLT evaluation metrics.

    Parameters
    ----------
    lang : str
        Language code for BERTScore model selection.
        "ar" for Arabic, "fr" for French, "mul" for multilingual.
    bertscore_model : str, optional
        Override the BERTScore model.  Defaults to a multilingual model.
    """

    def __init__(
        self,
        lang: str = "ar",
        bertscore_model: Optional[str] = None,
    ) -> None:
        self.lang = lang
        self.bertscore_model = bertscore_model or "bert-base-multilingual-cased"
        self._sacrebleu = None
        self._rouge = None
        self._nltk_meteor = None
        self._bertscore = None
        self._jiwer = None

    # ── Lazy loaders ────────────────────────────────────────────────────────

    def _get_sacrebleu(self):
        if self._sacrebleu is None:
            import sacrebleu
            self._sacrebleu = sacrebleu
        return self._sacrebleu

    def _get_rouge(self):
        if self._rouge is None:
            from rouge_score import rouge_scorer
            self._rouge = rouge_scorer
        return self._rouge

    def _get_nltk(self):
        if self._nltk_meteor is None:
            import nltk
            try:
                nltk.data.find("wordnet")
            except LookupError:
                nltk.download("wordnet", quiet=True)
            try:
                nltk.data.find("omw-1.4")
            except LookupError:
                nltk.download("omw-1.4", quiet=True)
            try:
                nltk.data.find("punkt")
            except LookupError:
                nltk.download("punkt", quiet=True)
            self._nltk_meteor = nltk
        return self._nltk_meteor

    def _get_bertscore(self):
        if self._bertscore is None:
            import bert_score
            self._bertscore = bert_score
        return self._bertscore

    def _get_jiwer(self):
        if self._jiwer is None:
            import jiwer
            self._jiwer = jiwer
        return self._jiwer

    # ── Individual metrics ───────────────────────────────────────────────────

    def bleu(self, hypotheses: list[str], references: list[str]) -> dict:
        """Corpus BLEU-1 through BLEU-4 via sacrebleu."""
        sb = self._get_sacrebleu()
        refs_wrapped = [[r] for r in references]
        result = {}
        for n in range(1, 5):
            score = sb.corpus_bleu(
                hypotheses,
                list(zip(*refs_wrapped)),
                smooth_method="exp",
                max_ngram_order=n,
            )
            result[f"bleu_{n}"] = round(score.score, 4)
        result["bleu"] = result["bleu_4"]
        return result

    def sacrebleu(self, hypotheses: list[str], references: list[str]) -> dict:
        """SacreBLEU corpus score (tokenisation-independent)."""
        sb = self._get_sacrebleu()
        refs_wrapped = [references]
        score = sb.corpus_bleu(hypotheses, refs_wrapped)
        return {
            "sacrebleu": round(score.score, 4),
            "sacrebleu_bp": round(score.bp, 4),
            "sacrebleu_ratio": round(score.sys_len / max(score.ref_len, 1), 4),
        }

    def chrf(self, hypotheses: list[str], references: list[str]) -> dict:
        """ChrF++ score via sacrebleu."""
        sb = self._get_sacrebleu()
        refs_wrapped = [references]
        score = sb.corpus_chrf(hypotheses, refs_wrapped)
        return {"chrf": round(score.score, 4)}

    def rouge(self, hypotheses: list[str], references: list[str]) -> dict:
        """ROUGE-1, ROUGE-2, ROUGE-L (F1)."""
        rouge_scorer = self._get_rouge()
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=False
        )
        r1_f, r2_f, rl_f = [], [], []
        for hyp, ref in zip(hypotheses, references):
            scores = scorer.score(ref, hyp)
            r1_f.append(scores["rouge1"].fmeasure)
            r2_f.append(scores["rouge2"].fmeasure)
            rl_f.append(scores["rougeL"].fmeasure)
        return {
            "rouge1": round(sum(r1_f) / max(len(r1_f), 1), 4),
            "rouge2": round(sum(r2_f) / max(len(r2_f), 1), 4),
            "rougeL": round(sum(rl_f) / max(len(rl_f), 1), 4),
        }

    def meteor(self, hypotheses: list[str], references: list[str]) -> dict:
        """METEOR score via NLTK."""
        nltk = self._get_nltk()
        scores = []
        for hyp, ref in zip(hypotheses, references):
            # Tokenise by whitespace for Arabic (no stemmer)
            hyp_toks = hyp.split()
            ref_toks = ref.split()
            try:
                score = nltk.translate.meteor_score.meteor_score(
                    [ref_toks], hyp_toks
                )
            except Exception:
                score = 0.0
            scores.append(score)
        return {"meteor": round(sum(scores) / max(len(scores), 1), 4)}

    def bertscore(
        self,
        hypotheses: list[str],
        references: list[str],
        batch_size: int = 32,
    ) -> dict:
        """BERTScore (P, R, F1) using a multilingual BERT model."""
        bs = self._get_bertscore()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, R, F1 = bs.score(
                hypotheses,
                references,
                model_type=self.bertscore_model,
                lang=self.lang,
                batch_size=batch_size,
                verbose=False,
            )
        return {
            "bertscore_p": round(P.mean().item(), 4),
            "bertscore_r": round(R.mean().item(), 4),
            "bertscore_f1": round(F1.mean().item(), 4),
        }

    def wer(self, hypotheses: list[str], references: list[str]) -> dict:
        """Word Error Rate via jiwer."""
        jiwer = self._get_jiwer()
        try:
            score = jiwer.wer(references, hypotheses)
        except Exception:
            score = float("nan")
        return {"wer": round(score, 4)}

    # ── Full evaluation ──────────────────────────────────────────────────────

    def compute(
        self,
        hypotheses: list[str],
        references: list[str],
        skip_bertscore: bool = False,
        skip_meteor: bool = False,
        skip_wer: bool = False,
    ) -> dict:
        """Compute all metrics.  Returns a flat dict of metric → value.

        Parameters
        ----------
        hypotheses : list[str]
            Model-generated translations.
        references : list[str]
            Ground-truth labels from the dataset.
        skip_bertscore : bool
            Skip BERTScore (slow; requires GPU for reasonable speed).
        """
        assert len(hypotheses) == len(references), (
            f"hypotheses ({len(hypotheses)}) and references ({len(references)}) "
            "must have the same length"
        )
        results = {}

        # BLEU
        try:
            results.update(self.bleu(hypotheses, references))
        except Exception as e:
            results["bleu"] = None
            print(f"[eval] BLEU failed: {e}")

        # SacreBLEU
        try:
            results.update(self.sacrebleu(hypotheses, references))
        except Exception as e:
            results["sacrebleu"] = None
            print(f"[eval] SacreBLEU failed: {e}")

        # ChrF
        try:
            results.update(self.chrf(hypotheses, references))
        except Exception as e:
            results["chrf"] = None
            print(f"[eval] ChrF failed: {e}")

        # ROUGE
        try:
            results.update(self.rouge(hypotheses, references))
        except Exception as e:
            results["rouge1"] = None
            print(f"[eval] ROUGE failed: {e}")

        # METEOR
        if not skip_meteor:
            try:
                results.update(self.meteor(hypotheses, references))
            except Exception as e:
                results["meteor"] = None
                print(f"[eval] METEOR failed: {e}")

        # BERTScore
        if not skip_bertscore:
            try:
                results.update(self.bertscore(hypotheses, references))
            except Exception as e:
                results["bertscore_f1"] = None
                print(f"[eval] BERTScore failed: {e}")

        # WER
        if not skip_wer:
            try:
                results.update(self.wer(hypotheses, references))
            except Exception as e:
                results["wer"] = None
                print(f"[eval] WER failed: {e}")

        return results

    # ── Batch generation + evaluation ────────────────────────────────────────

    @torch.no_grad()
    def evaluate_model(
        self,
        model,
        dataloader,
        device: "torch.device",
        max_batches: Optional[int] = None,
        skip_bertscore: bool = False,
    ) -> dict:
        """Run model inference on a dataloader and compute all metrics.

        Returns:
            {
                "metrics": {...},
                "hypotheses": [...],
                "references": [...],
                "examples": [{"ref": ..., "hyp": ...}, ...]  # first 10
            }
        """
        import torch
        model.eval()
        hypotheses: list[str] = []
        references: list[str] = []

        for i, batch in enumerate(dataloader):
            if max_batches is not None and i >= max_batches:
                break
            pose = batch["pose"].to(device)
            time = batch["time"].to(device)
            pose_mask = batch["pose_mask"].to(device)

            generated = model.generate(
                pose=pose,
                time=time,
                pose_mask=pose_mask,
            )
            hypotheses.extend(generated)
            references.extend(batch["raw_labels"])

        metrics = self.compute(
            hypotheses, references, skip_bertscore=skip_bertscore
        )

        examples = [
            {"ref": r, "hyp": h}
            for r, h in zip(references[:10], hypotheses[:10])
        ]

        return {
            "metrics": metrics,
            "hypotheses": hypotheses,
            "references": references,
            "examples": examples,
            "n_samples": len(hypotheses),
        }


import torch  # noqa: E402 — needed for type hint in evaluate_model
