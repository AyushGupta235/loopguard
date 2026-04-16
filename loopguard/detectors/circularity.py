"""
Evaluation circularity detector — Week 6.

Flags when the model you're using to evaluate fine-tuning runs is correlated
with the training data it's scoring. This causes overoptimistic eval scores —
the eval model scores highly what it was trained to produce.

Metric: nearest-neighbor overlap between:
  - A proxy dataset representing the eval model's training distribution
  - Your training batch embeddings (reused from the collapse detector)

When overlap is high, eval scores from that model are unreliable for this batch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from loopguard.detectors.collapse import CollapseDetector


@dataclass
class CircularityResult:
    run_id: str
    generation: int
    eval_model_id: str
    overlap_score: float      # [0, 1] — fraction of training samples with a close eval-model neighbor
    flagged: bool
    recommendation: str = ""

    @property
    def severity(self) -> str:
        if self.overlap_score < 0.2:
            return "ok"
        if self.overlap_score < 0.5:
            return "warning"
        return "critical"


class CircularityDetector:
    """
    Detects distributional overlap between an eval model's training data and
    the current training batch.

    Args:
        collapse_detector: Reuses the same encoder for consistency with Week 4 embeddings.
        overlap_threshold: Overlap score above which to flag. Default: 0.3.
        nn_threshold: Cosine similarity above which two samples are "neighbors". Default: 0.85.
    """

    def __init__(
        self,
        collapse_detector: CollapseDetector | None = None,
        overlap_threshold: float = 0.3,
        nn_threshold: float = 0.85,
    ) -> None:
        self.collapse_detector = collapse_detector or CollapseDetector()
        self.overlap_threshold = overlap_threshold
        self.nn_threshold = nn_threshold

    def score(
        self,
        training_texts: list[str],
        eval_model_proxy_texts: list[str],
        run_id: str,
        generation: int,
        eval_model_id: str,
    ) -> CircularityResult:
        """
        Args:
            training_texts: Text samples from the training batch.
            eval_model_proxy_texts: Representative samples from the eval model's
                training distribution (e.g. a public dataset for the model family).
            eval_model_id: Identifier for the eval model being checked.
        """
        train_embeddings = self.collapse_detector.embed(training_texts)
        eval_embeddings = self.collapse_detector.embed(eval_model_proxy_texts)

        overlap_score = self._nearest_neighbor_overlap(train_embeddings, eval_embeddings)
        flagged = overlap_score > self.overlap_threshold

        recommendation = self._recommend(overlap_score, eval_model_id, flagged)

        return CircularityResult(
            run_id=run_id,
            generation=generation,
            eval_model_id=eval_model_id,
            overlap_score=overlap_score,
            flagged=flagged,
            recommendation=recommendation,
        )

    def _nearest_neighbor_overlap(
        self, train_emb: np.ndarray, eval_emb: np.ndarray
    ) -> float:
        """
        Fraction of training samples that have at least one near-neighbor
        in the eval model proxy distribution.
        """
        # Normalize both
        train_norm = train_emb / (np.linalg.norm(train_emb, axis=1, keepdims=True) + 1e-12)
        eval_norm = eval_emb / (np.linalg.norm(eval_emb, axis=1, keepdims=True) + 1e-12)

        # For each training sample, find max cosine sim to any eval proxy sample
        # Batch matrix multiply to keep this efficient
        batch_size = 256
        overlapping = 0
        for i in range(0, len(train_norm), batch_size):
            batch = train_norm[i : i + batch_size]
            sims = batch @ eval_norm.T  # (batch, n_eval)
            max_sims = sims.max(axis=1)
            overlapping += int((max_sims >= self.nn_threshold).sum())

        return overlapping / len(train_norm)

    def _recommend(self, overlap: float, eval_model_id: str, flagged: bool) -> str:
        if not flagged:
            return f"Eval model {eval_model_id!r} shows acceptable distributional separation from training data."
        return (
            f"Eval model {eval_model_id!r} shares {overlap:.1%} distributional overlap "
            f"with your training batch (threshold: {self.overlap_threshold:.1%}). "
            "Scores from this eval run are likely overoptimistic. "
            "Recommended actions: "
            "(1) replace eval model with one from a different family or training distribution; "
            "(2) use human annotators for this evaluation round; "
            "(3) supplement with rule-based evaluation metrics that don't depend on a model."
        )
