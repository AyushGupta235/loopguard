"""
Reward hacking detector — Week 5.

Detects when the quality scorer starts selecting for its own blind spots
rather than actual quality. The signal: scorer output rises monotonically
across generations while external ground-truth metric stays flat or falls.

Requires both:
  - scorer_scores: per-generation list of quality scores assigned by your scorer
  - external_scores: per-generation list of ground-truth quality metrics
    (task success rate, execution accuracy, etc.)

The detector flags trend divergence, not just threshold breach — hacking
compounds at 2-3% per generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class GenerationScores:
    generation: int
    scorer_mean: float
    scorer_std: float
    external_mean: float
    external_std: float
    sample_count: int


@dataclass
class RewardHackingResult:
    run_id: str
    correlation: float          # Pearson r between scorer and external metric
    correlation_pvalue: float
    scorer_trend_slope: float   # positive = scorer inflating
    external_trend_slope: float # near-zero or negative when hacking
    divergence_detected: bool
    flagged: bool
    per_generation: list[GenerationScores] = field(default_factory=list)
    recommendation: str = ""

    @property
    def severity(self) -> str:
        if not self.flagged:
            return "ok"
        if self.divergence_detected and self.correlation < 0.3:
            return "critical"
        return "warning"


class RewardHackingDetector:
    """
    Tracks calibration between a quality scorer and external ground truth.

    Args:
        correlation_threshold: Pearson r below which to flag scorer drift.
        divergence_threshold: Min slope difference to flag divergence.
    """

    def __init__(
        self,
        correlation_threshold: float = 0.6,
        divergence_threshold: float = 0.02,
    ) -> None:
        self.correlation_threshold = correlation_threshold
        self.divergence_threshold = divergence_threshold

    def score(
        self,
        run_id: str,
        scorer_scores_by_gen: dict[int, list[float]],
        external_scores_by_gen: dict[int, list[float]],
    ) -> RewardHackingResult:
        """
        Args:
            run_id: Pipeline run identifier.
            scorer_scores_by_gen: {generation: [score, ...]} from your quality scorer.
            external_scores_by_gen: {generation: [score, ...]} from ground truth.
        """
        generations = sorted(
            set(scorer_scores_by_gen) & set(external_scores_by_gen)
        )
        if len(generations) < 2:
            raise ValueError("Need at least 2 generations to detect hacking trend.")

        per_gen = []
        scorer_means = []
        external_means = []

        for gen in generations:
            s = np.array(scorer_scores_by_gen[gen])
            e = np.array(external_scores_by_gen[gen])
            per_gen.append(GenerationScores(
                generation=gen,
                scorer_mean=float(s.mean()),
                scorer_std=float(s.std()),
                external_mean=float(e.mean()),
                external_std=float(e.std()),
                sample_count=len(s),
            ))
            scorer_means.append(float(s.mean()))
            external_means.append(float(e.mean()))

        # Correlation between scorer and external means across generations
        r, p = stats.pearsonr(scorer_means, external_means)

        # Linear trend slopes
        x = np.arange(len(generations), dtype=float)
        scorer_slope = float(np.polyfit(x, scorer_means, 1)[0])
        external_slope = float(np.polyfit(x, external_means, 1)[0])

        # Divergence: scorer rising while external flat/falling
        divergence = (
            scorer_slope > self.divergence_threshold
            and external_slope < self.divergence_threshold / 2
        )

        flagged = float(r) < self.correlation_threshold or divergence
        recommendation = self._recommend(float(r), scorer_slope, external_slope, divergence, flagged)

        return RewardHackingResult(
            run_id=run_id,
            correlation=float(r),
            correlation_pvalue=float(p),
            scorer_trend_slope=scorer_slope,
            external_trend_slope=external_slope,
            divergence_detected=divergence,
            flagged=flagged,
            per_generation=per_gen,
            recommendation=recommendation,
        )

    def _recommend(
        self,
        r: float,
        scorer_slope: float,
        external_slope: float,
        divergence: bool,
        flagged: bool,
    ) -> str:
        if not flagged:
            return "Scorer calibration looks healthy."
        parts = [f"Scorer-external correlation: {r:.2f} (threshold: {self.correlation_threshold:.2f})."]
        if divergence:
            parts.append(
                f"Scorer is rising ({scorer_slope:+.3f}/gen) while external metric "
                f"is flat/falling ({external_slope:+.3f}/gen) — classic reward hacking signal."
            )
        parts.append(
            "Recommended actions: "
            "(1) retrain or replace your quality scorer on held-out human annotations; "
            "(2) audit which features the scorer is optimizing for (use SHAP/LIME on high-scoring samples); "
            "(3) reduce the weight of scorer feedback in sample selection."
        )
        return " ".join(parts)
