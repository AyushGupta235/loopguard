"""
Contamination detector — Week 3.

Measures what fraction of a training batch is transitively self-generated,
and whether that fraction is rising across generations (the dangerous signal).

Contamination score C = (# samples with SGR > threshold) / total samples

A rising C across generations indicates the loop is closing — the pipeline
is increasingly training on its own outputs, which amplifies initialization
biases and degrades tail coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from loopguard.core.lineage import LineageStore
from loopguard.core.sample import SampleRecord


@dataclass
class ContaminationResult:
    run_id: str
    generation: int
    total_samples: int
    contaminated_count: int
    contamination_score: float          # fraction [0, 1]
    self_generation_ratio: float        # weighted average SGR across batch
    threshold: float
    flagged: bool
    trend: list[float] = field(default_factory=list)  # C per generation, oldest first
    recommendation: str = ""

    @property
    def severity(self) -> str:
        if self.contamination_score < 0.2:
            return "ok"
        if self.contamination_score < 0.5:
            return "warning"
        return "critical"


class ContaminationDetector:
    """
    Tracks contamination score per training run and flags rising trends.

    Args:
        store: LineageStore to query provenance from.
        threshold: SGR above which a sample counts as contaminated. Default 0.5.
        alert_threshold: Contamination score above which to flag. Default 0.3.
        trend_window: Number of recent generations to use for trend detection.
    """

    def __init__(
        self,
        store: LineageStore,
        threshold: float = 0.5,
        alert_threshold: float = 0.3,
        trend_window: int = 3,
    ) -> None:
        self.store = store
        self.threshold = threshold
        self.alert_threshold = alert_threshold
        self.trend_window = trend_window

    def score(self, run_id: str, generation: int) -> ContaminationResult:
        samples = self.store.get_generation(run_id, generation)
        if not samples:
            raise ValueError(f"No samples found for run_id={run_id!r}, generation={generation}")

        batch_hashes = [s.content_hash for s in samples]
        contaminated_count = 0
        sgr_sum = 0.0

        for sample in samples:
            sgr = self.store.compute_self_generation_ratio([sample.content_hash], run_id)
            sgr_sum += sgr
            if sgr > self.threshold:
                contaminated_count += 1

        total = len(samples)
        contamination_score = contaminated_count / total
        avg_sgr = sgr_sum / total

        # Build trend across all available generations for this run
        trend = self._build_trend(run_id, up_to_generation=generation)

        flagged = contamination_score > self.alert_threshold
        recommendation = self._recommend(contamination_score, trend, flagged)

        return ContaminationResult(
            run_id=run_id,
            generation=generation,
            total_samples=total,
            contaminated_count=contaminated_count,
            contamination_score=contamination_score,
            self_generation_ratio=avg_sgr,
            threshold=self.threshold,
            flagged=flagged,
            trend=trend,
            recommendation=recommendation,
        )

    def _build_trend(self, run_id: str, up_to_generation: int) -> list[float]:
        trend = []
        for gen in range(0, up_to_generation + 1):
            samples = self.store.get_generation(run_id, gen)
            if not samples:
                continue
            contaminated = sum(
                1
                for s in samples
                if self.store.compute_self_generation_ratio([s.content_hash], run_id)
                > self.threshold
            )
            trend.append(contaminated / len(samples))
        return trend

    def _recommend(
        self, score: float, trend: list[float], flagged: bool
    ) -> str:
        if not flagged:
            return "Contamination within acceptable range."
        rising = len(trend) >= 2 and trend[-1] > trend[-2]
        parts = [
            f"Contamination score {score:.1%} exceeds threshold {self.alert_threshold:.1%}.",
        ]
        if rising:
            parts.append("Score is rising across generations — the loop is closing.")
        parts.append(
            "Recommended actions: "
            "(1) inject human-origin samples to dilute contamination below threshold; "
            "(2) verify lineage tracking is correctly attributing agent-generated samples; "
            "(3) consider pausing generation until contamination drops."
        )
        return " ".join(parts)
