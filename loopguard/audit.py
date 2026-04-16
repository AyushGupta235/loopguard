"""
IntegrityAudit — runs all detectors and returns a structured report.

This is the primary API surface for evaluating a completed training run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from loopguard.core.lineage import LineageStore
from loopguard.detectors.collapse import CollapseDetector, CollapseResult
from loopguard.detectors.contamination import ContaminationDetector, ContaminationResult
from loopguard.detectors.reward_hacking import RewardHackingDetector, RewardHackingResult
from loopguard.detectors.circularity import CircularityDetector, CircularityResult


SEVERITY_WEIGHTS = {"ok": 0.0, "warning": 0.5, "critical": 1.0}


@dataclass
class AuditReport:
    run_id: str
    generation: int
    integrity_score: float          # 0.0 (clean) → 1.0 (critical)
    flags: list[str]                # human-readable flag messages
    contamination: ContaminationResult | None = None
    collapse: CollapseResult | None = None
    reward_hacking: RewardHackingResult | None = None
    circularity: CircularityResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "generation": self.generation,
            "integrity_score": self.integrity_score,
            "flags": self.flags,
            "contamination": asdict(self.contamination) if self.contamination else None,
            "collapse": asdict(self.collapse) if self.collapse else None,
            "reward_hacking": asdict(self.reward_hacking) if self.reward_hacking else None,
            "circularity": asdict(self.circularity) if self.circularity else None,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class IntegrityAudit:
    """
    Runs all enabled detectors against a training run and returns an AuditReport.

    Usage:
        store = LineageStore("sqlite:///loopguard.db")
        audit = IntegrityAudit(store=store)
        report = audit.run(run_id="run-abc123", generation=3, texts=batch_texts)
        print(report.integrity_score)
    """

    def __init__(
        self,
        store: LineageStore,
        contamination_threshold: float = 0.3,
        coverage_threshold: float = 0.5,
        correlation_threshold: float = 0.6,
        circularity_threshold: float = 0.3,
    ) -> None:
        self.store = store
        self._contamination = ContaminationDetector(
            store=store, alert_threshold=contamination_threshold
        )
        self._collapse = CollapseDetector(coverage_threshold=coverage_threshold)
        self._reward_hacking = RewardHackingDetector(
            correlation_threshold=correlation_threshold
        )
        self._circularity = CircularityDetector(
            collapse_detector=self._collapse,
            overlap_threshold=circularity_threshold,
        )

    def run(
        self,
        run_id: str,
        generation: int,
        texts: list[str] | None = None,
        scorer_scores_by_gen: dict[int, list[float]] | None = None,
        external_scores_by_gen: dict[int, list[float]] | None = None,
        eval_model_proxy_texts: list[str] | None = None,
        eval_model_id: str | None = None,
    ) -> AuditReport:
        """
        Args:
            run_id: Pipeline run identifier.
            generation: Fine-tuning generation being audited.
            texts: Raw text content of training samples (required for collapse/circularity).
            scorer_scores_by_gen: {gen: [scores]} for reward hacking detection.
            external_scores_by_gen: {gen: [scores]} for reward hacking detection.
            eval_model_proxy_texts: Proxy texts for circularity detection.
            eval_model_id: Identifier for the eval model.
        """
        flags: list[str] = []
        severities: list[float] = []

        # Contamination
        contamination_result = None
        try:
            contamination_result = self._contamination.score(run_id, generation)
            if contamination_result.flagged:
                flags.append(f"[contamination/{contamination_result.severity}] {contamination_result.recommendation}")
            severities.append(SEVERITY_WEIGHTS[contamination_result.severity])
        except ValueError:
            pass  # No samples yet for this generation

        # Distributional collapse
        collapse_result = None
        if texts:
            collapse_result = self._collapse.score(texts, run_id, generation)
            if collapse_result.flagged:
                flags.append(f"[collapse/{collapse_result.severity}] {collapse_result.recommendation}")
            severities.append(SEVERITY_WEIGHTS[collapse_result.severity])

        # Reward hacking
        reward_hacking_result = None
        if scorer_scores_by_gen and external_scores_by_gen:
            try:
                reward_hacking_result = self._reward_hacking.score(
                    run_id, scorer_scores_by_gen, external_scores_by_gen
                )
                if reward_hacking_result.flagged:
                    flags.append(f"[reward_hacking/{reward_hacking_result.severity}] {reward_hacking_result.recommendation}")
                severities.append(SEVERITY_WEIGHTS[reward_hacking_result.severity])
            except ValueError:
                pass

        # Evaluation circularity
        circularity_result = None
        if texts and eval_model_proxy_texts and eval_model_id:
            circularity_result = self._circularity.score(
                texts, eval_model_proxy_texts, run_id, generation, eval_model_id
            )
            if circularity_result.flagged:
                flags.append(f"[circularity/{circularity_result.severity}] {circularity_result.recommendation}")
            severities.append(SEVERITY_WEIGHTS[circularity_result.severity])

        integrity_score = float(np.mean(severities)) if severities else 0.0

        return AuditReport(
            run_id=run_id,
            generation=generation,
            integrity_score=integrity_score,
            flags=flags,
            contamination=contamination_result,
            collapse=collapse_result,
            reward_hacking=reward_hacking_result,
            circularity=circularity_result,
        )


# lazy import to avoid top-level numpy dependency in type stubs
import numpy as np  # noqa: E402
