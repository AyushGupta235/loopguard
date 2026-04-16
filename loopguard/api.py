"""
LoopGuard — main entry point.

Thin facade over LineageStore + IntegrityAudit that provides the public API:
    lg = LoopGuard(config)
    lg.track(sample)
    report = lg.audit(run_id, generation)
"""

from __future__ import annotations

from typing import Any

from loopguard.audit import AuditReport, IntegrityAudit
from loopguard.core.lineage import LineageStore
from loopguard.core.sample import SampleRecord, SourceType
from loopguard.holdout import HoldoutManager


class LoopGuard:
    """
    Main entry point for LoopGuard.

    Args:
        config: Configuration dict. Keys:
            - backend: "sqlite" (default) or a SQLAlchemy-compatible DB URL.
            - db_path: Path for SQLite file (default: loopguard.db).
            - contamination_threshold: Default 0.3.
            - coverage_threshold: Default 0.5.
            - correlation_threshold: Default 0.6.
            - circularity_threshold: Default 0.3.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        backend = cfg.get("backend", "sqlite")
        if backend == "sqlite":
            db_url = f"sqlite:///{cfg.get('db_path', 'loopguard.db')}"
        else:
            db_url = backend  # treat as full SQLAlchemy URL

        self.store = LineageStore(db_url)
        self._audit = IntegrityAudit(
            store=self.store,
            contamination_threshold=cfg.get("contamination_threshold", 0.3),
            coverage_threshold=cfg.get("coverage_threshold", 0.5),
            correlation_threshold=cfg.get("correlation_threshold", 0.6),
            circularity_threshold=cfg.get("circularity_threshold", 0.3),
        )

    def track(self, sample: SampleRecord) -> None:
        """Persist a sample record to the lineage store."""
        self.store.add(sample)

    def track_batch(self, samples: list[SampleRecord]) -> None:
        """Persist a batch of sample records."""
        self.store.add_batch(samples)

    def audit(
        self,
        run_id: str,
        generation: int,
        texts: list[str] | None = None,
        scorer_scores_by_gen: dict[int, list[float]] | None = None,
        external_scores_by_gen: dict[int, list[float]] | None = None,
        eval_model_proxy_texts: list[str] | None = None,
        eval_model_id: str | None = None,
    ) -> AuditReport:
        """Run all enabled detectors and return an AuditReport."""
        return self._audit.run(
            run_id=run_id,
            generation=generation,
            texts=texts,
            scorer_scores_by_gen=scorer_scores_by_gen,
            external_scores_by_gen=external_scores_by_gen,
            eval_model_proxy_texts=eval_model_proxy_texts,
            eval_model_id=eval_model_id,
        )

    def holdout_manager(self, audit_path: str = "holdout_audit.jsonl") -> HoldoutManager:
        """Return a HoldoutManager backed by this instance's lineage store."""
        return HoldoutManager(store=self.store, audit_path=audit_path)
