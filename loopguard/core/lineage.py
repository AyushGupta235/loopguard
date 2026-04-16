"""
LineageStore — persists SampleRecords and answers lineage queries.

Core query: given a batch of samples, what percentage is transitively
self-generated (i.e. descended from a model trained on this lineage)?

Uses SQLite by default. Postgres URI accepted for production deployments.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Integer,
    String,
    Text,
    create_engine,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from loopguard.core.sample import SampleRecord, SourceType


class Base(DeclarativeBase):
    pass


class SampleRow(Base):
    __tablename__ = "samples"

    content_hash = Column(String(64), primary_key=True)
    id = Column(String(36), nullable=False)
    source = Column(String(32), nullable=False)
    run_id = Column(String(128), nullable=False, index=True)
    generation = Column(Integer, nullable=False)
    model_id = Column(String(256))
    model_version = Column(String(256))
    parent_ids_json = Column(Text, default="[]")  # JSON list of content_hashes
    task = Column(String(128))
    domain = Column(String(128))
    created_at = Column(DateTime(timezone=True), nullable=False)
    extra_json = Column(Text, default="{}")


class LineageStore:
    """
    Persist and query training sample provenance.

    Usage:
        store = LineageStore("sqlite:///loopguard.db")
        store.add(sample_record)
        ratio = store.self_generation_ratio(batch_hashes, run_id="run-abc")
    """

    def __init__(self, db_url: str = "sqlite:///loopguard.db") -> None:
        self.engine = create_engine(db_url, echo=False)
        Base.metadata.create_all(self.engine)
        self._Session = sessionmaker(self.engine)

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def add(self, record: SampleRecord) -> None:
        with self._Session() as session:
            row = SampleRow(
                content_hash=record.content_hash,
                id=str(record.id),
                source=record.source.value,
                run_id=record.run_id,
                generation=record.generation,
                model_id=record.model_id,
                model_version=record.model_version,
                parent_ids_json=json.dumps(record.parent_ids),
                task=record.task,
                domain=record.domain,
                created_at=record.created_at,
                extra_json=json.dumps(record.extra),
            )
            session.merge(row)  # upsert on content_hash
            session.commit()

    def add_batch(self, records: list[SampleRecord]) -> None:
        for record in records:
            self.add(record)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def get(self, content_hash: str) -> SampleRecord | None:
        with self._Session() as session:
            row = session.get(SampleRow, content_hash)
            if row is None:
                return None
            return self._row_to_record(row)

    def get_run(self, run_id: str) -> list[SampleRecord]:
        with self._Session() as session:
            rows = session.scalars(
                select(SampleRow).where(SampleRow.run_id == run_id)
            ).all()
            return [self._row_to_record(r) for r in rows]

    def get_generation(self, run_id: str, generation: int) -> list[SampleRecord]:
        with self._Session() as session:
            rows = session.scalars(
                select(SampleRow).where(
                    SampleRow.run_id == run_id,
                    SampleRow.generation == generation,
                )
            ).all()
            return [self._row_to_record(r) for r in rows]

    # ------------------------------------------------------------------
    # Lineage queries
    # ------------------------------------------------------------------

    def ancestors(self, content_hash: str) -> set[str]:
        """Return the full set of ancestor content_hashes (transitive closure)."""
        visited: set[str] = set()
        queue: deque[str] = deque([content_hash])
        while queue:
            current = queue.popleft()
            if current in visited:
                continue
            visited.add(current)
            record = self.get(current)
            if record is not None:
                for parent in record.parent_ids:
                    if parent not in visited:
                        queue.append(parent)
        visited.discard(content_hash)  # don't count the sample itself
        return visited

    def compute_self_generation_ratio(
        self, batch_hashes: list[str], lineage_run_id: str
    ) -> float:
        """
        What fraction of batch_hashes are transitively self-generated?

        A sample is self-generated if it was produced by a model that was trained
        on samples from the same run lineage (lineage_run_id).
        """
        if not batch_hashes:
            return 0.0

        self_generated = 0
        for content_hash in batch_hashes:
            record = self.get(content_hash)
            if record is None:
                continue
            if record.source == SourceType.AGENT and record.run_id == lineage_run_id:
                self_generated += 1
                continue
            # Check transitive ancestors
            for ancestor_hash in self.ancestors(content_hash):
                ancestor = self.get(ancestor_hash)
                if (
                    ancestor is not None
                    and ancestor.source == SourceType.AGENT
                    and ancestor.run_id == lineage_run_id
                ):
                    self_generated += 1
                    break

        return self_generated / len(batch_hashes)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _row_to_record(self, row: SampleRow) -> SampleRecord:
        return SampleRecord(
            id=row.id,  # type: ignore[arg-type]
            content_hash=row.content_hash,
            source=SourceType(row.source),
            run_id=row.run_id,
            generation=row.generation,
            model_id=row.model_id,
            model_version=row.model_version,
            parent_ids=json.loads(row.parent_ids_json or "[]"),
            task=row.task,
            domain=row.domain,
            created_at=row.created_at,
            extra=json.loads(row.extra_json or "{}"),
        )
