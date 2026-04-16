"""
Tests for LineageStore and SampleRecord.
"""

from __future__ import annotations

import pytest

from loopguard.core.lineage import LineageStore
from loopguard.core.sample import SampleRecord, SourceType


@pytest.fixture
def store(tmp_path) -> LineageStore:
    return LineageStore(f"sqlite:///{tmp_path}/test.db")


class TestSampleRecord:
    def test_from_text_hashes_content(self) -> None:
        s1 = SampleRecord.from_text("hello", source=SourceType.HUMAN, run_id="r1", generation=0)
        s2 = SampleRecord.from_text("hello", source=SourceType.HUMAN, run_id="r1", generation=0)
        assert s1.content_hash == s2.content_hash

    def test_different_content_different_hash(self) -> None:
        s1 = SampleRecord.from_text("hello", source=SourceType.HUMAN, run_id="r1", generation=0)
        s2 = SampleRecord.from_text("world", source=SourceType.HUMAN, run_id="r1", generation=0)
        assert s1.content_hash != s2.content_hash

    def test_agent_requires_model_id(self) -> None:
        with pytest.raises(ValueError, match="model_id"):
            SampleRecord.from_text(
                "x", source=SourceType.AGENT, run_id="r1", generation=1, model_id=None
            )

    def test_immutable(self) -> None:
        s = SampleRecord.from_text("x", source=SourceType.HUMAN, run_id="r1", generation=0)
        with pytest.raises(Exception):
            s.run_id = "other"  # type: ignore[misc]


class TestLineageStore:
    def test_add_and_get(self, store: LineageStore) -> None:
        s = SampleRecord.from_text("hello", source=SourceType.HUMAN, run_id="r1", generation=0)
        store.add(s)
        retrieved = store.get(s.content_hash)
        assert retrieved is not None
        assert retrieved.content_hash == s.content_hash
        assert retrieved.source == SourceType.HUMAN

    def test_get_run(self, store: LineageStore) -> None:
        for i in range(5):
            store.add(SampleRecord.from_text(
                f"sample {i}", source=SourceType.HUMAN, run_id="r1", generation=0
            ))
        store.add(SampleRecord.from_text(
            "other run", source=SourceType.HUMAN, run_id="r2", generation=0
        ))
        results = store.get_run("r1")
        assert len(results) == 5

    def test_ancestors_empty_for_root(self, store: LineageStore) -> None:
        s = SampleRecord.from_text("root", source=SourceType.HUMAN, run_id="r1", generation=0)
        store.add(s)
        ancestors = store.ancestors(s.content_hash)
        assert len(ancestors) == 0

    def test_ancestors_transitive(self, store: LineageStore) -> None:
        s0 = SampleRecord.from_text("root", source=SourceType.HUMAN, run_id="r1", generation=0)
        s1 = SampleRecord.from_text(
            "child",
            source=SourceType.AGENT,
            run_id="r1",
            generation=1,
            model_id="m1",
            parent_ids=[s0.content_hash],
        )
        s2 = SampleRecord.from_text(
            "grandchild",
            source=SourceType.AGENT,
            run_id="r1",
            generation=2,
            model_id="m2",
            parent_ids=[s1.content_hash],
        )
        store.add_batch([s0, s1, s2])

        ancestors = store.ancestors(s2.content_hash)
        assert s0.content_hash in ancestors
        assert s1.content_hash in ancestors
        assert s2.content_hash not in ancestors  # doesn't include self

    def test_self_generation_ratio_all_human(self, store: LineageStore) -> None:
        samples = [
            SampleRecord.from_text(f"h{i}", source=SourceType.HUMAN, run_id="r1", generation=0)
            for i in range(5)
        ]
        store.add_batch(samples)
        ratio = store.compute_self_generation_ratio(
            [s.content_hash for s in samples], lineage_run_id="r1"
        )
        assert ratio == 0.0

    def test_self_generation_ratio_all_agent(self, store: LineageStore) -> None:
        samples = [
            SampleRecord.from_text(
                f"a{i}", source=SourceType.AGENT, run_id="r1", generation=1, model_id="m1"
            )
            for i in range(5)
        ]
        store.add_batch(samples)
        ratio = store.compute_self_generation_ratio(
            [s.content_hash for s in samples], lineage_run_id="r1"
        )
        assert ratio == 1.0
