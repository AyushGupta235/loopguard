"""
Tests for contamination detector.
Constructs synthetic batches with known contamination ratios and verifies accuracy.
"""

from __future__ import annotations

import pytest

from loopguard.core.lineage import LineageStore
from loopguard.core.sample import SampleRecord, SourceType
from loopguard.detectors.contamination import ContaminationDetector


@pytest.fixture
def store(tmp_path) -> LineageStore:
    return LineageStore(f"sqlite:///{tmp_path}/test.db")


def make_sample(
    content: str,
    source: SourceType,
    run_id: str,
    generation: int,
    model_id: str | None = None,
    parent_ids: list[str] | None = None,
) -> SampleRecord:
    return SampleRecord.from_text(
        text=content,
        source=source,
        run_id=run_id,
        generation=generation,
        model_id=model_id or ("model-gen0" if source == SourceType.AGENT else None),
        parent_ids=parent_ids or [],
    )


class TestContaminationDetector:
    def test_clean_batch_scores_zero(self, store: LineageStore) -> None:
        run_id = "test-run-clean"
        for i in range(10):
            store.add(make_sample(f"human sample {i}", SourceType.HUMAN, run_id, 0))

        detector = ContaminationDetector(store, alert_threshold=0.3)
        result = detector.score(run_id, generation=0)

        assert result.contamination_score == 0.0
        assert not result.flagged
        assert result.severity == "ok"

    def test_fully_contaminated_batch(self, store: LineageStore) -> None:
        run_id = "test-run-contaminated"
        for i in range(10):
            store.add(make_sample(
                f"agent sample {i}",
                SourceType.AGENT,
                run_id,
                generation=1,
                model_id="model-gen1",
            ))

        detector = ContaminationDetector(store, threshold=0.0, alert_threshold=0.3)
        result = detector.score(run_id, generation=1)

        assert result.contamination_score == 1.0
        assert result.flagged
        assert result.severity == "critical"

    def test_mixed_batch_ratio(self, store: LineageStore) -> None:
        run_id = "test-run-mixed"
        # 3 agent samples, 7 human samples → 30% contamination
        for i in range(3):
            store.add(make_sample(
                f"agent {i}", SourceType.AGENT, run_id, 1, model_id="model-gen1"
            ))
        for i in range(7):
            store.add(make_sample(f"human {i}", SourceType.HUMAN, run_id, 1))

        detector = ContaminationDetector(store, threshold=0.0, alert_threshold=0.4)
        result = detector.score(run_id, generation=1)

        assert abs(result.contamination_score - 0.3) < 0.01
        assert not result.flagged  # below 0.4 threshold

    def test_rising_trend_detected(self, store: LineageStore) -> None:
        run_id = "test-run-trend"
        # Gen 0: all human (0% contamination)
        for i in range(10):
            store.add(make_sample(f"human g0 {i}", SourceType.HUMAN, run_id, 0))

        # Gen 1: 50% agent
        for i in range(5):
            store.add(make_sample(
                f"agent g1 {i}", SourceType.AGENT, run_id, 1, model_id="m1"
            ))
        for i in range(5):
            store.add(make_sample(f"human g1 {i}", SourceType.HUMAN, run_id, 1))

        # Gen 2: 80% agent
        for i in range(8):
            store.add(make_sample(
                f"agent g2 {i}", SourceType.AGENT, run_id, 2, model_id="m2"
            ))
        for i in range(2):
            store.add(make_sample(f"human g2 {i}", SourceType.HUMAN, run_id, 2))

        detector = ContaminationDetector(store, threshold=0.0, alert_threshold=0.3)
        result = detector.score(run_id, generation=2)

        assert len(result.trend) == 3
        assert result.trend[0] < result.trend[1] < result.trend[2]  # rising
        assert result.flagged
        assert "rising" in result.recommendation.lower()

    def test_no_samples_raises(self, store: LineageStore) -> None:
        detector = ContaminationDetector(store)
        with pytest.raises(ValueError, match="No samples found"):
            detector.score("nonexistent-run", generation=0)
