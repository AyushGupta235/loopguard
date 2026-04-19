# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LoopGuard is a production monitoring layer for agentic fine-tuning pipelines — those where agents generate training data → models train on it → agents use updated models → repeat. This creates closed epistemic loops that amplify errors invisibly.

The core problem: contamination drift, distributional collapse, reward hacking, and evaluation circularity. These failure modes are well-understood in theory but lack production tooling with actionable signals.

See `plan.html` for the 12-week build timeline and detailed phase breakdown.

## Architecture

```
loopguard/
├── core/
│   ├── sample.py       # SampleRecord — provenance schema (source type, generation, parents)
│   └── lineage.py      # LineageStore — SQL persistence + ancestry graph queries
├── detectors/
│   ├── contamination.py    # Self-generation ratio tracking
│   ├── collapse.py         # Semantic coverage volume + centroid shift
│   ├── reward_hacking.py   # Scorer calibration vs external metric
│   └── circularity.py      # Eval/train distributional overlap
├── audit.py            # IntegrityAudit — runs all detectors, returns AuditReport
├── holdout.py          # HoldoutManager — lineage-aware train/eval splits
├── api.py              # LoopGuard — main entry point (track, audit, holdout_manager)
└── cli.py              # Command-line interface

testbed/                # Reference agentic fine-tuning loop (Qwen2.5-0.5B + LoRA)
├── pipeline.py         # Main loop: generate → score → track → fine-tune → repeat
├── data.py             # Load Spider SQL generation task
└── tasks/
    └── sql_generation.py   # SQLEvaluator, ground-truth evaluation
```

## Data Flow

1. **Sample Tracking**: Agentic pipeline produces outputs → wrapped in `SampleRecord` (source, generation, model_id, parent_ids) → persisted via `lg.track(sample)`
2. **Lineage Graph**: `LineageStore` builds ancestor chain for each sample; enables queries like "% self-generated in this batch"
3. **Audit**: `lg.audit(run_id, generation, ...)` runs all detectors in parallel; each reads lineage + optional metadata (texts, scores, eval model proxy)
4. **Report**: `AuditReport` contains structured results per detector, severity flags, composite integrity score (0.0 clean → 1.0 critical)

Key: the **lineage graph is the data layer**. All detectors depend on accurate `SampleRecord` ancestry chains.

## Common Development Commands

### Setup
```bash
pip install -e ".[testbed,dev]"      # Install with all optional dependencies
```

### Run the reference testbed (weeks 1-2 complete)
```bash
python -m testbed.pipeline --run-id my-run --generations 5 --task sql_generation
# Generates ~5 generations of SQL fine-tuning, emits SampleRecords to SQLite
# Check loopguard.db for stored lineage
```

### Lint and type-check
```bash
ruff check .           # Check code style (E, F, I, UP rules)
ruff format .          # Auto-format
mypy loopguard         # Type checking
```

### Run tests
```bash
pytest                 # All tests in tests/
pytest tests/test_contamination.py -v
pytest tests/test_lineage.py::test_ancestry_chain -v
pytest --cov=loopguard --cov-report=html  # Coverage report
```

### Audit a completed run
```bash
loopguard audit --run-id my-run --generation 3
# Produces JSON audit report to stdout
```

## Development Phases (from plan.html)

The 12-week plan breaks into four phases:

### Phase 1: Testbed & foundation (Weeks 1-2)
- Week 1: Agentic loop with Qwen2.5-0.5B + LoRA, SQL generation task. Store samples to disk.
- Week 2: `SampleRecord` schema + `LineageStore`. Ability to query "% self-generated in batch".

**Status**: Testbed pipeline complete; lineage tracking implemented. `SampleRecord` extensible by design.

### Phase 2: Core detectors (Weeks 3-6)
- Week 3: Contamination scorer (self-generation ratio over generations)
- Week 4: Distributional collapse (embedding-based coverage volume + variance)
- Week 5: Reward hacking (scorer calibration vs external metric)
- Week 6: Evaluation circularity (eval model ↔ training data overlap)

Each detector: read from lineage store, compute signal, emit structured flag if threshold exceeded.

### Phase 3: Actionability & integration (Weeks 7-9)
- Week 7: `HoldoutManager` — lineage-aware train/eval split enforcement
- Week 8: Recommendation engine (turn audit flags into concrete actions)
- Week 9: Python SDK + integration API (pip-installable, HuggingFace + LangChain hooks)

### Phase 4: Real-world validation & launch (Weeks 10-12)
- Week 10: First external pipeline integration; gather real-world issues
- Week 11: Dashboard + performance hardening
- Week 12: Public launch (open-source core, proprietary hosted layer)

## Key Concepts

### SampleRecord
Immutable record per training sample. Fields:
- `source`: HUMAN, AGENT, EXTERNAL, DERIVED
- `run_id`: Pipeline run identifier
- `generation`: Fine-tuning generation number (0 = seed)
- `model_id`: Model that generated it (if source != HUMAN)
- `parent_ids`: Content hashes of samples this was derived from
- `content_hash`: SHA-256 of raw content (stable identity)

Design principle: extensible. Add detector-specific fields as needed (e.g., `embedding` for collapse detector, `scorer_score` for hacking detector).

### LineageStore
SQLAlchemy-backed (SQLite default, Postgres-compatible). Two main operations:
1. `add(sample)` / `add_batch(samples)` — persist SampleRecord
2. Ancestry queries — compute transitive closure ("what % of this batch is self-generated?")

The store enforces that every sample's `parent_ids` refer to existing samples. Crucial for correctness.

### IntegrityAudit
Runs all enabled detectors in sequence. Constructor takes thresholds for each:
- `contamination_threshold` (default 0.3)
- `coverage_threshold` (default 0.5)
- `correlation_threshold` (default 0.6)
- `circularity_threshold` (default 0.3)

Returns `AuditReport` with:
- Per-detector results (score, threshold, exceeded?)
- List of flags (Detector, severity, message)
- Composite `integrity_score` (0.0 clean → 1.0 critical)

## Testing Strategy

- **Unit tests**: Mock lineage data, test detector logic in isolation (`tests/test_contamination.py`, `tests/test_lineage.py`)
- **Integration tests**: Run testbed pipeline, audit the results, verify detectors catch known signals
- **Ground-truth validation** (per detector):
  - Contamination: construct synthetic batch with known self-gen ratio, verify scorer is accurate
  - Collapse: inject a collapsing batch (high cosine sim), verify coverage shrinks
  - Reward hacking: artificially inflate scorer, verify trend detection flags it
  - Circularity: use eval model with explicit data overlap, verify detector catches it

Test data lives in `tests/` or is generated on-the-fly.

## Configuration

`LoopGuard(config)` accepts:
- `backend`: "sqlite" (default) or SQLAlchemy connection string
- `db_path`: Path to SQLite file (default "loopguard.db")
- Detector thresholds: `contamination_threshold`, `coverage_threshold`, `correlation_threshold`, `circularity_threshold`

Example:
```python
lg = LoopGuard({
    "backend": "sqlite",
    "db_path": "loopguard.db",
    "contamination_threshold": 0.25,
})
```

## Extending the System

### Adding a new detector
1. Create `loopguard/detectors/my_detector.py` with a detector class (follows pattern of existing detectors)
2. Detector reads from `LineageStore` + optional metadata (texts, scores, eval model proxy)
3. Compute signal, emit structured result with score and message
4. Register in `IntegrityAudit.run()` with configurable threshold
5. Write unit + integration tests

### Adding fields to SampleRecord
1. Add field to `SampleRecord` in `loopguard/core/sample.py` (use Pydantic defaults for optional fields)
2. If persistent: add migration for existing schema (or start fresh in dev/test)
3. Update detectors that consume the field
4. Document in CLAUDE.md

## Dependency Notes

- **torch, transformers, peft**: Model inference + LoRA fine-tuning
- **sentence-transformers**: Frozen embeddings for collapse + circularity detectors
- **sqlalchemy**: ORM for lineage store
- **pydantic**: Data validation + serialization
- **scikit-learn, scipy**: Math (PCA, convex hull, correlation)
- **typer, rich**: CLI

Testbed adds: accelerate, bitsandbytes, trl (SFTTrainer), sqlglot (SQL parsing).

## CLI

Main entry point: `loopguard` (from `pyproject.toml` scripts).

```bash
loopguard audit --run-id <run-id> --generation <n>   # Audit a run
loopguard --help                                       # See all commands
```

See `loopguard/cli.py` for command definitions.

## Known Limitations & Future Work

- **Embedding model**: Currently fixed (sentence-transformers/all-MiniLM-L6-v2). Week 10 integration will surface that domain-specific embeddings matter; auto-calibration needed.
- **Performance**: Audit of 100k samples should run in <60s. Embedding step is the bottleneck; profile and optimize if needed.
- **Dashboard**: Weeks 11-12. Currently only CLI + structured JSON output.
- **Hosted backend**: Weeks 9-12. Currently local SQLite only.

## References

- `plan.html`: Detailed 12-week timeline with success criteria per week
- `README.md`: Problem statement, failure modes, quickstart
- `pyproject.toml`: Dependencies, entry points, ruff/mypy config
