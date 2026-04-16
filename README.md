# LoopGuard

**Agentic pipeline integrity monitoring. Catch model collapse before it reaches production.**

---

## The problem

When agents generate training data → that data fine-tunes models → those models power agents → those agents generate more data, you've built a closed epistemic system. Closed epistemic systems do one thing reliably: they amplify whatever biases exist at initialization while making those errors progressively harder to detect — because your *evaluation models* are drifting too.

"Data contamination" undersells it. The real problem is **epistemic integrity across the entire agentic loop**.

The failure modes are well-understood in ML theory. What doesn't exist is production tooling that catches them continuously, with actionable signals rather than academic metrics.

## Failure modes LoopGuard detects

| Failure mode | Description |
|---|---|
| **Contamination drift** | Training batch self-generation ratio rising across generations |
| **Distributional collapse** | Synthetic data converges toward high-probability outputs; tail coverage lost |
| **Reward hacking** | Quality scorer inflates while external task metrics flatline or fall |
| **Evaluation circularity** | Eval model is correlated with the training data it's scoring |

## Quickstart

```python
from loopguard import LoopGuard

lg = LoopGuard(config={"backend": "sqlite", "db_path": "loopguard.db"})

# Instrument your data pipeline
lg.track(sample, source="agent", model_id="qwen2.5-1.5b", generation=3)

# Audit a completed training run
report = lg.audit(run_id="run-abc123")
print(report.integrity_score)   # 0.0 (clean) → 1.0 (critical)
print(report.flags)             # list of triggered detectors with recommendations
```

## Installation

```bash
pip install loopguard
```

Requires Python 3.10+.

## Architecture

```
loopguard/
├── core/
│   ├── sample.py       # SampleRecord — provenance schema for every training sample
│   └── lineage.py      # LineageStore — SQLite/Postgres ancestry graph
├── detectors/
│   ├── contamination.py    # self-generation ratio tracking
│   ├── collapse.py         # semantic coverage volume + centroid shift
│   ├── reward_hacking.py   # scorer calibration vs external metric
│   └── circularity.py      # eval/train distributional overlap
├── audit.py            # IntegrityAudit — runs all detectors, returns structured report
├── holdout.py          # HoldoutManager — lineage-aware train/eval splits
└── api.py              # LoopGuard — main entry point
testbed/
├── pipeline.py         # reference agentic fine-tuning loop (Qwen2.5-1.5B + LoRA)
└── tasks/
    └── sql_generation.py   # SQL generation task with ground-truth evaluation
```

## Testbed

The `testbed/` directory contains a reference agentic fine-tuning loop you can run to observe pipeline integrity degradation in a controlled setting. Uses Qwen2.5-1.5B with LoRA fine-tuning on SQL generation, where ground truth is binary (query executes and returns the correct result).

```bash
# Run 5 generations and observe collapse
python -m testbed.pipeline --generations 5 --task sql_generation

# Audit the results
loopguard audit --run-id <run-id>
```

## Status

Early development. Weeks 1–2 of a [12-week build plan](plan.html).

- [x] Project structure
- [ ] Testbed pipeline (Week 1)
- [ ] Data lineage tracking (Week 2)
- [ ] Contamination detector (Week 3)
- [ ] Distributional collapse detector (Week 4)
- [ ] Reward hacking detector (Week 5)
- [ ] Evaluation circularity detector (Week 6)
- [ ] SDK + PyPI release (Week 9)

## License

Apache 2.0
