#!/usr/bin/env bash
# Run this once to initialize git and push to GitHub.
# Usage: bash init_repo.sh

set -e

cd "$(dirname "$0")"

git init
git add .
git commit -m "Initial commit: LoopGuard boilerplate

Agentic pipeline integrity monitoring — catches contamination drift,
distributional collapse, reward hacking, and evaluation circularity
in agentic fine-tuning loops.

- loopguard/ — core library (SampleRecord, LineageStore, 4 detectors, IntegrityAudit, HoldoutManager)
- testbed/ — reference Qwen2.5-1.5B LoRA pipeline on SQL generation
- tests/ — unit tests for lineage store and contamination detector"

gh repo create loopguard \
  --public \
  --description "Agentic pipeline integrity monitoring — catch model collapse before it reaches production" \
  --source=. \
  --remote=origin \
  --push

echo ""
echo "Done. Repo live at: https://github.com/$(gh api user --jq .login)/loopguard"
