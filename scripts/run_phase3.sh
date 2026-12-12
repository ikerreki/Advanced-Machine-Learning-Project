#!/usr/bin/env bash
# Phase 3 on a Linux/macOS machine with an NVIDIA GPU: trains the 9 single-task baselines
# (3 tasks x 3 seeds) one after another, then writes the results table.
# Finished runs (results/<name>.json exists) are skipped and interrupted runs resume,
# so after any crash just run this again.
#
# Usage (from the repo root):  bash scripts/run_phase3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export TORCH_HOME="$PWD/cache/torch"
for seed in 0 1 2; do
  for task in seg depth normal; do
    name="single_${task}_seed${seed}"
    if [ -f "results/$name.json" ]; then echo "skip $name (already done)"; continue; fi
    echo "=== $name $(date +%T)"
    python src/train.py --name "$name" --model single --tasks "$task" --seed "$seed" || echo "FAILED $name (see logs/)"
  done
done
python src/analysis/summarize.py
# Rebuild the overview notebook with the new results (needs the notebook packages from requirements.txt).
python scripts/build_notebook.py --execute || echo "Notebook not rebuilt: run 'pip install -r requirements.txt', then 'python scripts/build_notebook.py --execute'. Training results are fine."
