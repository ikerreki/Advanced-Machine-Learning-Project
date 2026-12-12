#!/usr/bin/env bash
# Simple job queue for the GPU VM (there is no Slurm there).
# Runs every non-empty, non-comment line of a job file as a shell command, with up to
# P jobs at once on the same GPU, fully detached from the SSH session.
# Each job's output goes to logs/; train.py also writes its own log and is resumable,
# so re-running the same job file after a crash continues where it stopped.
#
# Usage: bash scripts/queue.sh jobs/phase3.txt [P=3]
#        -> prints the queue PID and its log file; check with: tail -f logs/queue_*.log
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=$1
P=${2:-3}
mkdir -p logs
STAMP=$(date +%Y%m%d-%H%M%S)
QLOG="logs/queue_$(basename "$JOBS" .txt)_${STAMP}.log"

run_queue() {
  source .venv/bin/activate
  export TORCH_HOME="$PWD/cache/torch" HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1
  grep -vE '^\s*(#|$)' "$JOBS" | xargs -P "$P" -I{} bash -c 'echo "[$(date +%T)] start: {}"; RUN_ID=$(date +%Y%m%d-%H%M%S)-$$ {} > /dev/null 2>&1 && echo "[$(date +%T)] done:  {}" || echo "[$(date +%T)] FAILED: {}"'
  echo "[$(date +%T)] queue finished"
}
export -f run_queue
export JOBS P
nohup bash -c run_queue > "$QLOG" 2>&1 &
echo "queue pid $! log $QLOG"
