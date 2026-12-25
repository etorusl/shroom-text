#!/usr/bin/env bash
# One-GPU RAGTruth QA run, from an environment with PyTorch and Gemma available.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
PY="${PYTHON_BIN:-.venv-h100/bin/python}"
run="${RUN_DIR:-runs/ragtruth-echo}"
data="${DATA_DIR:-data/ragtruth-qa}"
action="${1:-train}"
case "$action" in
  train|resume|eval|check) ;;
  *) echo "Usage: bash scripts/ragtruth.sh {check|train|resume|eval}" >&2; exit 2 ;;
esac
mkdir -p logs runs
exec 8>runs/.ragtruth.lock
flock -n 8 || { echo "A RAGTruth experiment is already running."; exit 1; }
date -u
echo "PID $$"
gpu_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}")
if (( gpu_used > 1024 )); then
  echo "GPU is busy ($gpu_used MiB allocated)."
  exit 1
fi
if [[ "$action" == check ]]; then
    tmp=$(mktemp -d "runs/check-XXXXXXXX")
    "$PY" -m shroom train --task rag --data "$data" --run "$tmp" --epochs 2 --limit-train 64 --limit-tune 16
    "$PY" - "$tmp" <<'PY'
import sys, torch
from shroom.train import load
from pathlib import Path
ck = load(Path(sys.argv[1]) / "last.pt")
assert ck["epoch"] == 2 and ck["recipe"]["task"] == "rag"
assert ck["classifier"]["4.bias"].shape == (2,)
assert ck["locator"]["types.bias"].shape == (2,)
assert len(ck["lora"]) == 184
assert any(v.count_nonzero() for k,v in ck["lora"].items() if k.endswith(".up"))
print("RAGTruth smoke check passed")
PY
    exit 0
fi
if [[ "$action" != eval ]]; then
  flags=()
  if [[ "$action" == resume ]]; then flags+=(--resume); fi
  "$PY" -m shroom train --task rag --data "$data" --run "$run" --epochs 5 "${flags[@]}"
fi
"$PY" -m shroom eval --data "$data" --checkpoint "$run/best.pt" --split test --out "$run/test"
date -u
echo "Completed. Metrics in $run/test/metrics.json"
