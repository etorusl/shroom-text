#!/usr/bin/env bash
# Frozen RAGTruth evaluation. Re-run after interruption to reuse completed shards.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
PY="${PYTHON_BIN:-.venv-h100/bin/python}"
run="${RUN_DIR:-runs/ragtruth-echo}"
data="${DATA_DIR:-data/ragognize}"
exec 8>runs/.ragtruth.lock
flock -n 8 || { echo 'A RAGTruth experiment is already running.'; exit 1; }
gpu_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}")
if (( gpu_used > 1024 )); then echo 'GPU is busy.'; exit 1; fi
date -u
"$PY" scripts/ragognize_eval.py --data "$data" --run "$run"
date -u
