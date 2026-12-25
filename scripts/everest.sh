#!/usr/bin/env bash
# Run in the already provisioned Jupyter project. No network or package installs.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-$PWD/.hf}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
PY=.venv-h100/bin/python
run=runs/en-echo
action="${1:-train}"
case "$action" in
  train|resume|eval|verify) ;;
  *) echo "Usage: bash scripts/everest.sh {train|resume|eval|verify}" >&2; exit 2 ;;
esac
mkdir -p logs runs
exec 8>runs/.everest.lock
flock -n 8 || { echo "An experiment is already running."; exit 1; }
date -u
"$PY" - <<'PY'
from pathlib import Path
import hashlib, json
from shroom.data import COUNTS, load_split
root = Path("data")
expected = json.loads((root / "en-image-manifest.json").read_text())
names = {r["image_name"] for split in COUNTS["en"] for r in load_split(root, "en", split)}
if names != expected.keys():
    raise SystemExit("Incorrect English image manifest")
errors = []
for name in sorted(names):
    f = root / "images" / name
    size, digest = expected[name]
    if not f.is_file() or f.stat().st_size != size:
        errors.append(name)
        continue
    with f.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            errors.append(name)
if errors:
    raise SystemExit(f"{len(errors)} missing or corrupt images, including {errors[0]}")
print(f"Verified all {len(names)} English images")
PY
if [[ "$action" == verify ]]; then exit 0; fi
gpu_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}")
if (( gpu_used > 1024 )); then
  echo "GPU is busy ($gpu_used MiB allocated). Wait for it to be free."
  exit 1
fi
echo "PID $$"
if [[ "$action" != eval ]]; then
  flags=()
  if [[ "$action" == resume ]]; then flags+=(--resume); fi
  "$PY" -m shroom train --data data --run "$run" --epochs 5 "${flags[@]}"
fi
"$PY" -m shroom eval --data data --checkpoint "$run/best.pt" --split heldout --out "$run/heldout"
date -u
echo "Completed. Metrics in $run/heldout/metrics.json"
