#!/usr/bin/env bash
# First launch on a Linux x86_64 GPU host. No sbatch, containers, or DDP required.
set -euo pipefail
cd "$(dirname "$0")/.."
action="${1:-check}"
case "$action" in
  check|train|resume|eval) ;;
  *) echo "Usage: bash scripts/h100.sh {check|train|resume|eval}" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
env_dir="${VENV_DIR:-.venv-h100}"
data="${DATA_DIR:-data}"
run="${RUN_DIR:-runs/en-echo}"
python="$env_dir/bin/python"
if [[ -d .hf/hub && -z "${HF_HOME:-}" ]]; then export HF_HOME="$PWD/.hf"; fi
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
requirements=requirements-h100.txt
if (( ${driver%%.*} < 580 )); then requirements=requirements-h100-cu128.txt; fi
echo "NVIDIA driver $driver. Using $requirements"

if [[ ! -x "$python" ]]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 "$env_dir"
  else
    python3.12 -m venv "$env_dir"
  fi
fi
if command -v uv >/dev/null; then
  uv pip install --python "$python" -r "$requirements"
else
  "$python" -m pip install -r "$requirements"
fi
"$python" - <<'PY'
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with BF16 required. Check nvidia-smi and the installed driver.")
free, total = torch.cuda.mem_get_info(0)
print(torch.cuda.get_device_name(0), "GiB free / total:", round(free/2**30, 1), "/", round(total/2**30, 1))
PY
"$python" -m shroom.data prepare --root "$data" --language en
case "$action" in
  check)
    run="$(mktemp -d "${TMPDIR:-/tmp}/shroom-check.XXXXXXXX")"
    echo "Temporary H100 check directory: $run"
    "$python" -m shroom train --data "$data" --run "$run" --epochs 2 --limit-train 32 --limit-tune 8
    "$python" - "$run" <<'PY'
import sys, torch
from pathlib import Path
ck = torch.load(Path(sys.argv[1]) / "last.pt", weights_only=True, map_location="cpu")
assert ck["epoch"] == 2 and ck["classifier"] is not None
assert len(ck["lora"]) == 184
assert any(v.count_nonzero() for k,v in ck["lora"].items() if k.endswith(".up"))
print("H100 check passed. Run bash scripts/h100.sh train for full training.")
PY
    ;;
  train|resume)
    opts=()
    if [[ "$action" == resume ]]; then opts+=(--resume); fi
    "$python" -m shroom train --data "$data" --run "$run" --epochs "${EPOCHS:-5}" "${opts[@]}"
    ;;
  eval)
    "$python" -m shroom eval --data "$data" --checkpoint "$run/best.pt" --split heldout --out "$run/heldout"
    ;;
esac
