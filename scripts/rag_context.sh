#!/usr/bin/env bash
# Paired evaluation of the existing RAGTruth checkpoint on dev.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
PY="${PYTHON_BIN:-.venv-h100/bin/python}"
run="${RUN_DIR:-runs/ragtruth-echo}"
data="${DATA_DIR:-data/ragtruth-qa}"
exec 8>runs/.ragtruth.lock
flock -n 8 || { echo 'A RAGTruth experiment is already running.'; exit 1; }
gpu_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}")
if (( gpu_used > 1024 )); then echo 'GPU is busy.'; exit 1; fi
date -u
sha256sum "$run/best.pt" "$data/dev.jsonl"
"$PY" - "$run" "$data" <<'PY'
from pathlib import Path
import sys, torch, json, time
from shroom.train import load, restore
from shroom.evaluation import evaluate
from shroom.rag_data import load_rag

run, data = map(Path, sys.argv[1:])
ck = load(run / 'best.pt')
cfg = ck['recipe']
if cfg['task'] != 'rag' or cfg['single'] or ck['classifier'] is None:
    raise ValueError('Expected RAGTruth Echo weights with a type classifier')
seed = cfg['seed']
dest = run / f'dev-context-{seed}'
items = load_rag(data, 'dev')
dest.mkdir(exist_ok=False)
print('Epoch', ck['epoch'], 'seed', seed, 'thresholds', ck['thresholds'], 'n', len(items))
device = torch.device('cuda:0')
torch.cuda.set_device(device)
torch.manual_seed(seed)
model, head, classifier = restore(ck, device)
for mode in ('correct','shuffled'):
    print('Starting',mode,flush=True)
    t = time.monotonic()
    report = evaluate(model,head,classifier,items,None,ck['thresholds'],dest/mode,
                      single=cfg['single'],condition=mode,seed=seed)
    print(mode, json.dumps(report['rag']['response']), 'seconds', round(time.monotonic()-t,1))
PY
date -u
echo 'Finished both dev conditions'
