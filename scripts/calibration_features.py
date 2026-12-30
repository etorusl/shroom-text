"""Recover the missing validation features for the frozen Mixed model, once."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_decoder as d

CHECKPOINT = "d85849cae8341648778f3fa8f6885db6045def3fbbaf5f6442c62a524aa32984"
CACHE = ROOT/"runs/decoder-01/learned/dev_features.json"


def sample(data):
    """Cover both classes and the longest input in each domain, keeping the original order."""
    keys = set()
    for name in d.mix.SOURCES:
        for positive in (True, False):
            candidates = [r for r in data if r["dataset"] == name and bool(r["labels"]) == positive]
            chosen = sorted(candidates, key=lambda x: x["n"])
            keys.update(r["id"] for r in chosen[:10]+chosen[-1:])
    return [r for r in data if r["id"] in keys]


def gpu_stats():
    fields = subprocess.check_output(["nvidia-smi", "-i", "1",
        "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    if fields[0] != os.environ["CUDA_VISIBLE_DEVICES"]:
        raise RuntimeError("Physical GPU changed")
    return int(fields[1]), int(fields[2])


@torch.inference_mode()
def extract(bb, head, ids, r):
    z = d.mix.forward(bb, head, ids, r)
    return d.pack(z, r["id"], r["response"], r["n"])


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if gpu != d.read(ROOT/"runs/decoder-01/learned/complete.json")["gpu"]:
        raise ValueError("Check GPU selection")
    free, busy = gpu_stats()
    while free < 62000 or busy > 15:
        d.write(out/"progress.json", dict(status="waiting_gpu", free_mib=free, utilization=busy))
        time.sleep(30)
        free, busy = gpu_stats()
    if torch.cuda.device_count()!=1 or gpu!="GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Invalid visible GPU")
    free_bytes, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(.83, (free_bytes-6*2**30)/total))
    torch.manual_seed(13)
    cfg = d.ev.transfer.make_spec(argparse.Namespace(data=ROOT/"data/transfer01",gpu=gpu))
    state = d.ev.load_mixed(d.MIX,d.TOKENS,cfg)
    proof = d.read(CACHE.parent/"complete.json")
    if (cfg["checkpoint"] != CHECKPOINT or state["step"] != 1009 or proof["status"]!="complete"
            or proof["checkpoints"]["mixed"] != CHECKPOINT or proof["smoke"]):
        raise ValueError("Invalid Mixed checkpoint")
    prior = {r["id"]:r for r in d.read(CACHE)}
    expected = {r["id"]:r for r in d.read(d.MIX/"best_dev.json")["predictions"]}
    ids, splits = d.mix.read_data(d.TOKENS)
    rows = splits["dev"]
    source = ROOT/"data/mix01/dev.jsonl"
    groups = d.inp.group_ids(source,d.TOKENS/"ready.json")
    if not (len(rows)==len(prior)==2129 and {r["id"] for r in rows}==set(prior)==set(groups)==set(expected)):
        raise ValueError("Wrong dev set")
    smoke = sample(rows)
    print("VALIDATED",CHECKPOINT,"smoke",len(smoke),"longest",max(r["n"] for r in smoke),flush=True)
    bb, head = d.ev.init(d.PARENT,torch.device("cuda:0"),False)
    d.ev.restore(bb,head,state)
    del state
    counts = {r["id"]:len(bb.processor.tokenizer(r["context"],add_special_tokens=False)["input_ids"])
              for r in d.read_jsonl(source)}
    partial = out/"staged.jsonl"
    recovered = {}
    if partial.is_file():
        for r in d.read_jsonl(partial):
            if r["id"] not in prior or r["id"] in recovered or r["checkpoint"]!=CHECKPOINT:
                raise ValueError("Invalid partial data")
            recovered[r["id"]] = r
    started, initial = time.monotonic(), len(recovered)
    with d.sdpa_kernel([d.SDPBackend.FLASH_ATTENTION,d.SDPBackend.EFFICIENT_ATTENTION]), partial.open("a") as f:
        for part, work in (("smoke", smoke), ("full", rows)):
            for r in work:
                uid = r["id"]
                if uid in recovered:
                    continue
                p, raw = d.retry(lambda:extract(bb,head,ids,r))
                d.verify_reference(p, expected[uid])
                old = prior[uid]
                if (old["group"] != groups[uid] or old["gold"]!=bool(r["labels"])
                        or old["has_bio"]!=bool(p["bio_spans"]) or abs(old["g"]-p["g"])>.001
                        or not np.allclose(old["features"],p["features"],atol=.001,rtol=0.)):
                    raise ValueError(f"{uid}: dev replay differs from frozen predictions")
                vals = np.asarray(raw["p"],dtype=np.float64)
                rec = dict(id=uid,checkpoint=CHECKPOINT,context_tokens=counts[uid],chars=len(r["response"]),
                           mean_p=float(vals.mean()),std_p=float(vals.std()),bio_spans=p["bio_spans"])
                print(json.dumps(rec,allow_nan=False),file=f,flush=True)
                recovered[uid] = rec
                if len(recovered)%20 == 0 or len(recovered) in (1,len(smoke),len(rows)):
                    progress = dict(status=part,done=len(recovered),total=len(rows),start_count=initial,
                        peak_gib=round(torch.cuda.max_memory_reserved()/2**30,2),
                        seconds=round(time.monotonic()-started,1),time=time.time())
                    d.write(out/"progress.json",progress)
                    print("FEATURES",progress,flush=True)
            dest = out/(part+".json")
            d.write(dest,[recovered[r["id"]] for r in work])
            d.write(out/(part+".ok.json"),dict(checkpoint=CHECKPOINT,sha256=d.digest(dest),
                cached_sha256=d.digest(CACHE),n=len(work),longest=max(r["n"] for r in work),
                peak_gib=round(torch.cuda.max_memory_reserved()/2**30,2)))
            print("VERIFIED",part,len(work),flush=True)
    d.write(out/"progress.json",dict(status="complete",done=len(rows),total=len(rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with (ROOT/("."+os.environ["CUDA_VISIBLE_DEVICES"]+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            main(args.out)
        except Exception as exc:
            d.write(args.out/"failed.json",dict(error=str(exc),time=time.time()))
            raise
