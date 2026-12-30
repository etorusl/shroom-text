"""Replay two frozen RAG detectors, retaining character risks for localization."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts import eval_cf_semantics as cf
from scripts import eval_english_shuffle as ev
from scripts import prepare_move as design


def predict(bb, head, row, cached, lengths):
    # Delegate all inference and decoding to the previously verified predictor.
    # Capture the same head output during that one forward pass, before cleanup.
    scores = []

    def capture(*args, **kwargs):
        z = head(*args, **kwargs)
        scores[:] = z["p"].sigmoid().tolist()
        return z

    result = ev.checked(bb, capture, row, cached, lengths)
    ev.validate(row, result, lengths)
    if (len(scores) != len(row["response"]) or any(not 0 <= v <= 1 for v in scores)
            or ev.topk_confidence(scores) != result["topk"]):
        raise ValueError(f"Bad character risk for {row['id']}")
    return dict(result, p=scores)


def evaluate(bb, head, rows, cache, lens, out, model, plan_sha, smoke):
    out.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    dest = out/"predictions.jsonl"
    preds = {}
    with dest.with_suffix(".tmp").open("x", encoding="utf-8") as f:
        for i, row in enumerate(rows,1):
            key = row["id"]
            preds[key] = predict(bb, head, row, cache[key], lens[key])
            print(json.dumps(preds[key], allow_nan=False, separators=(",",":")), file=f)
            if i%50==0:
                print("PROGRESS", model, i, len(rows), flush=True)
    if len(preds)!=len(rows):
        raise ValueError("Duplicate input")
    dest.with_suffix(".tmp").replace(dest)
    info = dict(model=model, name="move", smoke=smoke, plan_sha256=plan_sha,
                sha256=ev.digest(dest), n=len(rows), longest=max(p["tokens"] for p in preds.values()),
                tokens=sum(p["tokens"] for p in preds.values()), seconds=time.monotonic()-start,
                flagged=sum(bool(p["labels"]) for p in preds.values()),
                peak_gib=torch.cuda.max_memory_reserved()/2**30)
    ev.write(out/"complete.json",info)
    print("SMOKE" if smoke else "DONE",model,info["n"],flush=True)
    return info,preds


def select(cases,rows,lens):
    # Exercise all 4 states and both document orders, including the longest input.
    longest = max(lens, key=lambda k:lens[k][1]).split(":")[0]
    first = next(c["evidence_first"] for c in cases if c["id"]==longest)
    other = next(c["id"] for c in cases if c["evidence_first"]!=first)
    probes = [x for x in rows if x["id"].split(":")[0] in (longest,other)]
    if len(probes)!=8:
        raise ValueError("Incomplete preflight cases")
    return probes


def run(args):
    if torch.cuda.device_count()!=1 or args.gpu!="GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Unexpected device")
    cases = design.validate(cf.load_cases(args.cases,args.sha256))
    rows = design.inputs(cases)
    base_spec = ev.transfer.make_spec(args)
    ev.verify_parent(args.baseline,base_spec)
    mix_spec = copy.deepcopy(base_spec)
    ck = ROOT/"runs/ragtruth-echo/best.pt"
    models = {"base":ev.load(ck),"mixed":ev.load_mixed(args.train,args.tokens,mix_spec)}
    refs = {"base":ev.check_run(args.baseline,base_spec),"mixed":ev.check_run(args.mixed,mix_spec)}
    if ev.digest(args.data/"trivia.jsonl")!=cf.SOURCE_SHA:
        raise ValueError("Unexpected control documents")
    original, lenses = ev.transfer.inputs(args.data,False)["trivia"]
    spec = dict(base=base_spec["checkpoint"],mixed=mix_spec["checkpoint"],step=mix_spec["step"],
                cases_sha256=args.sha256,code=mix_spec["code"],thresholds=ev.transfer.GATES,
                cleanup=ev.transfer.CLEANUP,rows=len(rows),seed=design.SEED)
    for name in ("eval_english_shuffle","eval_cf_semantics","prepare_cf_semantics",
                 "english_shuffle_plan","eval_move","prepare_move"):
        path = f"scripts/{name}.py"
        spec["code"][path] = ev.digest(ROOT/path)
    out = args.out
    out.mkdir(exist_ok=False,parents=True)
    path = out/"status.json"
    state = dict(status="loading",spec=spec,started=time.time(),control={},smoke={},completed={})
    ev.write(path,state)
    print("VERIFIED",args.sha256,len(rows),flush=True)
    try:
        free,total = torch.cuda.mem_get_info()
        if free<52*2**30:
            raise RuntimeError("Insufficient GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(.86,(free-5*2**30)/total))
        torch.manual_seed(design.SEED)
        bb,head = ev.init(ck,torch.device("cuda:0"),False)
        cache,lens = cf.preflight(bb,rows)
        ev.write(out/"lengths.json",lens)
        state["lengths_sha256"] = ev.digest(out/"lengths.json")
        print("PREFLIGHT",len(rows),sum(x[1] for x in lens.values()),max(x[1] for x in lens.values()),flush=True)
        probes = select(cases,rows,lens)
        samples = {}
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            for tag in ev.MODELS:
                state.update(status="smoke",current=tag)
                ev.write(path,state)
                ev.restore(bb,head,models[tag])
                state["control"][tag] = ev.replay(bb,head,original,lenses,refs[tag]["trivia"])
                state["smoke"][tag],samples[tag] = evaluate(
                    bb,head,probes,cache,lens,out/"smoke"/tag,tag,args.sha256,True)
                ev.write(path,state)
            print("SMOKE_COMPLETE",flush=True)
            for tag in ev.MODELS:
                state.update(status="running",current=tag)
                ev.write(path,state)
                ev.restore(bb,head,models[tag])
                info,full = evaluate(bb,head,rows,cache,lens,out/tag,tag,args.sha256,False)
                if any(full[k]!=v for k,v in samples[tag].items()):
                    raise ValueError("Smoke predictions changed")
                state["completed"][tag] = info
                ev.write(path,state)
                torch.cuda.empty_cache()
        state.update(status="complete",current=None,finished=time.time())
        ev.write(path,state)
        print("QUEUE_COMPLETE",flush=True)
    except BaseException as e:
        state.update(status="failed",finished=time.time(),error=str(e)[:360])
        ev.write(path,state)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",required=True)
    p.add_argument("--data",type=Path,default=ROOT/"data/transfer01")
    p.add_argument("--train",type=Path,default=ROOT/"runs/rag-mix-01/train")
    p.add_argument("--tokens",type=Path,default=ROOT/"data/mix-tokens01")
    p.add_argument("--baseline",type=Path,default=ROOT/"runs/rag-transfer-01")
    p.add_argument("--mixed",type=Path,default=ROOT/"runs/rag-mix-eval-01")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    args=p.parse_args()
    if (args.gpu!=os.environ.get("CUDA_VISIBLE_DEVICES")
            or not args.gpu.startswith("GPU-") or "/" in args.gpu):
        p.error("Mask exactly one GPU by its UUID")
    os.umask(0o077)
    with (ROOT/f".{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
