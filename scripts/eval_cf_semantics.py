"""Replay the same frozen English contrasts on the two verified Echo checkpoints."""
import argparse
import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts import eval_english_shuffle as ev
from scripts.prepare_cf_semantics import validate, inputs, FAMILIES, SOURCE_SHA


def load_cases(path, expected):
    data = gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError("Frozen experiment digest differs")
    return json.loads(data)


def preflight(bb, rows):
    cache, lengths, tokens = {}, {}, {}
    for x in rows:
        key=x["id"]
        if key in cache or set(x)!=set(ev.transfer.FIELDS):
            raise ValueError("Duplicate or annotated input")
        a=ev.prepare_one(bb, x)
        n=a.inputs["input_ids"].shape[1]
        if n>bb.model.language_model.config.max_position_embeddings:
            raise ValueError("Full input exceeds context limit")
        if x["context"] not in tokens:
            enc=bb.processor.tokenizer(x["context"],add_special_tokens=False)
            tokens[x["context"]]=len(enc["input_ids"])
        lengths[key]=[key,n,tokens[x["context"]],a.review.start,a.review.stop]
        cache[key]=(a.inputs["input_ids"],a.review,a.offsets)
    return cache,lengths


def select(rows, lens):
    by_id={x["id"]:x for x in rows}
    keys=[max(by_id,key=lambda k:lens[k][1])]
    for family in FAMILIES:
        # Select a paired flip for one candidate and a control from the same story.
        keys.extend(f"{family}-01:{i}:0" for i in [0,1,2])
    keys.append("demo-3144:0:1")
    return [by_id[k] for k in dict.fromkeys(keys)]


def sanity(rows,path):
    preds={p["id"]:p for p in ev.read_jsonl(path)}
    if len(preds)!=len(rows) or set(preds)!={r["id"] for r in rows}:
        raise ValueError("Incomplete inference")
    return preds


def run(args):
    if torch.cuda.device_count()!=1 or args.gpu!="GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Unexpected device")
    base_spec=ev.transfer.make_spec(args)
    ev.verify_parent(args.baseline,base_spec)
    mix_spec=copy.deepcopy(base_spec)
    ck=ROOT/"runs/ragtruth-echo/best.pt"
    models={"base":ev.load(ck),"mixed":ev.load_mixed(args.train,args.tokens,mix_spec)}
    refs={"base":ev.check_run(args.baseline,base_spec),"mixed":ev.check_run(args.mixed,mix_spec)}
    if ev.digest(args.data/"trivia.jsonl")!=SOURCE_SHA:
        raise ValueError("Unexpected original documents")
    original, lenses=ev.transfer.inputs(args.data,False)["trivia"]
    docs={x["id"]:x for x in original}
    cases=validate(load_cases(args.cases,args.sha256),docs)
    rows=inputs(cases)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    spec=dict(base=base_spec["checkpoint"],mixed=mix_spec["checkpoint"],step=mix_spec["step"],
              cases_sha256=args.sha256,source_sha256=SOURCE_SHA,code=mix_spec["code"],
              thresholds=ev.transfer.GATES,cleanup=ev.transfer.CLEANUP,rows=len(rows),seed=13)
    for fname in ("scripts/eval_english_shuffle.py","scripts/eval_cf_semantics.py",
                  "scripts/prepare_cf_semantics.py","scripts/english_shuffle_plan.py"):
        spec["code"][fname]=ev.digest(ROOT/fname)
    path=out/"status.json"
    if path.exists():
        prev=ev.read(path)
        if prev["spec"]!=spec:
            raise ValueError("Attempt to reuse output with a different specification")
        if prev["status"]=="complete":
            return
    elif any(out.iterdir()):
        raise FileExistsError(out)
    state=dict(status="loading",spec=spec,started=time.time(),control={},smoke={},completed={})
    ev.write(path,state)
    print("VERIFIED",spec["cases_sha256"],len(rows),flush=True)
    try:
        free,total=torch.cuda.mem_get_info()
        if free<52*2**30:
            raise RuntimeError("Insufficient GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(.86,(free-5*2**30)/total))
        torch.manual_seed(13)
        bb,head=ev.init(ck,torch.device("cuda:0"),False)
        cache,lens=preflight(bb,rows)
        ev.write(out/"lengths.json",lens)
        state["lengths_sha256"]=ev.digest(out/"lengths.json")
        print("PREFLIGHT",len(rows),sum(x[1] for x in lens.values()),max(x[1] for x in lens.values()),flush=True)
        probes=select(rows,lens)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            for tag in ev.MODELS:
                state.update(status="smoke",current=tag)
                ev.write(path,state)
                ev.restore(bb, head, models[tag])
                state["control"][tag]=ev.replay(bb,head,original,lenses,refs[tag]["trivia"])
                folder=out/"smoke"/tag
                proof=ev.evaluate(bb,head,probes,cache,lens,folder,tag,"semantic",args.sha256,True)
                smoke=sanity(probes,folder/"predictions.jsonl")
                prior=refs[tag]["trivia"]["trivia:3144"]
                demo=smoke["demo-3144:0:1"]
                if (proof["longest"]!=max(l[1] for l in lens.values())
                        or proof["sha256"]!=ev.digest(folder/"predictions.jsonl")
                        or max(abs(demo[k]-prior[k]) for k in ("g","topk"))>.001
                        or demo["labels"]!=[dict(start=s["start"],end=s["end"]) for s in prior["labels"]]):
                    raise ValueError("Smoke or reference mismatch")
                state["smoke"][tag]=proof
                ev.write(path,state)
            print("SMOKE_COMPLETE",flush=True)
            for tag in ev.MODELS:
                state.update(status="running",current=tag)
                ev.write(path,state)
                ev.restore(bb, head, models[tag])
                info=ev.evaluate(bb,head,rows,cache,lens,out/tag,tag,"semantic",args.sha256,False)
                full=sanity(rows,out/tag/"predictions.jsonl")
                smoke=sanity(probes,out/"smoke"/tag/"predictions.jsonl")
                if any(full[k]!=v for k,v in smoke.items()):
                    raise ValueError("Smoke predictions changed")
                state["completed"][tag]=info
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
