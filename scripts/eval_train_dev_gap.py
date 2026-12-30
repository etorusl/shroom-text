"""Measure recall on every gold-positive example from the original Mixed train and dev."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import calibration_features as cf
from scripts import run_decoder as d

SPLITS = {
    "train": ("df5f727b7e5feab37e6da0b03cbb6ba4c024519ca21ae1375db62d932a15ad8d",16141,4655),
    "dev": ("9c5c25828fe18a4252f4c2e64547bfdfb0510bf4b8b5455097bec653790c8c41",2129,613),
}
FULL = ROOT/"runs/calibration-01/features/full.json"
STAMPS = {
    FULL:"f717e707b84b986e3cfb4df410f7ea9fc6dcda6b40df0c24b472527dd924230d",
    cf.CACHE:"661b291a96f85a71bf9fbd7f736b9cac0b7f8cabf4eb7c0037748d08723011fa",
    d.MIX/"best_dev.json":"3bab4239f8ffdd0db2ee0947ad901be20555c52db236afb1f6b7f113cfc09034",
}
THRESHOLD = .5


def compact(split, r, p, raw_bio):
    text = r["response"]
    pred = p["bio_spans"]
    if pred and not raw_bio:
        raise ValueError("An all-O sequence cannot produce a decoded span")
    a = {i for s in r["labels"] for i in range(s["start"],s["end"]) if not text[i].isspace()}
    if not a:
        raise ValueError(f"No nonblank target for {r['id']}")
    hit = any(not a.isdisjoint(range(s["start"],s["end"])) for s in pred)
    return dict(id=r["id"],dataset=r["dataset"],split=split,g=p["g"],topk=p["topk"],
                raw_bio=bool(raw_bio),bio=bool(pred),hit=bool(hit),n=r["n"],chars=len(text))


def passed(r):
    return r["bio"] and r["g"]>=THRESHOLD and r["topk"]>=THRESHOLD


def cache(rows):
    for path, digest in STAMPS.items():
        if d.digest(path)!=digest:
            raise ValueError(f"Different dev cache {path.name}")
    original = d.read(d.MIX/"best_dev.json")
    if original["step"]!=1009:
        raise ValueError("Unexpected validation step")
    scores, spans, reference = [{p["id"]:p for p in items} for items in (
        d.read(cf.CACHE), d.read(FULL), original["predictions"])]
    if not (set(scores)==set(spans)==set(reference)=={r["id"] for r in rows}):
        raise ValueError("Dev archive membership differs")
    output = {}
    for r in rows:
        key = r["id"]
        pred = scores[key]
        s = spans[key]
        if (s["checkpoint"]!=cf.CHECKPOINT or pred["gold"]!=bool(r["labels"])
                or pred["has_bio"]!=bool(s["bio_spans"]) or s["chars"]!=len(r["response"])
                or pred["dataset"]!=r["dataset"]):
            raise ValueError(f"Invalid cached decision for {key}")
        p = dict(id=key,g=pred["g"],topk=pred["topk"],bio_spans=s["bio_spans"])
        d.verify_reference(p,reference[key])
        output[key] = p
    return output


def plan(splits, old):
    """Reuse only unambiguous dev outputs, replay empty spans and control examples."""
    monitored = set()
    for source in d.mix.SOURCES:
        for positive in (False,True):
            candidates=[r for r in splits["dev"] if r["dataset"]==source and bool(r["labels"])==positive]
            gated=[r for r in candidates if old[r["id"]]["bio_spans"]]
            monitored.add(min(gated or candidates,key=lambda r:r["n"])["id"])
    checks=[("dev",r) for r in splits["dev"] if r["id"] in monitored]
    train=[r for r in splits["train"] if r["labels"]]
    long=max(train,key=lambda r:r["n"])
    checks.append(("train",long))
    train.remove(long)
    random.Random(13).shuffle(train)
    fresh, saved = [], []
    for r in splits["dev"]:
        if not r["labels"] or r["id"] in monitored:
            continue
        p=old[r["id"]]
        if p["bio_spans"]:
            saved.append(compact("dev",r,p,True))
        else:
            fresh.append(("dev",r))
    return checks, saved, fresh+[("train",r) for r in train]


def run(out):
    gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    if gpu!=d.read(cf.CACHE.parent/"complete.json")["gpu"]:
        raise ValueError("Unexpected GPU")
    free,busy=cf.gpu_stats()
    while free<62000 or busy>15:
        d.write(out/"status.json",dict(status="waiting_gpu",free_mib=free,busy=busy))
        time.sleep(20)
        free,busy=cf.gpu_stats()
    if torch.cuda.device_count()!=1 or gpu!="GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Physical GPU mismatch")
    free_bytes,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(.83,(free_bytes-6*2**30)/total))
    torch.manual_seed(13)
    cfg=d.ev.transfer.make_spec(argparse.Namespace(data=ROOT/"data/transfer01",gpu=gpu))
    state=d.ev.load_mixed(d.MIX,d.TOKENS,cfg)
    if (cfg["checkpoint"]!=cf.CHECKPOINT or state["step"]!=1009 or
            state["thresholds"]!={"g_thr":THRESHOLD,"tau":THRESHOLD}):
        raise ValueError("Unexpected checkpoint or thresholds")
    ids,splits=d.mix.read_data(d.TOKENS)
    token_meta=d.read(d.TOKENS/"ready.json")["splits"]
    for part,(digest,size,pos) in SPLITS.items():
        if (d.digest(ROOT/f"data/mix01/{part}.jsonl")!=digest or token_meta[part]["source_sha256"]!=digest
                or len(splits[part])!=size or sum(bool(r["labels"]) for r in splits[part])!=pos):
            raise ValueError(f"Wrong {part} cohort")
    old=cache(splits["dev"])
    checks,saved,work=plan(splits,old)
    gold={r["id"]:(split,r["dataset"]) for split in SPLITS for r in splits[split] if r["labels"]}
    if len(gold)!=5268:
        raise ValueError("Invalid train/dev IDs")
    meta=dict(checkpoint=cf.CHECKPOINT,step=1009,thresholds=state["thresholds"],gpu=gpu,
              code=d.digest(Path(__file__)),tokens=d.digest(d.TOKENS/"ready.json"),
              cached=len(saved),n=len(gold),dev_replays=sum(s=="dev" for s,r in checks+work),
              train=len(splits["train"]),dev=len(splits["dev"]))
    if (out/"spec.json").exists() and d.read(out/"spec.json")!=meta:
        raise ValueError("Cannot reuse a different run")
    d.write(out/"spec.json",meta)
    print("Preflight",meta,flush=True)
    file=out/"positives.jsonl"
    seen={}
    if file.exists():
        for obs in d.read_jsonl(file):
            if obs["id"] in seen or gold.get(obs["id"])!=(obs["split"],obs["dataset"]):
                raise ValueError("Unknown or duplicate prediction")
            seen[obs["id"]]=obs
    d.write(out/"status.json",dict(status="loading",pid=os.getpid(),**meta))
    bb,head=d.ev.init(d.PARENT,torch.device("cuda:0"),False)
    d.ev.restore(bb,head,state)
    del state
    if head.training or bb.model.training:
        raise RuntimeError("Training mode is forbidden")
    started=time.monotonic()
    tokens=0
    def progress(stage):
        counts=Counter(r["split"] for r in seen.values())
        tp=Counter(r["split"] for r in seen.values() if passed(r))
        done=dict(status=stage,pid=os.getpid(),done=len(seen),train=counts["train"],dev=counts["dev"],
                  tp_train=tp["train"],tp_dev=tp["dev"],tokens=tokens,seconds=round(time.monotonic()-started,1),
                  peak_gib=round(torch.cuda.max_memory_reserved()/2**30,2),updated=time.time())
        d.write(out/"status.json",done)
        print("PROGRESS",json.dumps(done),flush=True)
        return done
    with d.sdpa_kernel([d.SDPBackend.FLASH_ATTENTION,d.SDPBackend.EFFICIENT_ATTENTION]),file.open("a") as f:
        def save(obs):
            if obs["id"] in seen:
                if seen[obs["id"]]!=obs:
                    raise ValueError("Incomplete restart parity")
                return
            print(json.dumps(obs,allow_nan=False,separators=(",",":")),file=f,flush=True)
            seen[obs["id"]]=obs
        for obs in saved:
            save(obs)
        for stage,items in (("smoke",checks),("scoring",work)):
            for split,r in items:
                uid=r["id"]
                if stage!="smoke" and uid in seen:
                    continue
                p,raw=d.retry(lambda:cf.extract(bb,head,ids,r))
                tokens+=r["n"]
                if split=="dev":
                    ref=old[uid]
                    if (abs(ref["g"]-p["g"])>.001 or abs(ref["topk"]-p["topk"])>.001
                            or ref["bio_spans"]!=p["bio_spans"]
                            or d.project(ref,"baseline")!=d.project(p,"baseline")):
                        raise ValueError("Dev replay mismatch for "+uid)
                    p=ref
                if r["labels"]:
                    save(compact(split,r,p,any(raw["bio"])))
                if len(seen)%50==0:
                    progress(stage)
            if stage=="smoke":
                d.write(out/"smoke.json",dict(n=len(checks),longest=max(r["n"] for s,r in checks),
                        dev_verified=meta["dev_replays"]-sum(s=="dev" for s,r in work),**progress("smoke_ok")))
    if set(gold)!=set(seen) or sum(passed(r) for r in seen.values() if r["split"]=="dev")!=413:
        raise RuntimeError("Incomplete cohort or failed reference recall check")
    d.write(out/"complete.json",dict(spec=meta,sha256=d.digest(file),**progress("complete")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    out.mkdir(exist_ok=True,parents=True)
    with (ROOT/("."+os.environ["CUDA_VISIBLE_DEVICES"]+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            run(out)
        except Exception as exc:
            d.write(out/"status.json",dict(status="failed",reason=str(exc)))
            raise
