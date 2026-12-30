"""Frozen BIO ablations, learned local pooling, and a separate encoder evaluation."""
import argparse
import copy
import gc
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts import decoder_inputs as inp, decoder_metrics as metrics
from scripts import eval_english_shuffle as ev, learn_topk, train_rag_mix as mix
from scripts.guardian_gate import digest, read as read_jsonl
from scripts.eval_rag_mix import read
from shroom.encoder_locator import build_head
from shroom.scoring import RAG_CATS, decode, topk_confidence
from shroom.train import load

write=ev.transfer.write
FIXED=("baseline","gate","topk","bio")
TRAINED=("learned","calibrated_5pct")
PARENT=ROOT/"runs/ragtruth-echo/best.pt"
MIX=ROOT/"runs/rag-mix-01/train"
TOKENS=ROOT/"data/mix-tokens01"
MODES={"base":FIXED, "mixed":FIXED, "encoder":("baseline",),
       "learned":TRAINED,"smoke":FIXED+TRAINED}


def coordinates(spans):
    return [dict(start=s["start"],end=s["end"]) for s in spans]


def passed(r,mode,state=None):
    g,k=r["g"]>=.5,r["topk"]>=.5
    if mode=="baseline":
        return g and k
    if mode=="gate":
        return g
    if mode=="topk":
        return k
    if mode=="bio":
        return True
    if mode=="learned":
        return g and learn_topk.score(state,r)>=state["threshold"]
    if mode=="calibrated_5pct":
        return g and r["topk"]>=state["control_threshold"]
    raise ValueError(f"Unknown decoder {mode}")


def project(row,mode,state=None):
    return dict(id=row["id"],labels=row["bio_spans"] if passed(row,mode,state) else [])


def pack(z,key,text,n):
    raw=dict(g=float(z["g"].sigmoid().item()),p=z["p"].sigmoid().tolist(),
             bio=z["bio"].argmax(-1).tolist(),types=z["types"].sigmoid().tolist())
    if len(raw["p"])!=len(text):
        raise ValueError(f"{key}: partial answer")
    # The two original acceptance rules only accept/reject the entire output.
    # Perform BIO segmentation and the same cleanup once with both thresholds off.
    spans=decode(raw,text,categories=RAG_CATS,g_thr=0.,tau=0.,**ev.transfer.CLEANUP)
    row=dict(id=key,g=raw["g"],topk=topk_confidence(raw["p"]),tokens=n,
             features=learn_topk.features(raw["p"]),bio_spans=coordinates(spans))
    if (not 0<=row["g"]<=1 or not math.isclose(row["features"][6],row["topk"],abs_tol=1e-8)
            or coordinates(decode(raw,text,categories=RAG_CATS,**ev.transfer.GATES,
                                  **ev.transfer.CLEANUP))!=project(row,"baseline")["labels"]):
        raise ValueError(f"{key}: decoder parity failed")
    return row,raw


def verify_reference(r,ref):
    if (r["id"]!=ref["id"] or abs(r["g"]-ref["g"])>.001
            or ("topk" in ref and abs(r["topk"]-ref["topk"])>.001)
            or ("tokens" in ref and r["tokens"]!=ref["tokens"])
            or project(r,"baseline")["labels"]!=coordinates(ref["labels"])):
        raise ValueError(f"Frozen prediction mismatch for {r['id']}")


def retry(func):
    try:
        return func()
    except torch.cuda.OutOfMemoryError:
        print("GPU OOM, clear cache and retry whole example",flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return func()


@torch.inference_mode()
def infer(bb,head,r,lens):
    blind=ev.transfer.blind(r)
    a=ev.prepare_one(bb,blind)
    k,n,_,start,stop=lens
    if ((r["id"],a.inputs["input_ids"].shape[1],a.review.start,a.review.stop)!=(k,n,start,stop)
            or n>bb.model.language_model.config.max_position_embeddings):
        raise ValueError(f"{k}: invalid original lengths")
    h=ev.features(bb,a.inputs["input_ids"].to(bb.device),a.review,checkpointing=False)
    return pack(head(h,a.offsets,len(r["response"])),k,r["response"],n)


def score_sets(sets,cache,modes,state=None):
    out={}
    for mode in modes:
        result=out[mode]={}
        test_rows,test_preds=[],[]
        for name,(rows,lens) in sets.items():
            preds=[project(c,mode,state) for c in cache[name]]
            entry=result[name]=metrics.aggregate(rows,preds)
            if name in inp.TESTS:
                entry["relocation"]=metrics.relocation(rows,preds)
                if name=="natural":
                    long_ids={r["id"] for r in rows if r["meta"]["source"] in ("cuad","techqa")}
                    if long_ids:
                        entry["long"]=metrics.relocation([r for r in rows if r["id"] in long_ids],
                                                         [p for p in preds if p["id"] in long_ids])
            else:
                test_rows.extend(rows)
                test_preds.extend(preds)
        if test_rows:
            result["english"]=metrics.aggregate(test_rows,test_preds)
    return out


def evaluate(bb,head,model,sets,refs,out,checkpoint,smoke):
    folder=out/model
    folder.mkdir(exist_ok=True,parents=True)
    cache,files={},{}
    started=time.monotonic()
    for name,(rows,lens) in sets.items():
        dest=folder/(name+".jsonl")
        raw_file=folder/(name+".raw.jsonl.gz")
        stamp=folder/(name+".json")
        if stamp.exists():
            info=read(stamp)
            if (info["checkpoint"]!=checkpoint or info["sha256"]!=digest(dest)
                    or info["raw_sha256"]!=digest(raw_file)):
                raise ValueError(f"Cannot reuse {stamp}")
            entries=list(read_jsonl(dest))
        else:
            entries=[]
            tmp=raw_file.with_suffix(".tmp")
            with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=2) as raw:
                for i,r in enumerate(rows,1):
                    pred,scores=retry(lambda:infer(bb,head,r,lens[r["id"]]))
                    if refs:
                        verify_reference(pred,refs[name][r["id"]])
                    print(json.dumps(dict(id=pred["id"],**scores),separators=(",",":"),allow_nan=False),file=raw)
                    entries.append(pred)
                    if i%20==0 or i==len(rows):
                        progress=dict(model=model,dataset=name,done=i,n=len(rows),
                            seconds=round(time.monotonic()-started,1),peak_gib=torch.cuda.max_memory_reserved()/2**30)
                        write(out/"progress.json",progress)
                        print("EVAL",progress,flush=True)
            tmp.replace(raw_file)
            with dest.open("w",encoding="utf-8") as f:
                for item in entries:
                    print(json.dumps(item,allow_nan=False),file=f)
            write(stamp,dict(checkpoint=checkpoint,n=len(entries),sha256=digest(dest),
                             raw_sha256=digest(raw_file),replay=bool(refs)))
        if [r["id"] for r in entries]!=[x["id"] for x in rows]:
            raise ValueError(f"Incomplete {name}")
        cache[name]=entries
        files[name]=digest(dest)
        partial=score_sets({name:sets[name]},cache,("baseline",) if model=="encoder" else FIXED)
        write(folder/(name+".metrics.json"),partial)
        torch.cuda.empty_cache()
    return cache,files


@torch.inference_mode()
def dev_row(bb,head,ids,r):
    z=mix.forward(bb,head,ids,r)
    return pack(z,r["id"],r["response"],r["n"])[0]


def fit_pool(bb,head,out,smoke):
    ids,sets=mix.read_data(TOKENS)
    rows=sets["dev"]
    truth=read(MIX/"best_dev.json")
    expected={p["id"]:p for p in truth["predictions"]}
    groups=inp.group_ids(ROOT/"data/mix01/dev.jsonl",TOKENS/"ready.json")
    keys={r["id"] for r in rows}
    if set(expected)!=keys or set(groups)!=keys or truth["step"]!=read(MIX/"complete.json")["best_step"]:
        raise ValueError("Invalid mixed dev data")
    if smoke:
        rows=mix.tiny(rows)
        # Exercise a non-empty calibration curve and both response classes.
        taken={r["id"] for r in rows}
        for name in mix.SOURCES:
            candidates=(r for r in sets["dev"] if r["dataset"]==name and r["id"] not in taken
                        and expected[r["id"]]["labels"] and r["labels"])
            rows.extend(sorted(candidates,key=lambda r:r["n"])[:4])
    data=[]
    for i,r in enumerate(rows,1):
        p=retry(lambda:dev_row(bb,head,ids,r))
        verify_reference(p,expected[p["id"]])
        data.append(dict(id=p["id"],dataset=r["dataset"],split="dev",group=groups[p["id"]],
                         g=p["g"],topk=p["topk"],features=p["features"],
                         gold=bool(r["labels"]),has_bio=bool(p["bio_spans"])))
        if i%50==0 or i==len(rows):
            write(out/"progress.json",dict(model="mixed",dataset="dev",done=i,n=len(rows)))
            print("POOL_DEV",i,len(rows),flush=True)
    write(out/"dev_features.json",data)
    state=learn_topk.fit(data,smoke=smoke)
    if (state["updates"]!=(8 if smoke else 250) or state["fit"]["first_grad_norm"]<=0
            or state["fit"]["flat_fit"] or state["fit"]["loss_end"]>state["fit"]["loss_start"]
            or not math.isclose(sum(state["weights"]),1,abs_tol=1e-6)):
        raise ValueError("Pooling failed to learn")
    write(out/"pool.json",state)
    fresh=read(out/"pool.json")
    if state!=fresh:
        raise ValueError("Pooling reload failed")
    print("POOL_FIT",len(data),state["updates"],state["weights"],state["threshold"],flush=True)
    return fresh


def load_cache(folder,sets,files,checkpoint):
    cache={}
    for name,(rows,_) in sets.items():
        dest=folder/(name+".jsonl")
        stamp=read(folder/(name+".json"))
        if (stamp["checkpoint"]!=checkpoint or not stamp["replay"] or files[name]!=digest(dest)
                or stamp["sha256"]!=files[name] or stamp["n"]!=len(rows)):
            raise ValueError(f"Unverified cached predictions for {name}")
        entries=list(read_jsonl(dest))
        if [x["id"] for x in entries]!=[x["id"] for x in rows]:
            raise ValueError(f"Unmatched test IDs for {name}")
        cache[name]=entries
    return cache


def encoder_state(train,cfg,smoke):
    info=read(train/"complete.json")
    path=train/"best.pt"
    best=max(read(train/"history.json"),key=lambda x:x["dev"]["macro_localization_f1"])
    if (info["smoke"]!=smoke or not info["encoder_updated"] or not info["reload_verified"]
            or info["architecture"]!="transformer_encoder" or not info["type_mlp_unchanged"]
            or info["source"]!=cfg["checkpoint"] or info["tokens"]!=digest(TOKENS/"ready.json")
            or digest(path)!=info["best_sha256"] or info["best_step"]!=best["step"]):
        raise ValueError("Invalid encoder run")
    state=load(path)
    if (state["config"]!=read(train/"config.json") or state["step"]!=best["step"]
            or state["metrics"]!=best or state["thresholds"]!=cfg["thresholds"]):
        raise ValueError("Invalid encoder checkpoint")
    cfg.update(checkpoint=info["best_sha256"],step=state["step"])
    return state


def encoder_replay(bb,head,train,step,smoke):
    saved=read(train/"best_dev.json")
    expected={p["id"]:p for p in saved["predictions"]}
    ids,splits=mix.read_data(TOKENS)
    rows=mix.tiny(splits["dev"]) if smoke else splits["dev"]
    if set(expected)!={r["id"] for r in rows} or saved["step"]!=step:
        raise ValueError("Invalid encoder dev control IDs")
    for name in mix.SOURCES:
        for positive in (False,True):
            r=min((r for r in rows if r["dataset"]==name and bool(r["labels"])==positive),
                  key=lambda r:r["n"])
            verify_reference(retry(lambda:dev_row(bb,head,ids,r)),expected[r["id"]])
    print("ENCODER_REPLAY_OK",step,flush=True)


def run(args):
    stage=args.stage
    smoke=stage=="smoke"
    models=["base","mixed","encoder"] if smoke else ["mixed" if stage=="learned" else stage]
    args.data=ROOT/"data/transfer01"
    args.gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    if torch.cuda.device_count()!=1 or args.gpu!="GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Unexpected GPU")
    free,total=torch.cuda.mem_get_info()
    if free<52*2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.86,(free-5*2**30)/total))
    torch.manual_seed(13)
    root=args.root.resolve()
    out=root/stage
    out.mkdir(exist_ok=True,parents=True)
    spec=ev.transfer.make_spec(args)
    baseline=ROOT/"runs/rag-transfer-01"
    ev.verify_parent(baseline,spec)
    sets=inp.datasets(args.data,smoke)
    n=sum(len(rows) for rows,_ in sets.values())
    print("INPUTS_OK",stage,n,flush=True)
    bb,orig=ev.init(PARENT,torch.device("cuda:0"),False)
    results,checkpoints,files={},{},{}
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
        for model in models:
            cfg=copy.deepcopy(spec)
            head=orig
            if model=="base":
                state=load(PARENT)
                refs=ev.check_run(baseline,cfg)
            elif model=="mixed":
                state=ev.load_mixed(MIX,TOKENS,cfg)
                refs=ev.check_run(ROOT/"runs/rag-mix-eval-01",cfg)
            else:
                train=root/("encoder-smoke" if smoke else "encoder-train")
                state=encoder_state(train,cfg,smoke)
                head=build_head(orig)
                refs=None
            ev.restore(bb,head,state)
            del state
            checkpoint=checkpoints[model]=cfg["checkpoint"]
            if refs:
                inp.add_controls(refs,model,checkpoint)
            else:
                encoder_replay(bb,head,train,cfg["step"],smoke)
            print("MODEL_READY",model,flush=True)
            pool=fit_pool(bb,head,out,smoke) if model=="mixed" and (smoke or stage=="learned") else None
            if stage=="learned":
                prior=read(root/"mixed/complete.json")
                if (prior["status"]!="complete" or prior["smoke"] or prior["stage"]!="mixed"
                        or prior["checkpoints"][model]!=checkpoint or prior["n"]!=n
                        or prior["metrics_sha256"]!=digest(root/"mixed/metrics.json")):
                    raise ValueError("Expected complete mixed run")
                files[model]=prior["files"][model]
                cache=load_cache(root/"mixed"/model,sets,files[model],checkpoint)
            else:
                cache,files[model]=evaluate(bb,head,model,sets,refs,out,checkpoint,smoke)
                if smoke and model=="mixed":
                    if cache!=load_cache(out/model,sets,files[model],checkpoint):
                        raise ValueError("Cache replay failed")
            modes=MODES[stage] if model=="mixed" else MODES[model]
            results[model]=score_sets(sets,cache,modes,pool)
            if set(results[model])!=set(modes):
                raise ValueError("Missing mode")
            print("SCORED",model,modes,flush=True)
    write(out/"metrics.json",results)
    proof=dict(stage=stage,status="complete",smoke=smoke,gpu=args.gpu,models=models,
               modes=list(MODES[stage]),n=n,files=files,checkpoints=checkpoints,
               metrics_sha256=digest(out/"metrics.json"),peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    if stage in ("smoke","learned"):
        proof.update(pool_sha256=digest(out/"pool.json"),n_dev=len(read(out/"dev_features.json")))
    write(out/"complete.json",proof)
    print("DONE",stage,n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",choices=MODES,required=True)
    run(p.parse_args())
