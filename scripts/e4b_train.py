"""Matched E4B experiments, one RAGTruth or Mixed stage per process."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts import train_rag_mix as mixed
from scripts.e4b_tokens import read_data
from scripts.train_guardian_binary import factor, fingerprint, write_json
from scripts.guardian_gate import digest
from shroom.e4b import E4BBackbone, MODEL, REVISION, TAPS, features
from shroom.encoder_locator import build_head
from shroom.evaluation import evaluate, locate, predictions, location_scores, write_jsonl
from shroom.locator import Locator, loss
from shroom.rag_data import load_rag, ensure_disjoint
from shroom.scoring import RAG_CATS, decode, tune_thresholds
from shroom.span_types import TypeData, classifier
from shroom.train import Recipe, load, save, train_epoch

SEED=13
FIXED=dict(g_thr=.5,tau=.5)
SHA="cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503"
QA_TRAIN_DEV="ff351d1edb8edfcf35a64a99abd27e11f9dd946336c39b308f7dd1ecc09625c4"
QA_TEST="7c4ef27c1dd036332d531b884fba9b1cc476e4f151ceeb4edc10315b5f358e61"


def read(path):
    return json.loads(path.read_text())


def init_model(model,variant,device):
    model=Path(model)
    check=read(model/"verified.json")
    if (check["sha256"]!=SHA or check["revision"]!=REVISION or check["model"]!=MODEL
            or (model/"model.safetensors").stat().st_size!=15992595884):
        raise ValueError("Expected the pinned BF16 E4B snapshot")
    torch.manual_seed(SEED)
    bb=E4BBackbone.load(str(model),device)
    if (bb.hidden!=2560 or tuple(bb.taps)!=TAPS or len(bb.adapters)!=48 or
            any(m.up.detach().count_nonzero() for m in bb.adapters.values())):
        raise ValueError(f"Incorrect fresh E4B backbone or adapters: {bb.hidden}, {len(bb.adapters)}")
    head=Locator(bb.hidden,len(TAPS),768,n_types=2)
    if variant=="encoder":
        head=build_head(head)
    elif variant!="gru":
        raise ValueError(variant)
    return bb,head.to(device)


def restore(bb,head,state):
    bb.restore(state["lora"])
    head.load_state_dict(state["locator"],strict=True)
    if (fingerprint(bb.weights())!=fingerprint(state["lora"])
            or fingerprint(head.state_dict())!=fingerprint(state["locator"])):
        raise ValueError("Incomplete checkpoint transfer")


def signatures(bb,head,variant):
    shared={k:v for k,v in head.state_dict().items() if not k.startswith(variant+".")}
    return dict(block=fingerprint(getattr(head,variant).state_dict()),lora=fingerprint(bb.weights()),
                shared=fingerprint(shared),types=fingerprint(head.types.state_dict()))


def data_for_qa(smoke):
    base=ROOT/"data/ragtruth-qa"
    train,dev,test=[load_rag(base,s) for s in ("train","dev","test")]
    ensure_disjoint(train,dev)
    ensure_disjoint(train+dev,test)
    data_hash=hashlib.sha256(json.dumps([train,dev],sort_keys=True).encode()).hexdigest()
    if data_hash!=QA_TRAIN_DEV or digest(base/"test.jsonl")!=QA_TEST:
        raise ValueError("RAGTruth splits changed")
    if smoke:
        train,dev,test=train[:64],dev[:16],test[:16]
    return train,dev,test


def selected(cfg,bb,head,step,types,report,metrics):
    return dict(**cfg,step=step,thresholds=FIXED,metrics=metrics,locator=head.state_dict(),
                lora={k:p.detach() for k,p in bb.weights().items()},classifier=types,type_report=report)


def reload_best(run,cfg,bb,head,initial):
    state=load(run/"best.pt")
    if any(state[k]!=v for k,v in cfg.items()) or not state["classifier"]:
        raise ValueError("Wrong checkpoint")
    restore(bb,head,state)
    restored=signatures(bb,head,cfg["variant"])
    if restored["block"]==initial["block"] or restored["types"]!=initial["types"]:
        raise ValueError("Sequence block did not train or type projection changed")
    if cfg["stage"]=="mixed" and restored["lora"]==initial["lora"]:
        raise ValueError("Mixed LoRA did not change")
    bb.mode(training=False)
    head.eval()
    return state,restored


def setup(run,config,initial):
    for name,value in (("config",config),("initial",initial)):
        f=run/(name+".json")
        if f.exists() and read(f)!=value:
            raise ValueError("Cannot resume with changed inputs")
        write_json(f,value)


def optimizer(bb,head,head_lr,lora_lr):
    return torch.optim.AdamW([dict(params=[p for p in head.parameters() if p.requires_grad],lr=head_lr),
                              dict(params=list(bb.weights().values()),lr=lora_lr)])


def resume(run,cfg,bb,head,opt):
    if not (run/"last.pt").exists():
        return None
    state=load(run/"last.pt")
    if state["config"]!=cfg:
        raise ValueError("Resume configuration mismatch")
    restore(bb,head,state)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    torch.cuda.set_rng_state(state["cuda_rng"],bb.device)
    return state


def backup(run,cfg,bb,head,opt,**metadata):
    save(run/"last.pt",dict(config=cfg,optimizer=opt.state_dict(),lora=bb.weights(),
         locator=head.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(bb.device),
         **metadata))


def ragtruth(run,cfg,bb,head,initial):
    smoke=cfg["smoke"]
    train,dev,test=data_for_qa(smoke)
    recipe=Recipe(model=MODEL,revision=REVISION,task="rag",taps=TAPS)
    epochs=2 if smoke else 5
    steps=math.ceil(len(train)/recipe.accum)
    cfg.update(n=len(train),n_dev=len(dev),n_test=len(test),epochs=epochs,steps=steps*epochs,
               accum=recipe.accum,lr_head=recipe.lr_locator,lr_lora=recipe.lr_lora,
               selection="last_joint" if smoke else "dev_pre_cleanup_iou")
    setup(run,cfg,initial)
    if cfg["variant"]=="encoder":
        control=read(run.parent.parent/"gru"/"ragtruth"/"initial.json")
        if any(control[k]!=initial[k] for k in ("types","lora","shared")):
            raise ValueError("Unequal shared initial parameters in architecture comparison")
    opt=optimizer(bb,head,recipe.lr_locator,recipe.lr_lora)
    history=[]
    best=-1.
    types=report=None
    torch.manual_seed(SEED+1)
    rng=np.random.default_rng(SEED)
    prior=resume(run,cfg,bb,head,opt)
    if prior:
        history,best,types,report=(prior[k] for k in ("history","best","types","report"))
        for _ in history:
            rng.permutation(len(train))
        del prior
    for epoch in range(len(history)+1,epochs+1):
        start=time.monotonic()
        collection=TypeData(categories=RAG_CATS) if epoch==1 else None
        order=rng.permutation(len(train))
        losses=train_epoch(bb,head,opt,train,None,recipe,epoch,collection,order)
        current=signatures(bb,head,cfg["variant"])
        if (not all(math.isfinite(v) for v in losses.values()) or current["block"]==initial["block"]
                or (current["lora"]==initial["lora"])!=(epoch==1) or current["types"]!=initial["types"]):
            raise ValueError("Invalid warm-up or joint training")
        if collection is not None:
            if set(collection.targets)!={0,1}:
                raise ValueError("Both span categories required")
            with torch.random.fork_rng(devices=[bb.device]):
                types,report=collection.train(bb.device,SEED)
            del collection
        raw=locate(bb,head,dev,None)
        gates=tune_thresholds(dev,raw)
        thresholds={k:gates[k] for k in FIXED}
        before=location_scores(dev,predictions(dev,raw,**thresholds,postprocess=False))
        after=location_scores(dev,predictions(dev,raw,**thresholds))
        scores=dict(epoch=epoch,thresholds=thresholds,train_loss=losses,tune=before,tune_post=after,
                    seconds=time.monotonic()-start,order=hashlib.sha256(order.tobytes()).hexdigest())
        history.append(scores)
        print("QA_DEV",epoch,before["iou"],thresholds,flush=True)
        if smoke or before["iou"]>best:
            best=before["iou"]
            save(run/"best.pt",selected(cfg,bb,head,epoch*steps,types,report,scores))
            write_jsonl(run/"best_tune.raw.jsonl",raw)
        write_json(run/"history.json",history)
        backup(run,cfg,bb,head,opt,history=history,best=best,types=types,report=report)
    state,restored=reload_best(run,cfg,bb,head,initial)
    choice=history[-1] if smoke else max(history,key=lambda r:r["tune"]["iou"])
    if state["metrics"]!=choice:
        raise ValueError("QA selection mismatch")
    mlp=classifier(bb.hidden,n_types=2).to(bb.device).eval()
    mlp.load_state_dict(state["classifier"])
    evaluate(bb,head,mlp,test,None,choice["thresholds"],run/"test")
    return dict(best_epoch=choice["epoch"],best_step=state["step"],transfer=restored,
                type_mlp=fingerprint(state["classifier"]),test_sha256=digest(run/"test/metrics.json"))


def forward(bb,head,ids,r):
    i=r["offset"]
    x=torch.from_numpy(ids[i:i+r["n"]].astype(np.int64)).to(bb.device)[None,:]
    h=features(bb,x,slice(r["start"],r["end"]))
    return head(h,r["offsets"],len(r["response"]))


def backward(bb,head,ids,group):
    totals=Counter()
    for r in group:
        z=forward(bb,head,ids,r)
        value,terms=loss(z,r["labels"])
        (value/len(group)).backward()
        totals.update(total=value.detach(),**terms)
        del z,value,terms
    return {k:v.item() for k,v in totals.items()}


def backward_safe(bb,head,ids,group,opt):
    cpu=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state(bb.device)
    opt.zero_grad(set_to_none=True)
    try:
        return backward(bb,head,ids,group),False
    except torch.cuda.OutOfMemoryError:
        print("OOM: retry entire group with CPU activation offload",flush=True)
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu,bb.device)
    with torch.autograd.graph.save_on_cpu():
        return backward(bb,head,ids,group),True


@torch.inference_mode()
def validation(bb,head,ids,rows):
    bb.mode(training=False)
    head.eval()
    out=[]
    for i,r in enumerate(rows,1):
        for attempt in range(2):
            try:
                z=forward(bb,head,ids,r)
                break
            except torch.cuda.OutOfMemoryError:
                if attempt:
                    raise
            gc.collect()
            torch.cuda.empty_cache()
        raw=dict(g=z["g"].sigmoid().item(),p=z["p"].sigmoid().tolist(),
                 bio=z["bio"].argmax(-1).tolist(),types=z["types"].sigmoid().tolist())
        spans=decode(raw,r["response"],categories=RAG_CATS,**FIXED)
        out.append(dict(id=r["id"],dataset=r["dataset"],g=raw["g"],
                        labels=[dict(start=s["start"],end=s["end"]) for s in spans]))
        del z
        if i%250==0:
            print("dev",i,len(rows),flush=True)
    return mixed.summarize(rows,out),out


def mixed_stage(args,cfg,bb,head,parent,initial):
    run=args.run
    ids,sets=read_data(args.data)
    train,dev=sets["train"],sets["dev"]
    smoke=cfg["smoke"]
    if smoke:
        train,dev=mixed.tiny(train),mixed.tiny(dev)
    else:
        random.Random(SEED).shuffle(train)
    accum=2 if smoke else 16
    steps=math.ceil(len(train)/accum)
    points=[steps] if smoke else sorted({math.ceil(steps*i/4) for i in range(1,5)})
    order=hashlib.sha256(json.dumps([r["id"] for r in train]).encode()).hexdigest()
    cfg.update(n=len(train),n_dev=len(dev),epochs=1,steps=steps,accum=accum,eval_steps=points,order=order,
               longest_train=max(r["n"] for r in train),longest_dev=max(r["n"] for r in dev),
               lr_head=mixed.LR_HEAD,lr_lora=mixed.LR_LORA,selection="macro_localization_f1")
    setup(run,cfg,initial)
    if cfg["variant"]=="encoder":
        control=read(run.parent.parent/"gru"/"mixed"/"config.json")
        if any(control[k]!=cfg[k] for k in ("order","n","n_dev","steps","eval_steps","data_hash")):
            raise ValueError("Mixed training examples or order differ")
    bb.mode(training=True)
    hp=[p for p in head.parameters() if p.requires_grad]
    lp=list(bb.weights().values())
    if ({id(p) for p in bb.model.parameters() if p.requires_grad}!={id(p) for p in lp}
            or any(p.requires_grad for p in head.types.parameters())):
        raise ValueError("Unexpected trainable parameters")
    opt=optimizer(bb,head,mixed.LR_HEAD,mixed.LR_LORA)
    torch.manual_seed(SEED+2)
    history,totals=[],Counter()
    offset,count,tokens,retries,best=0,0,0,0,-1.
    prev=resume(run,cfg,bb,head,opt)
    if prev:
        history,offset,count,tokens,retries,best=(prev[k] for k in ("history","step","count","tokens","retries","best"))
        totals.update(prev["totals"])
        del prev
    start=time.monotonic()
    t0=tokens
    for step in range(offset+1,steps+1):
        bb.mode(training=True)
        head.train()
        group=train[(step-1)*accum:step*accum]
        for pg,lr in zip(opt.param_groups,(mixed.LR_HEAD,mixed.LR_LORA),strict=True):
            pg["lr"]=lr*factor(step,steps)
        values,retried=backward_safe(bb,head,ids,group,opt)
        if not all(math.isfinite(x) for x in values.values()):
            raise ValueError("Non-finite loss")
        retries+=int(retried)
        if step==1:
            block=getattr(head,cfg["variant"])
            groups=dict(block=list(block.parameters()),bio=list(head.bio.parameters()),
                        gate=list(head.gate.parameters()),lora=lp)
            if any(p.grad is None for group_params in groups.values() for p in group_params):
                raise ValueError("Missing sequence, head or LoRA gradient")
            norms={name:torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in ps])).item()
                   for name,ps in groups.items()}
            if not all(math.isfinite(v) and v>0 for v in norms.values()):
                raise ValueError(f"Invalid gradients {norms}")
            write_json(run/"gradients.json",norms)
        grad=torch.nn.utils.clip_grad_norm_(hp+lp,1.,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        count+=len(group)
        tokens+=sum(r["n"] for r in group)
        totals.update(values)
        sec=time.monotonic()-start
        progress=dict(step=step,steps=steps,loss=totals["total"]/count,grad=grad.item(),
                      count=count,n=len(train),tokens=tokens,rate=round((tokens-t0)/sec),
                      seconds=sec,peak_gib=torch.cuda.max_memory_reserved()/2**30,retries=retries)
        write_json(run/"progress.json",progress)
        if smoke or step<=3 or step%10==0 or step in points:
            print("progress",json.dumps(progress),flush=True)
        if step in points:
            scores,preds=validation(bb,head,ids,dev)
            metric=scores["macro_localization_f1"]
            report=dict(step=step,dev=scores,train_loss={k:v/count for k,v in totals.items()})
            history.append(report)
            print("MIXED_DEV",step,metric,flush=True)
            if metric>best:
                best=metric
                save(run/"best.pt",selected(cfg,bb,head,step,parent["classifier"],parent["type_report"],report))
                write_json(run/"best_dev.json",dict(step=step,predictions=preds))
            write_json(run/"history.json",history)
        if step==1 or step%32==0 or step in points:
            backup(run,cfg,bb,head,opt,step=step,count=count,tokens=tokens,totals=dict(totals),
                   retries=retries,history=history,best=best)
    state,restored=reload_best(run,cfg,bb,head,initial)
    if ([e["step"] for e in history]!=points or state["step"]!=max(history,key=lambda r:r["dev"]["macro_localization_f1"])["step"]
            or fingerprint(state["classifier"])!=fingerprint(parent["classifier"])):
        raise ValueError("Failed Mixed checkpoint selection or type preservation")
    return dict(best_step=state["step"],best_dev_macro_f1=best,transfer=restored,
                type_mlp=fingerprint(state["classifier"]),retries=retries)


def run(args):
    started=time.monotonic()
    args.run.mkdir(parents=True,exist_ok=True)
    gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    if torch.cuda.device_count()!=1 or gpu!="GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Incorrect GPU")
    free,total=torch.cuda.mem_get_info()
    if free<58*2**30:
        raise RuntimeError("Insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.87,(free-6*2**30)/total))
    cfg=dict(variant=args.variant,stage=args.stage,smoke=args.smoke,gpu=gpu,model=MODEL,revision=REVISION,
             taps=list(TAPS),rank=16,seed=SEED,dim=768,data_hash=digest(args.data/"ready.json"),
             source=digest(args.parent) if args.parent else None)
    if bool(args.parent)!=(args.stage=="mixed"):
        raise ValueError("Only Mixed requires a parent")
    print("LOAD",args.stage,args.variant,"smoke",args.smoke,flush=True)
    bb,head=init_model(args.model,args.variant,torch.device("cuda:0"))
    if args.stage=="mixed":
        parent=load(args.parent)
        proof=read(args.parent.parent/"complete.json")
        if (parent["stage"]!="ragtruth" or proof["best_sha256"]!=cfg["source"]
                or proof["status"]!="complete" or parent["source"] is not None
                or any(parent[k]!=v for k,v in cfg.items() if k not in ("stage","source"))
                or fingerprint(parent["classifier"])!=proof["type_mlp"]):
            raise ValueError("Incompatible QA checkpoint")
        restore(bb,head,parent)
        initial=signatures(bb,head,args.variant)
        if proof["transfer"]!=initial:
            raise ValueError("Mixed failed to inherit every QA weight")
        print("QA_TRANSFER_VERIFIED",flush=True)
        result=mixed_stage(args,cfg,bb,head,parent,initial)
    else:
        print("CLEAN_GEMMA",len(bb.adapters),"adapters",flush=True)
        result=ragtruth(args.run,cfg,bb,head,signatures(bb,head,args.variant))
    write_json(args.run/"complete.json",dict(**cfg,**result,status="complete",best_sha256=digest(args.run/"best.pt"),
               reload_verified=True,block_updated=True,peak_gib=torch.cuda.max_memory_reserved()/2**30,
               elapsed_seconds=time.monotonic()-started))
    print("DONE",args.stage,args.variant,result["best_step"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","model","data"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--variant",choices=("gru","encoder"),required=True)
    p.add_argument("--stage",choices=("ragtruth","mixed"),required=True)
    p.add_argument("--parent",type=Path)
    p.add_argument("--smoke",action="store_true")
    os.umask(0o077)
    run(p.parse_args())
