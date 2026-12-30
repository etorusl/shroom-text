"""Reproduce the original Echo QA run from Gemma, replacing the GRU before step 1."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.guardian_gate import digest
from scripts.train_fresh_mix import initialization
from scripts.train_guardian_binary import fingerprint, write_json
from scripts.train_rag_mix import THRESHOLDS
from shroom.backbone import REVISION
from shroom.encoder_locator import build_head
from shroom.evaluation import evaluate, locate, location_scores, predictions, write_jsonl
from shroom.fresh_locator import ARCHITECTURE, validate_transformer
from shroom.rag_data import load_rag, ensure_disjoint
from shroom.scoring import tune_thresholds
from shroom.span_types import TypeData, classifier
from shroom.train import Recipe, build, load, save, train_epoch

DATA=ROOT/"data/ragtruth-qa"
SHA={"train":"2f082978bd4a97972c7c62ae0f01c98aa7a0460683a65509516b10bc879a8092",
     "dev":"041fc3db0390391fa47adf8ba1237b77e26b2a7f1c2f2d3b922ee2ad298e2c94",
     "test":"7c4ef27c1dd036332d531b884fba9b1cc476e4f151ceeb4edc10315b5f358e61"}
ORIGINAL="ff351d1edb8edfcf35a64a99abd27e11f9dd946336c39b308f7dd1ecc09625c4"


def datasets(smoke):
    for name,value in SHA.items():
        if digest(DATA/(name+".jsonl"))!=value:
            raise ValueError(f"Unmatched QA {name} split")
    train,dev,test=[load_rag(DATA,name) for name in SHA]
    ensure_disjoint(train,dev)
    ensure_disjoint(train+dev,test)
    data_hash=hashlib.sha256(json.dumps([train,dev],sort_keys=True).encode()).hexdigest()
    if data_hash!=ORIGINAL:
        raise ValueError("Different training data or order from original RAGTruth")
    if smoke:
        train,dev,test=train[:64],dev[:16],test[:16]
        data_hash=hashlib.sha256(json.dumps([train,dev],sort_keys=True).encode()).hexdigest()
    return train,dev,test,data_hash


def check_types(data,seed):
    # Reproduce TypeData's train-only holdout by source, including in the smoke.
    groups=sorted(set(data.groups))
    order=torch.randperm(len(groups),generator=torch.Generator().manual_seed(seed))
    held={groups[i] for i in order[:max(1,len(groups)//10)]}
    if {v for v,k in zip(data.targets,data.groups,strict=True) if k not in held}!={0,1}:
        raise ValueError("Missing type label in RAGTruth MLP train subset")


def checkpoint(cfg,head,bb,types,type_report,report,data_hash,smoke):
    # Keep the RAGTruth-tuned point for its own QA test. Mixed uses the fixed
    # decoding rule of the BiGRU and warm-start Transformer comparisons.
    return dict(recipe=dict(asdict(cfg),architecture=ARCHITECTURE),architecture=ARCHITECTURE,
                data_hash=data_hash,epoch=report["epoch"],thresholds=THRESHOLDS,
                ragtruth_thresholds=report["thresholds"],smoke=smoke,
                locator=head.state_dict(),lora={k:v.detach() for k,v in bb.weights().items()},
                classifier=types,type_report=type_report,metrics=report)


def run(args):
    started=time.monotonic()
    run=args.run
    run.mkdir(exist_ok=True,parents=True)
    gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    if torch.cuda.device_count()!=1 or gpu!="GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Unexpected device")
    free,total=torch.cuda.mem_get_info()
    if free<58*2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.84,(free-6*2**30)/total))
    device=torch.device("cuda:0")
    smoke=args.smoke
    epochs=2 if smoke else 5
    cfg=Recipe(task="rag",revision=REVISION)
    train,dev,test,data_hash=datasets(smoke)
    config=dict(architecture=ARCHITECTURE,smoke=smoke,source=None,gpu=gpu,pretrained=cfg.model,
                recipe=asdict(cfg),n=len(train),n_dev=len(dev),n_test=len(test),epochs=epochs,
                data_hash=data_hash,selection="last_joint" if smoke else "dev_pre_cleanup_iou")
    config=json.loads(json.dumps(config))
    if (run/"config.json").exists() and json.loads((run/"config.json").read_text())!=config:
        raise ValueError("Different run inputs")
    write_json(run/"config.json",config)
    torch.manual_seed(cfg.seed)
    # Original backbone, adapter and shared head initialization. Discard the
    # freshly allocated recurrent layer before constructing the optimizer.
    bb,orig=build(cfg,device)
    head=build_head(orig)
    del orig
    if (not bb.adapters or any(m.up.detach().count_nonzero() for m in bb.adapters.values())
            or hasattr(head,"gru") or not hasattr(head,"encoder")):
        raise ValueError("Expected new zero-delta adapters and character Transformer")
    initial=dict(encoder=fingerprint(head.encoder.state_dict()),lora=fingerprint(bb.weights()),
                 types=fingerprint(head.types.state_dict()))
    if (run/"initial.json").exists() and json.loads((run/"initial.json").read_text())!=initial:
        raise ValueError("Initial weights changed")
    write_json(run/"initial.json",initial)
    print("CLEAN_GEMMA",cfg.model,"zero LoRA update, fresh encoder",len(train),len(dev),flush=True)
    opt=torch.optim.AdamW([dict(params=[p for p in head.parameters() if p.requires_grad],lr=cfg.lr_locator),
                           dict(params=list(bb.weights().values()),lr=cfg.lr_lora)])
    last,best=run/"last.pt",run/"best.pt"
    rng=np.random.default_rng(cfg.seed)
    history=[]
    best_iou=-1.
    types=type_report=None
    if last.exists():
        prev=load(last)
        if prev["config"]!=config or prev["initial"]!=initial:
            raise ValueError("Resume inputs changed")
        bb.restore(prev["lora"])
        head.load_state_dict(prev["locator"])
        opt.load_state_dict(prev["optimizer"])
        history,best_iou=prev["history"],prev["best_iou"]
        types,type_report=prev["classifier"],prev["type_report"]
        torch.set_rng_state(prev["rng"])
        torch.cuda.set_rng_state(prev["cuda_rng"],device)
        for _ in history:
            rng.permutation(len(train))
        del prev
    for epoch in range(len(history)+1,epochs+1):
        start=time.monotonic()
        collection=TypeData(categories=cfg.categories) if epoch==1 else None
        order=rng.permutation(len(train))
        losses=train_epoch(bb,head,opt,train,None,cfg,epoch,collection,order)
        if not all(math.isfinite(x) for x in losses.values()):
            raise RuntimeError("Non-finite training loss")
        if (fingerprint(head.encoder.state_dict())==initial["encoder"]
                or fingerprint(head.types.state_dict())!=initial["types"]
                or (fingerprint(bb.weights())==initial["lora"])!=(epoch==1)):
            raise ValueError("Expected encoder warm-up and joint updates from epoch 2")
        if collection is not None:
            check_types(collection,cfg.seed)
            with torch.random.fork_rng(devices=[device]):
                types,type_report=collection.train(device,cfg.seed)
            del collection
        raws=locate(bb,head,dev,None)
        tuned=tune_thresholds(dev,raws)
        gates={k:tuned[k] for k in ("g_thr","tau")}
        before=location_scores(dev,predictions(dev,raws,**gates,postprocess=False))
        after=location_scores(dev,predictions(dev,raws,**gates))
        report=dict(epoch=epoch,thresholds=gates,train_loss=losses,tune=before,tune_post=after,
                    order=hashlib.sha256(order.tobytes()).hexdigest(),seconds=time.monotonic()-start)
        print("DEV",epoch,before["iou"],gates,flush=True)
        history.append(report)
        state=checkpoint(cfg,head,bb,types,type_report,report,data_hash,smoke)
        if smoke or before["iou"]>best_iou:
            best_iou=before["iou"]
            save(best,state)
            write_jsonl(run/"best_tune.raw.jsonl",raws)
        save(last,dict(state,config=config,initial=initial,optimizer=opt.state_dict(),history=history,
                       best_iou=best_iou,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device)))
        write_jsonl(run/"history.jsonl",history)
    saved=load(best)
    validate_transformer(saved)
    chosen=history[-1] if smoke else max(history,key=lambda r:r["tune"]["iou"])
    if saved["metrics"]!=chosen or saved["data_hash"]!=data_hash:
        raise ValueError("RAGTruth selection mismatch")
    bb.restore(saved["lora"])
    head.load_state_dict(saved["locator"])
    transfer=initialization(bb,head,saved)
    if transfer["encoder"]==initial["encoder"] or transfer["types"]!=initial["types"]:
        raise ValueError("Reloaded encoder did not train or type projection changed")
    mlp=classifier(bb.hidden,n_types=2).to(device).eval()
    mlp.load_state_dict(saved["classifier"])
    if fingerprint(mlp.state_dict())!=transfer["type_mlp"]:
        raise ValueError("Failed to restore type classifier")
    evaluate(bb,head,mlp,test,None,saved["ragtruth_thresholds"],run/"test")
    write_json(run/"complete.json",dict(config,status="complete",best_sha256=digest(best),
        best_epoch=saved["epoch"],encoder_updated=True,reload_verified=True,transfer=transfer,
        best_lora_updated=transfer["lora"]!=initial["lora"],steps=epochs*math.ceil(len(train)/cfg.accum),
        test_sha256=digest(run/"test/metrics.json"),peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        seconds_this_session=time.monotonic()-started))
    print("RAGTRUTH_DONE",saved["epoch"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
