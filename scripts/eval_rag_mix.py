"""Evaluate the mixed locator on the four original, fixed RAG transfer tests."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import rag_transfer_queue as transfer
from scripts.guardian_gate import CHECKPOINT, digest, init
from scripts.train_guardian_binary import fingerprint
from scripts.train_rag_mix import evaluate, read_data, SOURCES
from shroom.scoring import RAG_CATS
from shroom.span_types import classifier
from shroom.train import load


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_parent(baseline, spec):
    prior = read(baseline/"status.json")
    if (prior["status"] != "complete" or prior["smoke"] or prior["spec"] != spec
            or list(prior["completed"]) != list(transfer.ORDER)):
        raise ValueError("Baseline inputs, model, scoring code, device or decoding settings differ")
    for name,n in zip(transfer.ORDER, transfer.SIZES, strict=True):
        info = prior["completed"][name]
        d = baseline/name
        if (info["n"] != n or info["smoke"] or read(d/"complete.json") != info
                or digest(d/"metrics.json") != info["metrics_sha256"]
                or digest(d/"predictions.jsonl") != info["sha256"]):
            raise ValueError(f"Incomplete baseline for {name}")


def load_mixed(train, tokens, spec):
    info = read(train/"complete.json")
    chk = train/"best.pt"
    if (info["smoke"] or info["source"] != CHECKPOINT or not info["changed"]
            or info["type_loss"] or not info["type_mlp_unchanged"]
            or info["best_sha256"] != digest(chk) or info["tokens"] != digest(tokens/"ready.json")):
        raise ValueError("Expected the verified full mixed run")
    state = load(chk)
    parent = load(ROOT/"runs/ragtruth-echo/best.pt")
    history = read(train/"history.json")
    best = max(history, key=lambda x:x["dev"]["macro_localization_f1"])
    if (state["config"] != read(train/"config.json") or state["config"]["smoke"]
            or state["data_hash"] != info["tokens"] or state["config"]["source"] != CHECKPOINT
            or state["thresholds"] != spec["thresholds"] or state["metrics"] != best
            or state["step"] != best["step"] or best["step"] != info["best_step"]
            or history[-1]["step"] != info["steps"]):
        raise ValueError("Unexpected checkpoint or dev selection")
    for name in ("model","revision","task","taps","dim","single","rank","types"):
        if parent["recipe"][name] != state["recipe"][name]:
            raise ValueError(f"Incompatible recipe: {name}")
    if (fingerprint(parent["lora"]) == fingerprint(state["lora"])
            or fingerprint(parent["locator"]) == fingerprint(state["locator"])
            or fingerprint(parent["classifier"]) != fingerprint(state["classifier"])):
        raise ValueError("Expected updated locator + LoRA and unchanged type classifier")
    spec.update(parent=CHECKPOINT, checkpoint=info["best_sha256"], step=state["step"],
                epoch=state["epoch"], tokens=info["tokens"], type_mlp_unchanged=True,
                best_dev_macro_f1=best["dev"]["macro_localization_f1"])
    for f in ("scripts/eval_rag_mix.py","scripts/train_rag_mix.py",
              "scripts/train_guardian_binary.py","scripts/rag_mix_tokens.py","shroom/train.py"):
        spec["code"][f] = digest(ROOT/f)
    return state


def dev_check(bb, head, train, tokens, step):
    saved = read(train/"best_dev.json")
    if saved["step"] != step:
        raise ValueError("Unexpected reference step")
    expected = {p["id"]:p for p in saved["predictions"]}
    ids, sets = read_data(tokens)
    rows = sets["dev"]
    if len(expected) != len(rows) or set(expected) != {r["id"] for r in rows}:
        raise ValueError("Unmatched dev control IDs")
    chosen = []
    for name in SOURCES:
        for positive in (False, True):
            chosen.append(min((r for r in rows if r["dataset"]==name
                               and bool(expected[r["id"]]["labels"])==positive), key=lambda r:r["n"]))
    _, preds = evaluate(bb, head, ids, chosen)
    delta = max(abs(p["g"]-expected[p["id"]]["g"]) for p in preds)
    if delta > .001 or any(p["labels"] != expected[p["id"]]["labels"] for p in preds):
        raise ValueError(f"Mixed model dev replay mismatch: {delta}")
    print("MIXED_DEV_OK",len(preds),"max_gate_delta",delta,flush=True)
    return dict(n=len(preds), max_gate_delta=delta, spans_match=True)


def run_stage(out, spec, controls, sets, bb, head, mlp, smoke):
    out.mkdir(exist_ok=True,parents=True)
    path = out/"status.json"
    if path.exists():
        prev = read(path)
        if prev["spec"] != spec or prev["smoke"] != smoke:
            raise ValueError("Refusing to reuse a different run")
        if prev["status"] == "complete":
            return
    elif any(out.iterdir()):
        raise FileExistsError(out)
    state = dict(status="starting",spec=spec,smoke=smoke,pid=os.getpid(),started=time.time(),
                 current=None,pending=list(transfer.ORDER),completed={},control=controls)
    transfer.write(path,state)
    try:
        for name in transfer.ORDER:
            state.update(status="running",current=name)
            state["pending"].remove(name)
            transfer.write(path,state)
            state["completed"][name] = transfer.evaluate_one(
                name,*sets[name],bb,head,mlp,out/name,smoke)
            transfer.write(path,state)
            torch.cuda.empty_cache()
        state.update(status="complete",current=None,finished=time.time())
        transfer.write(path,state)
        print("SMOKE_COMPLETE" if smoke else "QUEUE_COMPLETE",flush=True)
    except BaseException as exc:
        state.update(status="failed",finished=time.time(),error=str(exc)[:360])
        transfer.write(path,state)
        raise


def run(args):
    if (torch.cuda.device_count()!=1 or args.gpu != "GPU-"+str(torch.cuda.get_device_properties(0).uuid)):
        raise RuntimeError("Unexpected GPU")
    spec = transfer.make_spec(args)
    verify_parent(args.baseline,spec)
    state = load_mixed(args.train,args.tokens,spec)
    print("EVAL",spec["checkpoint"],"mixed_step",spec["step"],"thresholds",spec["thresholds"],flush=True)
    full = transfer.inputs(args.data,False)
    small = {name:(transfer.select_smoke(rows,lens),lens) for name,(rows,lens) in full.items()}
    free,total = torch.cuda.mem_get_info()
    if free < 52*2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.86,(free-5*2**30)/total))
    torch.manual_seed(13)
    device=torch.device("cuda:0")
    bb,head = init(ROOT/"runs/ragtruth-echo/best.pt",device,False)
    bb.restore(state["lora"])
    head.load_state_dict(state["locator"])
    bb.mode(training=False)
    head.eval()
    mlp=classifier(bb.hidden,len(RAG_CATS))
    mlp.load_state_dict(state["classifier"])
    mlp.eval().to(device)
    for k,obj in (("lora",bb.weights()),("locator",head.state_dict()),("classifier",mlp.state_dict())):
        if fingerprint(obj)!=fingerprint(state[k]):
            raise ValueError(f"Loaded weights differ: {k}")
    del state
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
        controls=dev_check(bb,head,args.train,args.tokens,spec["step"])
        proof=args.out.with_name(args.out.name+"-smoke")
        run_stage(proof,spec,controls,small,bb,head,mlp,True)
        transfer.check_smoke(proof,spec,full)
        run_stage(args.out,spec,controls,full,bb,head,mlp,False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",required=True)
    p.add_argument("--data",type=Path,default=ROOT/"data/transfer01")
    p.add_argument("--train",type=Path,default=ROOT/"runs/rag-mix-01/train")
    p.add_argument("--tokens",type=Path,default=ROOT/"data/mix-tokens01")
    p.add_argument("--baseline",type=Path,default=ROOT/"runs/rag-transfer-01")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if (args.gpu != os.environ.get("CUDA_VISIBLE_DEVICES")
            or not args.gpu.startswith("GPU-") or "/" in args.gpu):
        p.error("Mask exactly one GPU by its UUID")
    os.umask(0o077)
    with (ROOT/f".{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
