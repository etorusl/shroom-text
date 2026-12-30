"""Continue the original Mixed BiGRU from step 1009 for three complete passes.

Launch via mixed_curve_queue.py. The two smoke processes have their own state.
The twelve frozen evaluations include the negatives on both train and dev.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import mixed_curve_metrics as metrics
from scripts import run_decoder as d
from scripts import train_rag_mix as mix
from scripts.train_guardian_binary import fingerprint, peak, write_json as write
from shroom.train import load, save

START = 1009
ACCUM = 16
PASSES = 3
END = START * (1 + PASSES)
RATES = (1e-5, 3e-6)  # AdamW rates at the end of the first cosine schedule
CHECKS = {d.MIX/"best.pt": "d85849cae8341648778f3fa8f6885db6045def3fbbaf5f6442c62a524aa32984",
          d.MIX/"last.pt": "aaa780420613b2e1dee94313aface018a73f0fd14bd3ee1b93252216eeb82a37",
          d.TOKENS/"ready.json": "8dbf0689b42b61f460a5c5853f32d9428f91e9d1f796fe82953a3c7f3137a568",
          ROOT/"scripts/train_rag_mix.py": "40a8b78b4253870d859a54796fe4af605a326d011db295d2ccbcb1f6f450555a",
          ROOT/"shroom/locator.py": "a3bba4f4ca5b50e1d62f80ab3b980d6f173dc179a50bb3c2c3c468318007f652"}
read = d.read


def order(rows, epoch):
    items = list(rows)
    random.Random(mix.SEED + epoch - 1).shuffle(items)
    return items


def schedule(smoke):
    if smoke:
        return {START + 2: (2, 1)}
    return {e * START + math.ceil(START * q / 4): (e+1, q)
            for e in range(1, PASSES+1) for q in range(1, 5)}


def smoke_rows(train, dev):
    # All ten source/target combinations, the longest inputs, and a short final group.
    selected = mix.tiny(train)
    extra = sorted(train, key=lambda x:x["n"])
    known = {r["id"] for r in selected}
    selected += [r for r in extra if r["id"] not in known][:ACCUM+2-len(selected)]
    if len(selected) != ACCUM+2:
        raise ValueError("Invalid training smoke")
    return selected, mix.tiny(dev)


def keyhash(rows):
    return hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()


def check_optim(optimizer, step):
    groups = optimizer["param_groups"]
    slots = optimizer["state"]
    if (tuple(g["lr"] for g in groups) != RATES or len(slots) != 208
            or {k for g in groups for k in g["params"]} != set(slots)
            or any(int(v["step"].item()) != step for v in slots.values())):
        raise ValueError("Incompatible AdamW moments, learning rates or step")


def input_state(gpu):
    for path, want in CHECKS.items():
        if mix.digest(path) != want:
            raise ValueError(f"Different source file {path}")
    original = load(d.MIX/"last.pt")
    parent = load(d.MIX/"best.pt")
    config = original["config"]
    if (parent["config"] != config or config["smoke"] or config["type_loss"]
            or config["gpu"] != gpu or original["step"] != START or parent["step"] != START
            or parent["thresholds"] != mix.THRESHOLDS or config["accum"] != ACCUM
            or config["tokens"] != CHECKS[d.TOKENS/"ready.json"]
            or original["count"] != 16141 or original["processed"] != 38636848
            or original["history"][-1] != parent["metrics"]
            or any(fingerprint(original[k]) != fingerprint(parent[k]) for k in ("locator","lora"))):
        raise ValueError("Invalid Mixed parent")
    check_optim(original["optimizer"], START)
    return original, parent


def config(parent, train, dev, smoke):
    cfg = parent["config"]
    if (keyhash(order(train, 1)) != cfg["order"] or len(train) != cfg["n"]
            or len(dev) != cfg["n_dev"] or math.ceil(len(train)/ACCUM) != START):
        raise ValueError("Full cohort does not reproduce original epoch")
    return dict(cfg, smoke=smoke, epochs=4 if not smoke else 2, source_step=START,
                mixed_sha256=CHECKS[d.MIX/"best.pt"], optimizer_sha256=CHECKS[d.MIX/"last.pt"],
                lr_head=RATES[0], lr_lora=RATES[1], schedule="hold_final_rates",
                additional_epochs=PASSES if not smoke else 0,
                evaluation_steps=list(schedule(smoke)),
                orders={str(e):keyhash(order(train,e)) for e in range(2,5)},
                code={p.name:mix.digest(p) for p in (Path(__file__), Path(metrics.__file__),
                      Path(d.__file__), ROOT/"shroom/scoring.py",ROOT/"shroom/backbone.py",
                      ROOT/"shroom/guardian_binary.py",ROOT/"scripts/guardian_gate.py")})


@torch.inference_mode()
def predict(bb, head, ids, row):
    z = mix.forward(bb, head, ids, row)
    p, raw = d.pack(z, row["id"], row["response"], row["n"])
    return dict(id=p["id"], g=p["g"], topk=p["topk"], raw_bio=any(raw["bio"]),
                bio_spans=p["bio_spans"])


def check_predictions(bb, head, ids, dev):
    bb.mode(training=False)
    head.eval()
    ref = read(d.MIX/"best_dev.json")
    expected = {p["id"]:p for p in ref["predictions"]}
    if ref["step"] != START:
        raise ValueError("Incorrect dev reference")
    for row in dev[:10]:
        p = d.retry(lambda:predict(bb, head, ids, row))
        d.verify_reference(p, expected[row["id"]])
    return 10


def progress(run, **fields):
    fields.update(timestamp=time.time(), peak_reserved_gib=peak(),
                  free_gib=round(torch.cuda.mem_get_info()[0]/2**30,2))
    write(run/"progress.json", fields)
    if fields["phase"] != "train" or fields["step"] % 10 == 0 or fields["step"] <= START+3:
        print("progress", json.dumps(fields, allow_nan=False), flush=True)


def score_split(run, split, rows, step, stamp, bb, head, ids):
    """Atomic chunks tie interrupted evaluation to the exact weights and row order."""
    folder = run/"eval"/str(step)/split
    folder.mkdir(parents=True, exist_ok=True)
    preds, tokens = [], 0
    start, start_tokens = time.monotonic(), 0
    total_tokens = sum(r["n"] for r in rows)
    for i in range(0, len(rows), 128):
        part = rows[i:i+128]
        path = folder/f"{i:05}.json"
        size = sum(r["n"] for r in part)
        if path.is_file():
            saved = read(path)
            if saved["stamp"] != stamp or [p["id"] for p in saved["preds"]] != [r["id"] for r in part]:
                raise ValueError(f"Cached predictions do not match {path}")
            result = saved["preds"]
            start_tokens += size
        else:
            result = [d.retry(lambda:predict(bb,head,ids,r)) for r in part]
            write(path, dict(stamp=stamp, preds=result))
        preds.extend(result)
        tokens += size
        elapsed = time.monotonic()-start
        progress(run,phase=split+"_eval",step=step,count=len(preds),n=len(rows),
                 tokens=tokens,total_tokens=total_tokens,
                 tok_s=round((tokens-start_tokens)/max(elapsed,.001)))
    scores = metrics.summarize(rows,preds)
    write(folder/"metrics.json",scores)
    print(split, step, scores["micro"],flush=True)
    return scores,preds


def dev_scores(rows,preds,summary):
    final = [dict(dataset=r["dataset"],g=p["g"],**d.project(p,"baseline"))
             for r,p in zip(rows,preds,strict=True)]
    original = mix.summarize(rows,final)
    for name in mix.SOURCES:
        for metric in ("tp","fp","fn","tn"):
            if summary["datasets"][name]["response"][metric] != original["datasets"][name]["response"][metric]:
                raise ValueError(f"Response metric mismatch for {name}")
    return original, final


def copy_atomic(source, dest):
    tmp = dest.with_suffix(".copying")
    shutil.copyfile(source, tmp)
    tmp.replace(dest)


def evaluate(run, cfg, parent, bb, head, ids, sets, state):
    step = state["step"]
    epoch, quarter = schedule(cfg["smoke"])[step]
    bb.mode(training=False)
    head.eval()
    stamp = dict(step=step,lora=fingerprint(bb.weights()),locator=fingerprint(head.state_dict()))
    progress(run,phase="dev_eval",step=step,count=0,n=len(sets["dev"]))
    dev, preds = score_split(run,"dev",sets["dev"],step,stamp,bb,head,ids)
    loc, final = dev_scores(sets["dev"],preds,dev)
    write(run/"eval"/str(step)/"dev.json",dict(step=step,predictions=final))
    train,_ = score_split(run,"train",sets["train"],step,stamp,bb,head,ids)
    scores = dict(step=step,epoch=epoch,quarter=quarter,dev=loc,curve=dict(train=train,dev=dev),
                  train_loss={k:v/state["epoch_count"] for k,v in state["totals"].items()})
    if not cfg["smoke"] and (train["micro"]["positives"] != 4655 or dev["micro"]["positives"] != 613
                            or train["micro"]["n"] != 16141 or dev["micro"]["n"] != 2129):
        raise ValueError("Incomplete evaluation")
    snap = run/"eval"/str(step)/"model.pt"
    archive = dict(config=cfg,step=step,data_hash=cfg["tokens"],epoch=epoch,
                   recipe=dict(parent["recipe"],lr_lora=RATES[1],lr_locator=RATES[0]),
                   thresholds=mix.THRESHOLDS,locator=head.state_dict(),
                   lora={k:v.detach() for k,v in bb.weights().items()},
                   classifier=parent["classifier"],type_report=parent["type_report"],metrics=scores)
    save(snap,archive)
    if loc["macro_localization_f1"] > state["best_score"]:
        state.update(best_score=loc["macro_localization_f1"],best_step=step)
        copy_atomic(snap,run/"best.pt")
        copy_atomic(snap.parent/"dev.json",run/"best_dev.json")
    state["history"].append(scores)
    write(run/"history.json",state["history"])
    write(run/"curve.json",[p for p in state["history"] if "curve" in p])
    print("evaluated",step,loc["macro_localization_f1"],state["best_step"],flush=True)


def restore(bb, head, opt, state, device):
    bb.mode(training=True)
    head.train()
    bb.restore(state["lora"])
    head.load_state_dict(state["locator"])
    check_optim(state["optimizer"],state["step"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"],device)
    if (fingerprint(bb.weights()) != fingerprint(state["lora"]) or
            fingerprint(head.state_dict()) != fingerprint(state["locator"])):
        raise ValueError("Inconsistent restored weights")
    for key in ("optimizer","lora","locator","cpu_rng","cuda_rng"):
        del state[key]


def checkpoint(path, bb, head, opt, state):
    check_optim(opt.state_dict(),state["step"])
    save(path,dict(**state,lora=bb.weights(),locator=head.state_dict(),optimizer=opt.state_dict(),
                   cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(bb.device)))


def initial_state(source, parent, cfg, run):
    smoke = cfg["smoke"]
    if not smoke:
        # Keep the original result eligible even if all later quarters are weaker.
        save(run/"best.pt",dict(parent,config=cfg))
        copy_atomic(d.MIX/"best_dev.json", run/"best_dev.json")
        write(run/"history.json",source["history"])
    start = dict(config=cfg,step=START,epoch=1,count=0,processed=0,retries=0,
                 totals={},epoch_count=0,history=[] if smoke else source["history"],
                 best_score=-1. if smoke else source["best_score"],best_step=START)
    return dict(start,**{k:source[k] for k in ("optimizer","lora","locator","cpu_rng","cuda_rng")})


def report_changed(bb, head, parent):
    if (fingerprint(bb.weights()) == fingerprint(parent["lora"])
            or fingerprint(head.state_dict()) == fingerprint(parent["locator"])
            or any(k.startswith("types.") and not torch.equal(v.cpu(),parent["locator"][k])
                   for k,v in head.state_dict().items())):
        raise RuntimeError("Expected updated LoRA and locator but frozen types")


def main(run,smoke,stop):
    run.mkdir(mode=0o700,parents=True,exist_ok=True)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda:0")
    if torch.cuda.device_count()!=1 or gpu!="GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Expected one GPU selected by UUID")
    free,total = torch.cuda.mem_get_info()
    if free < 58 * 2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.84,(free-6*2**30)/total))
    source,parent = input_state(gpu)
    ids, sets = mix.read_data(d.TOKENS)
    cfg = config(parent,sets["train"],sets["dev"],smoke)
    if smoke:
        sets["train"],sets["dev"] = smoke_rows(sets["train"],sets["dev"])
        cfg.update(n=len(sets["train"]),n_dev=len(sets["dev"]),
                   train_tokens=sum(r["n"] for r in sets["train"]))
    if (run/"config.json").exists() and read(run/"config.json") != cfg:
        raise ValueError("Resume config changed")
    write(run/"config.json",cfg)
    print("config",json.dumps(cfg),flush=True)
    if (run/"complete.json").exists():
        return
    last = run/"last.pt"
    resumed = last.exists()
    if smoke and not resumed and not stop:
        raise ValueError("Second smoke must restore the first update")
    state = load(last) if resumed else initial_state(source,parent,cfg,run)
    del source
    end = max(schedule(smoke))
    if state["config"] != cfg or not START <= state["step"] <= end:
        raise RuntimeError("Unexpected resume state")
    if stop and resumed and (run/"first.json").exists():
        return
    torch.manual_seed(mix.SEED)
    bb,head = mix.init(mix.PARENT,device,stream=False)
    bb.mode(training=True)
    hp = [p for p in head.parameters() if p.requires_grad]
    lp = list(bb.weights().values())
    if ({id(p) for p in bb.model.parameters() if p.requires_grad} != {id(p) for p in lp}
            or any(p.requires_grad for p in head.types.parameters())):
        raise RuntimeError("Unexpected trainable parameters")
    opt = torch.optim.AdamW([{"params":hp,"lr":RATES[0]},{"params":lp,"lr":RATES[1]}])
    restore(bb,head,opt,state,device)
    print("restored",state["step"],"AdamW",len(opt.state),"rates",RATES,flush=True)
    if smoke and not resumed:
        verified = check_predictions(bb,head,ids,sets["dev"])
        write(run/"parity.json",dict(source_step=START,verified=verified))
    if smoke and resumed:
        report_changed(bb,head,parent)
        if state["step"] == START+1:
            proof = read(run/"first.json")
            if fingerprint(bb.weights()) != proof["lora"] or fingerprint(head.state_dict()) != proof["locator"]:
                raise RuntimeError("Smoke resume mismatch")
        write(run/"resumed.json",dict(step=state["step"],adamw_states=len(opt.state),rates=list(RATES)))
    marks = schedule(smoke)

    def evaluate_pending():
        if state["step"] in marks and not any(p["step"]==state["step"] for p in state["history"]):
            evaluate(run,cfg,parent,bb,head,ids,sets,state)
            checkpoint(last,bb,head,opt,state)

    evaluate_pending()
    for epoch in range(2, 3 if smoke else 5):
        rows = sets["train"] if smoke else order(sets["train"],epoch)
        begin = (epoch-1)*START
        steps = math.ceil(len(rows)/ACCUM)
        if state["step"] >= begin+steps:
            continue
        if state["epoch"] != epoch:
            if state["step"] != begin:
                raise RuntimeError("Resume epoch mismatch")
            state.update(epoch=epoch,epoch_count=0,totals={})
        if state["epoch_count"] != (state["step"]-begin)*ACCUM:
            raise RuntimeError("Partial accumulation group on resume")
        totals = Counter(state["totals"])
        for step in range(state["step"]+1,begin+steps+1):
            t0 = time.monotonic()
            bb.mode(training=True)
            head.train()
            group = rows[(step-begin-1)*ACCUM:(step-begin)*ACCUM]
            values,retried = mix.safe_backward(bb,head,ids,group,opt)
            if not all(math.isfinite(v) for v in values.values()):
                raise RuntimeError("Non-finite training loss")
            if step == START+1:
                norms = mix.gradient_norms(bb,head)
            grad = torch.nn.utils.clip_grad_norm_(hp+lp,1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            totals.update(values)
            tokens = sum(r["n"] for r in group)
            state.update(step=step,count=state["count"]+len(group),
                         processed=state["processed"]+tokens,totals=dict(totals),
                         epoch_count=state["epoch_count"]+len(group),
                         retries=state["retries"]+int(retried))
            if step == START+1:
                report_changed(bb,head,parent)
                write(run/"first.json",dict(step=step,source_step=START,changed=True,norms=norms,
                      lora=fingerprint(bb.weights()),locator=fingerprint(head.state_dict()),
                      longest=max(r["n"] for r in group),n=len(group),adamw_states=len(opt.state),
                      loss=values["total"]/len(group),peak_reserved_gib=peak(),rates=list(RATES)))
            progress(run,phase="train",epoch=epoch,step=step,epoch_step=step-begin,
                     end=end,count=state["count"],epoch_count=state["epoch_count"],
                     processed=state["processed"],train_tokens=cfg["train_tokens"],
                     loss=totals["total"]/state["epoch_count"],group_loss=values["total"]/len(group),
                     grad=float(grad),retries=state["retries"],seconds=round(time.monotonic()-t0,2),
                     rates=list(RATES))
            if step == START+1 or step%32 == 0 or step in marks:
                checkpoint(last,bb,head,opt,state)
            if stop:
                print("smoke save verified",step,flush=True)
                return
            evaluate_pending()
    curve = [p for p in state["history"] if "curve" in p]
    best = load(run/"best.pt")
    passes = 1 if smoke else PASSES
    report_changed(bb,head,parent)
    if (state["step"] != end or state["count"] != passes*cfg["n"]
            or state["processed"] != passes*cfg["train_tokens"]
            or [p["step"] for p in curve] != list(marks) or best["step"] != state["best_step"]
            or best["metrics"] != max(state["history"],key=lambda p:p["dev"]["macro_localization_f1"])
            or fingerprint(best["classifier"]) != fingerprint(parent["classifier"])):
        raise ValueError("Training or checkpoint verification failed")
    result = dict(**cfg, changed=True,resumed=resumed,step=end,steps=end,epoch=state["epoch"],
                  evaluations=len(curve),processed=state["processed"],count=state["count"],
                  best_step=state["best_step"],best_dev_macro_f1=state["best_score"],
                  best_sha256=mix.digest(run/"best.pt"),type_mlp_unchanged=True,
                  retries=state["retries"],peak_reserved_gib=peak(),finished=time.time())
    write(run/"complete.json",result)
    print("complete",end,result["best_step"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--stop-after-first",action="store_true")
    args = parser.parse_args()
    if args.stop_after_first and not args.smoke:
        parser.error("--stop-after-first requires --smoke")
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
        main(args.run,args.smoke,args.stop_after_first)
