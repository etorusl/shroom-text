"""One reproducible Guardian Gate run. Use guardian_binary_queue.py to run both."""
import argparse
from contextlib import nullcontext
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
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shroom.backbone import Backbone, MODEL, REVISION, TAPS
from shroom.guardian_binary import BinaryHead, configure_attention, features
from shroom.train import load, save
from scripts.guardian_gate import CHECKPOINT, digest
from scripts.report_guardian_gate import scorer, report, save as save_report

SEED = 13
RANK = 16
LIMIT = 32768
LR_HEAD = 2e-4
LR_LORA = 5e-5


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fingerprint(tensors):
    h = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def read_data(directory):
    manifest = json.loads((directory / "ready.json").read_text())
    if (manifest["model"], manifest["revision"], manifest["echo"]) != (MODEL, REVISION, True):
        raise ValueError("Unexpected tokenizer or prompt mode")
    raw = directory / "ids.bin"
    if digest(raw) != manifest["ids"]:
        raise ValueError("Token checksum mismatch")
    ids = np.memmap(raw, dtype="<i4", mode="r")
    sets, seen, offset = {}, set(), 0
    for part in ("test", "dev", "train"):
        path = directory / f"{part}.json"
        info = manifest["splits"][part]
        if digest(path) != info["sha256"]:
            raise ValueError(f"{part} checksum mismatch")
        rows = sets[part] = json.loads(path.read_text())
        if len(rows) != info["n"] or {r["label"] for r in rows} != {0, 1}:
            raise ValueError(f"Bad {part} labels or size")
        for r in rows:
            if (r["id"] in seen or r["offset"] != offset
                    or not 0 <= r["start"] < r["end"] <= r["n"] <= LIMIT):
                raise ValueError(f"Invalid record in {part}")
            seen.add(r["id"])
            offset += r["n"]
    if len(ids) != offset:
        raise ValueError("Token count mismatch")
    return ids, sets


def tiny(rows):
    # Exercise the largest real sequence plus short inputs of both labels.
    ordered = sorted(rows, key=lambda x: x["n"])
    chosen = [ordered[-1]]
    for y in (0, 1, 0):
        chosen.append(next(r for r in ordered if r["label"] == y and r not in chosen))
    return chosen


def init_model(bb, head, kind, checkpoint):
    if kind == "transfer":
        if digest(checkpoint) != CHECKPOINT:
            raise ValueError("Unexpected RAGTruth checkpoint")
        state = load(checkpoint)
        cfg = state["recipe"]
        if (state["epoch"] != 4 or cfg["task"] != "rag" or cfg["single"]
                or cfg["model"] != MODEL or cfg["revision"] != REVISION
                or tuple(cfg["taps"]) != TAPS or cfg["rank"] != RANK):
            raise ValueError("Incompatible transfer settings")
        bb.restore(state["lora"])
        with torch.no_grad():
            head.mix.copy_(state["locator"]["mix"])
    elif kind != "scratch":
        raise ValueError(kind)
    elif torch.count_nonzero(head.mix) or any(t.detach().count_nonzero() for k,t in bb.weights().items()
                                               if k.endswith(".up")):
        raise ValueError("Scratch must start with zero LoRA update and uniform mix")


def logit(bb, head, ids, row):
    start = row["offset"]
    x = torch.from_numpy(ids[start:start+row["n"]].astype(np.int64)).to(bb.device)[None, :]
    return head(features(bb, x, slice(row["start"], row["end"])))


def backward_group(bb, head, ids, group):
    total = 0.
    for row in group:
        z = logit(bb, head, ids, row)
        loss = F.binary_cross_entropy_with_logits(z, z.new_tensor(float(row["label"])))
        (loss / len(group)).backward()
        total += loss.detach().item()
    return total


def safe_backward(bb, head, ids, group, opt):
    # No optimizer update has occurred if backward fails. Undo all partial
    # gradients, restore dropout masks and replay the whole group with CPU offload.
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(bb.device)
    opt.zero_grad(set_to_none=True)
    try:
        return backward_group(bb, head, ids, group), False
    except torch.cuda.OutOfMemoryError:
        print("OOM: retrying entire accumulation group with CPU activation offload", flush=True)
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(gpu_rng, bb.device)
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        return backward_group(bb, head, ids, group), True


@torch.inference_mode()
def evaluate(bb, head, ids, rows):
    bb.mode(training=False)
    head.eval()
    out = []
    for r in rows:
        prob = float(logit(bb, head, ids, r).sigmoid().item())
        if not math.isfinite(prob):
            raise ValueError("Non-finite probability")
        out.append(dict(id=r["id"], g=prob, tokens=r["n"], truncated=False,
                        **{k: r[k] for k in ("kind","domain","cluster","origin","label")}))
    return out


def factor(step, total):
    warmup = max(1, round(0.05 * total))
    if step <= warmup:
        return step / warmup
    return .1 + .9 * .5 * (1 + math.cos(math.pi * (step-warmup)/(total-warmup)))


def peak():
    return round(torch.cuda.max_memory_reserved()/2**30, 2)


def main(args):
    started = time.monotonic()
    run = args.run
    run.mkdir(parents=True, mode=0o700, exist_ok=True)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if torch.cuda.device_count() != 1 or gpu != "GPU-" + str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Expected exactly the explicitly selected GPU")
    device = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info()
    if free < 58 * 2**30:
        raise RuntimeError(f"Only {free/2**30:.1f} GiB free before loading")
    torch.cuda.set_per_process_memory_fraction(min(.84, (free - 6*2**30)/total))
    ids, sets = read_data(args.tokens)
    if args.smoke:
        # Use validation data for both evaluation checks. Leave the test set unseen.
        train = tiny(sets["train"])
        dev = tiny(sets["dev"])
        test = dev
    else:
        train, dev, test = sets["train"], sets["dev"], sets["test"]
        random.Random(SEED).shuffle(train)
    accum = 2 if args.smoke else 16
    steps = math.ceil(len(train)/accum)
    eval_steps = {math.ceil(steps*j/4) for j in range(1, 5)}
    cfg = dict(init=args.init, smoke=args.smoke, gpu=gpu, tokens=digest(args.tokens/"ready.json"),
               seed=SEED, rank=RANK, model=MODEL, revision=REVISION, taps=list(TAPS), echo=True,
               threshold=.5, lr_head=LR_HEAD, lr_lora=LR_LORA, accum=accum, epochs=1,
               n=len(train), n_dev=len(dev), n_test=len(test), train_tokens=sum(r["n"] for r in train),
               source=CHECKPOINT if args.init=="transfer" else None,
               order=hashlib.sha256(json.dumps([r["id"] for r in train]).encode()).hexdigest())
    print("config", json.dumps(cfg), flush=True)
    if (run/"config.json").exists() and json.loads((run/"config.json").read_text()) != cfg:
        raise ValueError("Existing run has a different recipe")
    if (run/"complete.json").exists():
        print("Already completed")
        return
    write_json(run/"config.json", cfg)
    torch.manual_seed(SEED)
    bb = Backbone.load(MODEL, device, REVISION, TAPS, RANK)
    configure_attention(bb)
    torch.manual_seed(SEED+1)
    head = BinaryHead(bb.hidden).to(device)
    init_model(bb, head, args.init, ROOT/"runs/ragtruth-echo/best.pt")
    bb.mode(training=True)
    params = list(head.parameters()) + list(bb.weights().values())
    if sum(p.requires_grad for p in bb.model.parameters()) != len(bb.weights()):
        raise RuntimeError("Unexpected trainable base parameter")
    base_lora = fingerprint(bb.weights())
    initial_mix = head.mix.detach().clone()
    initial = dict(mlp_init=fingerprint(head.classifier.state_dict()),
                   model_init=fingerprint({**bb.weights(), "mix": head.mix}),
                   mix_init=initial_mix.tolist(), lora_init=base_lora)
    write_json(run/"initial.json", initial)
    print("initial", initial, "longest", max(r["n"] for r in train), flush=True)
    opt = torch.optim.AdamW([{"params": head.parameters(), "lr": LR_HEAD},
                             {"params": list(bb.weights().values()), "lr": LR_LORA}])
    history = []
    resume, count, processed, loss_sum, retries, best_auc = 0, 0, 0, 0., 0, -1.
    last, best = run/"last.pt", run/"best.pt"
    torch.manual_seed(SEED+2)
    if last.exists():
        state = load(last)
        if state["config"] != cfg or state["initial"] != initial:
            raise ValueError("Invalid resume checkpoint")
        bb.restore(state["lora"])
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        history, best_auc, resume = state["history"], state["best_auc"], state["step"]
        count, processed, loss_sum, retries = (state[k] for k in ("count","processed","loss_sum","retries"))
        del state
        print("Resuming after", resume, flush=True)
    start_tokens, t0 = processed, time.monotonic()
    for step in range(resume+1, steps+1):
        bb.mode(training=True)
        head.train()
        group = train[(step-1)*accum:step*accum]
        for pg, lr in zip(opt.param_groups, (LR_HEAD, LR_LORA), strict=True):
            pg["lr"] = lr * factor(step, steps)
        value, retried = safe_backward(bb, head, ids, group, opt)
        if not math.isfinite(value):
            raise RuntimeError("Non-finite loss")
        retries += int(retried)
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        count += len(group)
        processed += sum(r["n"] for r in group)
        loss_sum += value
        if step == 1:
            if (fingerprint(bb.weights()) == initial["lora_init"]
                    or fingerprint(head.classifier.state_dict()) == initial["mlp_init"]
                    or torch.equal(head.mix.detach(), initial_mix)):
                raise RuntimeError("LoRA, mix and MLP must all change on the first update")
            print("Confirmed updates: LoRA, mix, classifier", flush=True)
        elapsed = time.monotonic()-t0
        progress = dict(step=step, steps=steps, count=count, n=len(train), tokens=processed,
                        loss=loss_sum/count, group_loss=value/len(group), grad=float(grad),
                        tok_s=round((processed-start_tokens)/elapsed), peak_reserved_gib=peak(),
                        free_gib=round(torch.cuda.mem_get_info()[0]/2**30,2), retries=retries,
                        elapsed=round(elapsed,1), timestamp=time.time())
        write_json(run/"progress.json", progress)
        if step <= 3 or step%10 == 0 or step in eval_steps:
            print("progress", json.dumps(progress), flush=True)
        if step in eval_steps:
            scores = scorer(evaluate(bb, head, ids, dev))()
            history.append(dict(step=step, metrics=scores))
            print("dev", step, scores, flush=True)
            if scores["auroc"] > best_auc:
                best_auc = scores["auroc"]
                save(best, dict(config=cfg, step=step, lora=bb.weights(),
                                head=head.state_dict(), dev=scores))
            write_json(run/"history.json", history)
        if step == 1 or step % 32 == 0 or step in eval_steps:
            save(last, dict(config=cfg, initial=initial, step=step, lora=bb.weights(),
                            head=head.state_dict(), optimizer=opt.state_dict(), history=history,
                            best_auc=best_auc, count=count, processed=processed, loss_sum=loss_sum,
                            retries=retries, cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
    if count != len(train) or processed != cfg["train_tokens"]:
        raise ValueError("Incomplete training pass")
    state = load(best)
    if state["config"] != cfg or state["dev"]["auroc"] != best_auc:
        raise ValueError("Best checkpoint does not match run")
    bb.restore(state["lora"])
    head.load_state_dict(state["head"])
    pred = evaluate(bb, head, ids, test)
    write_json(run/"predictions.json", pred)
    metrics = report(pred)
    save_report(run/"report", metrics)
    result = dict(**cfg, **initial, changed=True, steps=steps, best_step=state["step"],
                  best_dev_auc=best_auc, evaluated="dev_smoke" if args.smoke else "test",
                  metrics=metrics["overall"], retries=retries, peak_reserved_gib=peak(),
                  seconds_this_session=time.monotonic()-started)
    write_json(run/"complete.json", result)
    print("DONE", json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--init", choices=("transfer","scratch"), required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        main(args)
