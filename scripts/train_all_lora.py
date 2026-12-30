"""Train Mixed with the new all-layer RAGTruth model, using the original two-epoch schedule."""
import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_all_lora_qa as qa
from scripts import train_mixed_curve as curve
from scripts import train_rag_mix as mix
from shroom import expanded_lora as expanded
from shroom.train import Recipe, load, save

read, write, digest = curve.read, curve.write, mix.digest
fingerprint = curve.fingerprint
OFFLOAD = 24576
ACCUM = 16
ORDERS = ["6f9be21520dcce18863af258781d8f810adb2f0747c164048d64efe42f16b97d",
          "99d7724660530a131e8e3b6342dae9a26248af06b46ca17f199c016d8224878d"]


def schedule(smoke):
    return [3] if smoke else [e*curve.START + math.ceil(curve.START*q/4)
                              for e in range(2) for q in range(1, 5)]


def rates(step):
    # First pass uses the original warmup/cosine, second holds its final rates.
    if step > curve.START:
        return curve.RATES
    fraction = mix.factor(step, curve.START)
    return mix.LR_HEAD * fraction, mix.LR_LORA * fraction


def smoke_train(rows):
    # Allocate AdamW on short examples. Exercise the longest context after restore.
    short = sorted(rows, key=lambda x:x["n"])
    first = mix.tiny(rows)[:10]
    longest = short[-1]
    boundary = max((x for x in rows if x["n"] <= OFFLOAD), key=lambda x:x["n"])
    chars = max(rows, key=lambda x:len(x["response"]))
    reserved = {r["id"] for r in first + [longest, boundary, chars]}
    pool = iter(r for r in short if r["id"] not in reserved)
    first.extend(next(pool) for _ in range(ACCUM - len(first)))
    second = [longest] + [next(pool) for _ in range(ACCUM-1)]
    tail = [boundary]
    if chars not in first + second + tail:
        tail.append(chars)
    tail.extend(next(pool) for _ in range(13 - len(tail)))
    result = first + second + tail
    if len({r["id"] for r in result}) != 45:
        raise ValueError("Invalid smoke batches")
    return result


def data(smoke):
    tokens = curve.d.TOKENS
    if digest(tokens / "ready.json") != curve.CHECKS[tokens / "ready.json"]:
        raise ValueError("Unexpected token cache")
    ids, sets = mix.read_data(tokens)
    train, dev = sets["train"], sets["dev"]
    if (len(train), len(dev), sum(r["n"] for r in train), max(r["n"] for r in train),
            max(r["n"] for r in dev)) != (16141, 2129, 38636848, 81892, 62942):
        raise ValueError("Unexpected Mixed dataset")
    if smoke:
        sets = dict(train=smoke_train(train), dev=mix.tiny(dev))
        orders = [sets["train"]]
    else:
        orders = [curve.order(train, e) for e in (1, 2)]
        if [curve.keyhash(rows) for rows in orders] != ORDERS:
            raise ValueError("Mixed order changed")
    return ids, sets, orders


def safe_backward(bb, head, ids, group, opt):
    # Restore the entire accumulation group, including dropout and ranking-pair draws.
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state(bb.device)
    opt.zero_grad(set_to_none=True)
    try:
        return mix.backward_group(bb, head, ids, group), False
    except torch.cuda.OutOfMemoryError:
        print("OOM: replay with CPU offload, smaller FFN chunks and cleared allocator", flush=True)
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda, bb.device)
    chunk, above = expanded.MLP_CHUNK, expanded.MLP_CHUNK_ABOVE
    try:
        expanded.MLP_CHUNK, expanded.MLP_CHUNK_ABOVE = 1024, 4096
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            return mix.backward_group(bb, head, ids, group), True
    finally:
        expanded.MLP_CHUNK, expanded.MLP_CHUNK_ABOVE = chunk, above


def init(parent_path, smoke, device):
    proof = read(parent_path.parent / "complete.json")
    source = digest(parent_path)
    if (proof["smoke"] != smoke or proof["source"] is not None or not proof["reload_verified"]
            or source != proof["best_sha256"] or proof["epochs"] != (2 if smoke else 5)):
        raise ValueError("Expected this run's fresh RAGTruth stage")
    parent = load(parent_path)
    if (parent["architecture"] != qa.ARCHITECTURE or parent["smoke"] != smoke
            or parent["thresholds"] != mix.THRESHOLDS or parent["epoch"] != proof["best_epoch"]
            or not parent["classifier"] or parent["data_hash"] != proof["data_hash"]):
        raise ValueError("Incompatible RAGTruth weights or thresholds")
    recipe = Recipe(rank=32, task="rag", revision=mix.REVISION)
    if Recipe(**parent["recipe"]) != recipe:
        raise ValueError("Different base recipe")
    torch.manual_seed(mix.SEED)
    bb, head, meta = qa.setup(recipe, device)
    if meta != parent["expanded"]:
        raise ValueError("LoRA module layout changed")
    bb.restore(parent["lora"])
    head.load_state_dict(parent["locator"])
    initial = dict(lora=fingerprint(bb.weights()), locator=fingerprint(head.state_dict()),
                   types=fingerprint(head.types.state_dict()), classifier=fingerprint(parent["classifier"]))
    if initial["lora"] != fingerprint(parent["lora"]) or initial["locator"] != fingerprint(parent["locator"]):
        raise ValueError("QA to Mixed weight transfer failed")
    print("verified fresh QA parent", source, "epoch", parent["epoch"], meta, flush=True)
    return bb, head, parent, initial, source


def check_state(state, cfg, orders):
    step = state["step"]
    steps = math.ceil(cfg["n"]/ACCUM)
    if not 1 <= step <= cfg["evaluation_steps"][-1] or state["config"] != cfg:
        raise ValueError("Incompatible training state")
    epoch, offset = divmod(step - 1, steps)
    used = min((offset + 1)*ACCUM, cfg["n"])
    processed = epoch * cfg["train_tokens"] + sum(r["n"] for r in orders[epoch][:used])
    done = [p["step"] for p in state["history"]]
    before = [s for s in cfg["evaluation_steps"] if s < step]
    if (state["count"] != epoch * cfg["n"] + used or state["processed"] != processed
            or state["epoch"] != epoch+1 or state["epoch_count"] != used
            or (done != before and not (step in cfg["evaluation_steps"] and done == before + [step]))):
        raise ValueError("Bad sample cursor or missing evaluation")


def check_optimizer(optimizer, step):
    slots = optimizer["state"]
    if (len(slots) != 680 or any(int(v["step"].item()) != step for v in slots.values())
            or tuple(g["lr"] for g in optimizer["param_groups"]) != rates(step)):
        raise ValueError("Wrong Mixed AdamW moments or learning rate")


def checkpoint(run, state, bb, head, opt):
    optimizer = opt.state_dict()
    check_optimizer(optimizer, state["step"])
    save(run / "last.pt", dict(state, lora=bb.weights(), locator=head.state_dict(),
                               optimizer=optimizer, cpu_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state(bb.device)))


def restore(run, cfg, initial, orders, bb, head, opt):
    state = load(run / "last.pt")
    check_state(state, cfg, orders)
    if state["initial"] != initial:
        raise ValueError("Different initial weights")
    check_optimizer(state["optimizer"], state["step"])
    lora, locator = state.pop("lora"), state.pop("locator")
    bb.restore(lora)
    head.load_state_dict(locator)
    opt.load_state_dict(state.pop("optimizer"))
    check_optimizer(opt.state_dict(), state["step"])
    cpu, cuda = state.pop("cpu_rng"), state.pop("cuda_rng")
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda, bb.device)
    if (fingerprint(bb.weights()) != fingerprint(lora) or fingerprint(head.state_dict()) != fingerprint(locator)
            or not torch.equal(cpu, torch.get_rng_state())
            or not torch.equal(cuda, torch.cuda.get_rng_state(bb.device))):
        raise ValueError("Weights or random generator restoration mismatch")
    print("restored", state["step"], "AdamW", len(opt.state), "RNG verified", flush=True)
    return state


def evaluate_pending(run, state, bb, head, opt, parent, ids, sets):
    step, cfg = state["step"], state["config"]
    if step not in cfg["evaluation_steps"] or any(x["step"] == step for x in state["history"]):
        return
    bb.mode(training=False)
    head.eval()
    stamp = dict(step=step, lora=fingerprint(bb.weights()), locator=fingerprint(head.state_dict()))
    curve.progress(run, phase="dev_eval", step=step, count=0, n=len(sets["dev"]))
    dev, preds = curve.score_split(run, "dev", sets["dev"], step, stamp, bb, head, ids)
    loc, final = curve.dev_scores(sets["dev"], preds, dev)
    directory = run / "eval" / str(step)
    write(directory / "dev.json", dict(step=step, predictions=final))
    scores = dict(dev=dev)
    if step in cfg["train_eval_steps"]:
        scores["train"], _ = curve.score_split(run, "train", sets["train"], step, stamp, bb, head, ids)
    for split, result in scores.items():
        micro = result["micro"]
        if (micro["n"] != len(sets[split]) or
                micro["positives"] != sum(bool(r["labels"]) for r in sets[split])):
            raise ValueError("Incomplete evaluation")
    report = dict(step=step, epoch=state["epoch"], dev=loc, curve=scores,
                  train_loss={k:v/state["epoch_count"] for k,v in state["totals"].items()})
    recipe = dict(parent["recipe"], lr_lora=mix.LR_LORA, lr_locator=mix.LR_HEAD, accum=ACCUM)
    snap = directory / "model.pt"
    save(snap, dict(config=cfg, step=step, data_hash=cfg["tokens"], epoch=state["epoch"], recipe=recipe,
                    architecture=qa.ARCHITECTURE, expanded=cfg["expanded"], thresholds=mix.THRESHOLDS,
                    locator=head.state_dict(), lora=bb.weights(), classifier=parent["classifier"],
                    type_report=parent["type_report"], metrics=report))
    if loc["macro_localization_f1"] > state["best_score"]:
        state.update(best_score=loc["macro_localization_f1"], best_step=step)
        curve.copy_atomic(snap, run / "best.pt")
        curve.copy_atomic(directory / "dev.json", run / "best_dev.json")
    state["history"].append(report)
    write(run / "history.json", state["history"])
    checkpoint(run, state, bb, head, opt)
    print("evaluated", step, loc["macro_localization_f1"], "best", state["best_step"], flush=True)


def train(args):
    run, smoke = args.run.resolve(), args.smoke
    parent_path = args.parent.resolve()
    if parent_path != run.parent / ("qa_smoke" if smoke else "qa") / "best.pt":
        raise ValueError("Use the matching QA stage in the same experiment")
    run.mkdir(parents=True, mode=0o700, exist_ok=True)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if torch.cuda.device_count() != 1 or gpu != "GPU-" + str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Expected one GPU selected by UUID")
    device = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info()
    if free < 68 * 2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.86, (free - 7*2**30)/total))
    mix.OFFLOAD_ABOVE = OFFLOAD
    ids, sets, orders = data(smoke)
    bb, head, parent, initial, source = init(parent_path, smoke, device)
    meta = parent["expanded"]
    train, dev = sets["train"], sets["dev"]
    cfg = dict(smoke=smoke, gpu=gpu, source=source, source_epoch=parent["epoch"],
               architecture=qa.ARCHITECTURE, expanded=meta, model=mix.MODEL, revision=mix.REVISION,
               seed=mix.SEED, taps=list(mix.TAPS), echo=True, type_loss=False, thresholds=mix.THRESHOLDS,
               lr_head=mix.LR_HEAD, lr_lora=mix.LR_LORA, second_epoch_rates=list(curve.RATES),
               selection="macro_localization_f1", accum=ACCUM, n=len(train), n_dev=len(dev),
               epochs=len(orders), evaluation_steps=schedule(smoke),
               train_eval_steps=[3] if smoke else [1009, 2018], orders=[curve.keyhash(r) for r in orders],
               longest_train=max(r["n"] for r in train), longest_dev=max(r["n"] for r in dev),
               offload_above=OFFLOAD, offloads=sum(r["n"]>OFFLOAD for r in train),
               tokens=digest(curve.d.TOKENS/"ready.json"), train_tokens=sum(r["n"] for r in train),
               code={p.name:digest(p) for p in (Path(__file__), Path(qa.__file__), Path(expanded.__file__),
                     Path(curve.__file__), Path(mix.__file__), Path(curve.d.__file__),
                     ROOT/"shroom/locator.py", ROOT/"shroom/backbone.py", ROOT/"shroom/guardian_binary.py")})
    for name, value in (("config.json", cfg), ("initial.json", initial)):
        if (run/name).exists() and read(run/name) != value:
            raise ValueError(f"{name} changed")
        write(run/name, value)
    resumed = (run/"last.pt").is_file()
    if smoke and not resumed and not args.stop_after_first:
        raise ValueError("Smoke 2 requires the independent smoke 1 checkpoint")
    controls = dev[:10]
    if smoke and not resumed:
        bb.mode(training=False)
        head.eval()
        ref = [curve.predict(bb, head, ids, row) for row in controls]
    # Original training, loss and decoder are imported unchanged. Only the detached
    # Mixed process switches the feature extractor to checkpoint all 48 blocks.
    mix.features = expanded.features
    if smoke and not resumed:
        if [curve.predict(bb, head, ids, row) for row in controls] != ref:
            raise ValueError("All-layer feature path changed control predictions")
        print("parity", len(controls), flush=True)
    bb.mode(training=True)
    hp = [p for p in head.parameters() if p.requires_grad]
    lp = list(bb.weights().values())
    if (len(hp) != 24 or len(lp) != 656 or any(p.requires_grad for p in head.types.parameters())
            or {id(p) for p in bb.model.parameters() if p.requires_grad} != {id(p) for p in lp}):
        raise RuntimeError("Unexpected trainable parameters")
    opt = torch.optim.AdamW([dict(params=hp, lr=mix.LR_HEAD), dict(params=lp, lr=mix.LR_LORA)])
    torch.manual_seed(mix.SEED+2)
    state = (restore(run, cfg, initial, orders, bb, head, opt) if resumed else
             dict(config=cfg, initial=initial, step=0, epoch=1, epoch_count=0, count=0, processed=0,
                  retries=0, totals={}, history=[], best_step=None, best_score=-1.))
    if args.stop_after_first and resumed:
        if state["step"] != 1 or not (run/"first.json").exists():
            raise ValueError("Unexpected first smoke state")
        return
    if smoke and resumed and state["step"] == 1:
        proof = read(run/"first.json")
        if fingerprint(bb.weights()) != proof["lora"] or fingerprint(head.state_dict()) != proof["locator"]:
            raise ValueError("Smoke restore weight mismatch")
    evaluate_pending(run, state, bb, head, opt, parent, ids, sets)
    steps = math.ceil(len(train)/ACCUM)
    for step in range(state["step"]+1, schedule(smoke)[-1]+1):
        epoch, offset = divmod(step-1, steps)
        if state["epoch"] != epoch+1:
            state.update(epoch=epoch+1, epoch_count=0, totals={})
        group = orders[epoch][offset*ACCUM:(offset+1)*ACCUM]
        t0 = time.monotonic()
        bb.mode(training=True)
        head.train()
        for pg, lr in zip(opt.param_groups, rates(step), strict=True):
            pg["lr"] = lr
        longest = max(r["n"] for r in group)
        if smoke or longest > OFFLOAD:
            print("batch", step, "longest", longest, "offload", longest > OFFLOAD, flush=True)
        values, retried = safe_backward(bb, head, ids, group, opt)
        if not all(math.isfinite(v) for v in values.values()):
            raise RuntimeError("Nonfinite loss")
        if step == 1 or smoke:
            norms = mix.gradient_norms(bb, head)
            # If warmup is selected, all downs initially have zero derivative.
            if step > 1 or parent["epoch"] > 1:
                norms.update(qa.joint_norms(bb, head))
            print("gradients", step, norms, flush=True)
        grad = torch.nn.utils.clip_grad_norm_(hp+lp, 1., error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        totals = Counter(state["totals"])
        totals.update(values)
        state.update(step=step, count=state["count"]+len(group),
                     epoch_count=state["epoch_count"]+len(group), totals=dict(totals),
                     processed=state["processed"]+sum(r["n"] for r in group),
                     retries=state["retries"]+int(retried))
        if step == 1:
            curve.report_changed(bb, head, parent)
            proof = dict(smoke=smoke, step=step, adapters=meta["adapters"], layers=meta["layers"],
                         parity=True if smoke else None, norms=norms, lora=fingerprint(bb.weights()),
                         locator=fingerprint(head.state_dict()), adamw_states=len(opt.state),
                         source=source, rates=list(rates(step)), peak_reserved_gib=curve.peak())
        curve.progress(run, phase="train", epoch=epoch+1, step=step, epoch_step=offset+1,
                       end=schedule(smoke)[-1], count=state["count"], epoch_count=state["epoch_count"],
                       processed=state["processed"], train_tokens=cfg["train_tokens"],
                       loss=totals["total"]/state["epoch_count"], group_loss=values["total"]/len(group),
                       grad=float(grad), retries=state["retries"], seconds=round(time.monotonic()-t0, 2),
                       longest=longest, rates=list(rates(step)))
        if step == 1 or step % 32 == 0 or step in cfg["evaluation_steps"] or smoke:
            checkpoint(run, state, bb, head, opt)
        if step == 1:
            write(run/"first.json", proof)
            if args.stop_after_first:
                print("smoke step saved", flush=True)
                return
        evaluate_pending(run, state, bb, head, opt, parent, ids, sets)
    check_state(state, cfg, orders)
    best = load(run/"best.pt")
    chosen = max(state["history"], key=lambda x:x["dev"]["macro_localization_f1"])
    if ([x["step"] for x in state["history"]] != cfg["evaluation_steps"]
            or [x["step"] for x in state["history"] if "train" in x["curve"]] != cfg["train_eval_steps"]
            or state["processed"] != len(orders)*cfg["train_tokens"]
            or best["metrics"] != chosen or best["config"] != cfg or best["step"] != state["best_step"]
            or fingerprint(best["classifier"]) != initial["classifier"]):
        raise RuntimeError("Incomplete Mixed result or bad selection")
    bb.restore(best["lora"])
    head.load_state_dict(best["locator"])
    curve.report_changed(bb, head, parent)
    bb.mode(training=False)
    head.eval()
    refs = {r["id"]:r for r in read(run/"best_dev.json")["predictions"]}
    for row in controls:
        curve.d.verify_reference(curve.predict(bb, head, ids, row), refs[row["id"]])
    result = dict(cfg, best_sha256=digest(run/"best.pt"), best_step=best["step"], changed=True,
                  best_dev_macro_f1=state["best_score"], count=state["count"], processed=state["processed"],
                  steps=state["step"], resumed=resumed, evaluations=len(state["history"]), reload_verified=True,
                  type_mlp_unchanged=True, peak_reserved_gib=curve.peak(), retries=state["retries"],
                  finished=time.time())
    write(run/"complete.json", result)
    curve.progress(run, phase="complete", step=state["step"], epoch=state["epoch"], best_step=best["step"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after-first", action="store_true")
    args = parser.parse_args()
    if args.stop_after_first and not args.smoke:
        parser.error("--stop-after-first requires --smoke")
    os.umask(0o077)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        train(args)
