"""One mixed Echo epoch from the RAGTruth locator + LoRA. No type supervision."""
import argparse
from collections import Counter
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
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.guardian_gate import CHECKPOINT, digest, init
from scripts.rag_mix_tokens import LIMITS
from scripts.report_guardian_gate import scorer
from scripts.report_rag_transfer import _prf
from scripts.train_guardian_binary import factor, fingerprint, peak, write_json
from shroom.backbone import MODEL, REVISION, TAPS
from shroom.guardian_binary import features
from shroom.locator import loss
from shroom.scoring import RAG_CATS, decode
from shroom.train import load, save

SOURCES = ("ragtruth", "ragognize", "techqa", "cuad", "trivia")
SENTENCES = frozenset(SOURCES[2:])
THRESHOLDS = dict(g_thr=.5, tau=.5)
LR_HEAD, LR_LORA = 1e-4, 3e-5
SEED = 13
OFFLOAD_ABOVE = 49152
PARENT = ROOT / "runs/ragtruth-echo/best.pt"


def read_data(directory):
    manifest = json.loads((directory / "ready.json").read_text())
    if (manifest["model"], manifest["revision"], manifest["echo"]) != (MODEL, REVISION, True):
        raise ValueError("Unexpected tokenizer or prompt mode")
    raw = directory / "ids.bin"
    if digest(raw) != manifest["ids"]:
        raise ValueError("Token checksum mismatch")
    ids = np.memmap(raw, dtype="<i4", mode="r")
    sets, seen, offset = {}, set(), 0
    for part, limit in LIMITS.items():
        path = directory / f"{part}.json"
        info = manifest["splits"][part]
        if digest(path) != info["sha256"]:
            raise ValueError(f"{part} checksum mismatch")
        rows = sets[part] = json.loads(path.read_text())
        if len(rows) != info["n"] or {(r["dataset"], bool(r["labels"])) for r in rows} != {
                (s, y) for s in SOURCES for y in (True, False)}:
            raise ValueError(f"Bad {part} labels or size")
        for r in rows:
            if (r["id"] in seen or r["offset"] != offset
                    or not 0 <= r["start"] < r["end"] <= r["n"] <= limit
                    or len(r["offsets"]) != r["end"]-r["start"]
                    or (part == "dev" and bool(r["units"]) != (r["dataset"] in SENTENCES))):
                raise ValueError(f"Invalid record {r['id']} in {part}")
            seen.add(r["id"])
            offset += r["n"]
    if len(ids) != offset:
        raise ValueError("Token count mismatch")
    return ids, sets


def tiny(rows):
    # First backward on untyped positives only. Include worst input and answer lengths.
    chosen = []
    for y in (True, False):
        for name in ("techqa", "cuad", "trivia", "ragtruth", "ragognize"):
            chosen.append(min((r for r in rows if r["dataset"] == name and bool(r["labels"]) == y),
                              key=lambda r: r["n"]))
    if any(s.get("label") is not None for r in chosen[:2] for s in r["labels"]):
        raise ValueError("Expected untyped RAGBench positives")
    for key in (lambda r: r["n"], lambda r: len(r["response"]),
                lambda r: r["n"] if r["n"] <= OFFLOAD_ABOVE else 0):
        worst = max(rows, key=key)
        if worst not in chosen:
            chosen.append(worst)
    return chosen


def forward(bb, head, ids, r):
    idx = r["offset"]
    x = torch.from_numpy(ids[idx:idx+r["n"]].astype(np.int64)).to(bb.device)[None, :]
    h = features(bb, x, slice(r["start"], r["end"]))
    return head(h, r["offsets"], len(r["response"]))


def backward_group(bb, head, ids, group):
    totals = Counter()
    for r in group:
        # Offload saved forward activations of unusually long contracts only.
        ctx = torch.autograd.graph.save_on_cpu() if r["n"] > OFFLOAD_ABOVE else nullcontext()
        with ctx:
            value, terms = loss(forward(bb, head, ids, r), r["labels"])
            (value / len(group)).backward()
        totals.update(total=value.detach(), **terms)
    return {k: v.item() for k,v in totals.items()}


def safe_backward(bb, head, ids, group, opt):
    # An OOM invalidates the entire group. Replay with identical dropout and ranking draws.
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(bb.device)
    opt.zero_grad(set_to_none=True)
    try:
        return backward_group(bb, head, ids, group), False
    except torch.cuda.OutOfMemoryError:
        print("OOM: retry entire group with CPU activation offload", flush=True)
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(gpu_rng, bb.device)
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        return backward_group(bb, head, ids, group), True


def overlap(row, spans):
    """Match sentence IDs on three sets, overlapping intervals on two. Never count whitespace."""
    text = row["response"]
    ink = {i for i,c in enumerate(text) if not c.isspace()}
    def intervals(labels):
        return {(s["start"], s["end"]) for s in labels}
    def covered(bounds):
        return {i for a,b in bounds for i in range(a,b)}
    ref, pred = intervals(row["labels"]), intervals(spans)
    a, b = covered(ref), covered(pred)
    counts = Counter(chars=len(text), selected=len(b), gold_chars=len(a), shared=len(a & b))
    a &= ink
    b &= ink
    if row["dataset"] in SENTENCES:
        units = {tuple(u) for u in row["units"]}
        if not units or not ref <= units:
            raise ValueError("Missing or inconsistent reference sentence units")
        pred = {(i,j) for i,j in units if not b.isdisjoint(range(i,j))}
        hp = hg = len(ref & pred)
    else:
        hp = sum(not a.isdisjoint(range(i,j)) for i,j in pred)
        hg = sum(not b.isdisjoint(range(i,j)) for i,j in ref)
    counts.update(hp=hp, hg=hg, gold=len(ref), pred=len(pred))
    return counts


def summarize(rows, preds):
    if not rows or len(rows) != len(preds) or any(r["id"] != p["id"] for r,p in zip(rows,preds)):
        raise ValueError("Missing or mismatched predictions")
    by_dataset = {}
    for name in SOURCES:
        counts, gate, final = Counter(), [], []
        for r,p in zip(rows, preds, strict=True):
            if r["dataset"] != name:
                continue
            y = int(bool(r["labels"]))
            gate.append(dict(label=y, g=p["g"]))
            final.append(dict(label=y, g=float(bool(p["labels"]))))
            counts.update(overlap(r, p["labels"]))
        loc = _prf(counts["hp"], counts["pred"], counts["hg"], counts["gold"])
        loc["mode"] = "sentence" if name in SENTENCES else "span"
        char = _prf(counts["shared"], counts["selected"], counts["shared"], counts["gold_chars"])
        char["highlighted_fraction"] = counts["selected"] / counts["chars"]
        resp = scorer(final)()
        by_dataset[name] = dict(gate=scorer(gate)(), localization=loc, char=char,
                                response={k:resp[k] for k in ("precision","recall","f1","tp","fp","fn","tn")})
    macro = sum(s["localization"]["f1"] for s in by_dataset.values()) / len(SOURCES)
    return dict(macro_localization_f1=macro, datasets=by_dataset)


@torch.inference_mode()
def evaluate(bb, head, ids, rows):
    bb.mode(training=False)
    head.eval()
    out = []
    for i,r in enumerate(rows,1):
        for attempt in range(2):
            try:
                z = forward(bb, head, ids, r)
                break
            except torch.cuda.OutOfMemoryError:
                if attempt:
                    raise
            gc.collect()
            torch.cuda.empty_cache()
        raw = dict(g=z["g"].sigmoid().item(), p=z["p"].sigmoid().tolist(),
                   bio=z["bio"].argmax(-1).tolist(), types=z["types"].sigmoid().tolist())
        spans = decode(raw, r["response"], categories=RAG_CATS, **THRESHOLDS)
        # Provisional types affect the standard merge only. Do not report them as MLP decisions.
        out.append(dict(id=r["id"], dataset=r["dataset"], g=raw["g"],
                        labels=[dict(start=s["start"], end=s["end"]) for s in spans]))
        del z
        if i % 250 == 0:
            print("dev", i, "/", len(rows), flush=True)
    return summarize(rows, out), out


def gradient_norms(bb, head):
    groups = {"lora": list(bb.weights().values()), "mix": [head.mix]}
    groups.update({k:list(getattr(head, k).parameters())
                   for k in ("project", "char_pos", "refine", "gru", "p", "q", "bio", "gate")})
    if any(p.grad is not None or p.requires_grad for p in head.types.parameters()):
        raise RuntimeError("Unexpected type gradient")
    norms = {}
    for name, params in groups.items():
        if any(p.grad is None for p in params):
            raise RuntimeError(f"No gradient for {name}")
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])).item()
        if not math.isfinite(norm) or norm == 0:
            raise RuntimeError(f"Bad gradient for {name}: {norm}")
        norms[name] = norm
    return norms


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
    train, dev = sets["train"], sets["dev"]
    if args.smoke:
        train, dev = tiny(train), tiny(dev)
    else:
        random.Random(SEED).shuffle(train)
    accum = 2 if args.smoke else 16
    steps = math.ceil(len(train)/accum)
    eval_steps = {steps} if args.smoke else {math.ceil(steps*j/4) for j in range(1,5)}
    cfg = dict(smoke=args.smoke, gpu=gpu, tokens=digest(args.tokens/"ready.json"),
               seed=SEED, model=MODEL, revision=REVISION, taps=list(TAPS), echo=True,
               thresholds=THRESHOLDS, lr_head=LR_HEAD, lr_lora=LR_LORA, accum=accum, epochs=1,
               n=len(train), n_dev=len(dev), train_tokens=sum(r["n"] for r in train),
               offload_above=OFFLOAD_ABOVE, offloads=sum(r["n"] > OFFLOAD_ABOVE for r in train),
               longest_train=max(r["n"] for r in train), longest_dev=max(r["n"] for r in dev),
               sources=dict(Counter(r["dataset"] for r in train)), type_loss=False,
               source=CHECKPOINT, selection="macro_localization_f1",
               order=hashlib.sha256(json.dumps([r["id"] for r in train]).encode()).hexdigest())
    print("config", json.dumps(cfg), flush=True)
    if (run/"config.json").exists() and json.loads((run/"config.json").read_text()) != cfg:
        raise ValueError("Existing run has a different recipe")
    if (run/"complete.json").exists():
        print("Already completed")
        return
    write_json(run/"config.json", cfg)
    if digest(PARENT) != CHECKPOINT:
        raise ValueError("Unexpected RAGTruth checkpoint")
    parent = load(PARENT)
    if parent["thresholds"] != THRESHOLDS or parent["recipe"]["rank"] != 16 or not parent["classifier"]:
        raise ValueError("Wrong thresholds, rank or missing type MLP")
    recipe = dict(parent["recipe"], lr_lora=LR_LORA, lr_locator=LR_HEAD, accum=accum)
    torch.manual_seed(SEED)
    bb, head = init(PARENT, device, stream=False)
    bb.mode(training=True)
    head.train()
    hp = [p for p in head.parameters() if p.requires_grad]
    lp = list(bb.weights().values())
    if ({id(p) for p in bb.model.parameters() if p.requires_grad} != {id(p) for p in lp}
            or any(p.requires_grad for p in head.types.parameters())):
        raise RuntimeError("Unexpected trainable parameters")
    initial = dict(lora=fingerprint(bb.weights()), locator=fingerprint(head.state_dict()),
                   type_mlp=fingerprint(parent["classifier"]), types=fingerprint(head.types.state_dict()))
    if (initial["lora"] != fingerprint(parent["lora"])
            or initial["locator"] != fingerprint(parent["locator"])):
        raise ValueError("Transferred parameters do not match RAGTruth")
    write_json(run/"initial.json", initial)
    opt = torch.optim.AdamW([{"params": hp, "lr": LR_HEAD}, {"params": lp, "lr": LR_LORA}])
    history, totals = [], Counter()
    resume, count, processed, retries, best_score = 0, 0, 0, 0, -1.
    last, best = run/"last.pt", run/"best.pt"
    torch.manual_seed(SEED+2)
    if last.exists():
        state = load(last)
        if state["config"] != cfg or state["initial"] != initial:
            raise ValueError("Invalid resume checkpoint")
        bb.restore(state["lora"])
        head.load_state_dict(state["locator"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        history, best_score, resume = state["history"], state["best_score"], state["step"]
        count, processed, retries = (state[k] for k in ("count","processed","retries"))
        totals.update(state["totals"])
        del state
        print("Resuming after", resume, flush=True)
    start_tokens, t0 = processed, time.monotonic()
    for step in range(resume+1, steps+1):
        bb.mode(training=True)
        head.train()
        group = train[(step-1)*accum:step*accum]
        for pg, lr in zip(opt.param_groups, (LR_HEAD, LR_LORA), strict=True):
            pg["lr"] = lr * factor(step, steps)
        values, retried = safe_backward(bb, head, ids, group, opt)
        if not all(math.isfinite(v) for v in values.values()):
            raise RuntimeError("Non-finite loss")
        retries += int(retried)
        if step == 1:
            check = dict(norms=gradient_norms(bb, head), datasets=[r["dataset"] for r in group],
                         untyped=sum(s.get("label") is None for r in group for s in r["labels"]))
            write_json(run/"gradients.json", check)
            print("gradients", check, flush=True)
        grad = torch.nn.utils.clip_grad_norm_(hp+lp, 1., error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        count += len(group)
        processed += sum(r["n"] for r in group)
        totals.update(values)
        if step == 1:
            if (fingerprint(bb.weights()) == initial["lora"]
                    or fingerprint(head.state_dict()) == initial["locator"]
                    or fingerprint(head.types.state_dict()) != initial["types"]):
                raise RuntimeError("Expected updated LoRA and locator only")
            print("Confirmed updates: LoRA and locator, types frozen", flush=True)
        elapsed = time.monotonic()-t0
        progress = dict(step=step, steps=steps, count=count, n=len(train), tokens=processed,
                        loss=totals["total"]/count, group_loss=values["total"]/len(group), grad=float(grad),
                        tok_s=round((processed-start_tokens)/elapsed), peak_reserved_gib=peak(),
                        free_gib=round(torch.cuda.mem_get_info()[0]/2**30,2), retries=retries,
                        elapsed=round(elapsed,1), timestamp=time.time())
        write_json(run/"progress.json", progress)
        if args.smoke or step <= 3 or step%10 == 0 or step in eval_steps:
            print("progress", json.dumps(progress), flush=True)
        if step in eval_steps:
            scores, preds = evaluate(bb, head, ids, dev)
            metric = scores["macro_localization_f1"]
            report = dict(step=step, dev=scores, train_loss={k:v/count for k,v in totals.items()})
            history.append(report)
            print("dev", step, metric, flush=True)
            if metric > best_score:
                best_score = metric
                save(best, dict(config=cfg, step=step, data_hash=cfg["tokens"], epoch=1, recipe=recipe,
                                thresholds=THRESHOLDS, locator=head.state_dict(),
                                lora={k:v.detach() for k,v in bb.weights().items()},
                                classifier=parent["classifier"], type_report=parent["type_report"],
                                metrics=report))
                write_json(run/"best_dev.json", dict(step=step, predictions=preds))
            write_json(run/"history.json", history)
        if step == 1 or step % 32 == 0 or step in eval_steps:
            save(last, dict(config=cfg, initial=initial, step=step, lora=bb.weights(),
                            locator=head.state_dict(), optimizer=opt.state_dict(), history=history,
                            best_score=best_score, count=count, processed=processed, totals=dict(totals),
                            retries=retries, cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
    if count != len(train) or processed != cfg["train_tokens"]:
        raise ValueError("Incomplete training pass")
    state = load(best)
    if (state["config"] != cfg or state["metrics"]["dev"]["macro_localization_f1"] != best_score
            or fingerprint(state["classifier"]) != initial["type_mlp"]
            or fingerprint(head.types.state_dict()) != initial["types"]
            or fingerprint(state["lora"]) == initial["lora"]
            or fingerprint(state["locator"]) == initial["locator"]):
        raise ValueError("Best checkpoint fails integrity check")
    bb.restore(state["lora"])
    head.load_state_dict(state["locator"])
    result = dict(**cfg, changed=True, type_mlp_unchanged=True, steps=steps, best_step=state["step"],
                  best_dev_macro_f1=best_score, best_sha256=digest(best),
                  retries=retries, peak_reserved_gib=peak(), seconds_this_session=time.monotonic()-started)
    write_json(run/"complete.json", result)
    print("DONE", json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        main(args)
