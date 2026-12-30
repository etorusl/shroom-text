"""Parameter-matched character Transformer in the one-epoch mixed RAG training run."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.guardian_gate import CHECKPOINT, digest, init
from scripts.train_guardian_binary import factor, fingerprint, peak, write_json
from scripts.train_rag_mix import (LR_HEAD, LR_LORA, OFFLOAD_ABOVE, PARENT, SEED, THRESHOLDS,
                                   evaluate, read_data, safe_backward, tiny)
from shroom.backbone import MODEL, REVISION, TAPS
from shroom.encoder_locator import build_head
from shroom.train import load, save

ARCHITECTURE = "transformer_encoder"
REFERENCE_TOKENS = "8dbf0689b42b61f460a5c5853f32d9428f91e9d1f796fe82953a3c7f3137a568"
REFERENCE_ORDER = "6f9be21520dcce18863af258781d8f810adb2f0747c164048d64efe42f16b97d"


def code_hashes():
    paths = ("scripts/train_encoder_mix.py", "shroom/encoder_locator.py", "scripts/train_rag_mix.py",
             "scripts/train_guardian_binary.py", "scripts/guardian_gate.py", "scripts/rag_mix_tokens.py",
             "scripts/report_guardian_gate.py", "scripts/report_rag_transfer.py", "shroom/locator.py",
             "shroom/scoring.py", "shroom/guardian_binary.py", "shroom/backbone.py", "shroom/train.py")
    return {f:digest(ROOT/f) for f in paths}


def initialization(bb, head, parent):
    lora = fingerprint(bb.weights())
    if lora != fingerprint(parent["lora"]):
        raise ValueError("LoRA initialization mismatch")
    shared = {k:v for k,v in parent["locator"].items() if not k.startswith("gru.")}
    restored = {k:v for k,v in head.state_dict().items() if not k.startswith("encoder.")}
    if shared.keys() != restored.keys() or fingerprint(shared) != fingerprint(restored):
        raise ValueError("Transferred parameters do not match RAGTruth")
    return dict(lora=lora, locator=fingerprint(head.state_dict()), shared=fingerprint(shared),
                encoder=fingerprint(head.encoder.state_dict()), type_mlp=fingerprint(parent["classifier"]),
                types=fingerprint(head.types.state_dict()))


def reload_best(bb, head, state, initial):
    bb.restore(state["lora"])
    head.load_state_dict(state["locator"], strict=True)
    if (fingerprint(bb.weights()) != fingerprint(state["lora"])
            or fingerprint(head.state_dict()) != fingerprint(state["locator"])
            or fingerprint(head.types.state_dict()) != initial["types"]
            or fingerprint(head.encoder.state_dict()) == initial["encoder"]):
        raise ValueError("Failed to restore the trained encoder")


def gradient_norms(bb, head):
    groups = {"lora": list(bb.weights().values()), "mix": [head.mix]}
    groups.update({k:list(getattr(head, k).parameters())
                   for k in ("project", "char_pos", "refine", "encoder", "p", "q", "bio", "gate")})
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
    if cfg["tokens"] != REFERENCE_TOKENS or (not args.smoke and cfg["order"] != REFERENCE_ORDER):
        raise ValueError("Expected the frozen mixed data and training order")
    cfg.update(architecture=ARCHITECTURE, code=code_hashes(), eval_steps=sorted(eval_steps),
               encoder=dict(dim=768, layers=1, heads=12, ff_dim=192, norm="pre", dropout=0.,
                            attention="noncausal_sdpa_bf16", positions="sinusoidal_char",
                            parameters=2661312, replaces_gru_parameters=2658816))
    print("config", json.dumps(cfg), flush=True)
    if (run/"config.json").exists() and json.loads((run/"config.json").read_text()) != cfg:
        raise ValueError("Existing run has a different recipe")
    if (run/"complete.json").exists():
        proof = json.loads((run/"complete.json").read_text())
        if (proof["best_sha256"] != digest(run/"best.pt") or not proof["reload_verified"]
                or not proof["encoder_updated"] or any(proof[k]!=v for k,v in cfg.items())):
            raise ValueError("Invalid completed encoder run")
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
    bb, old = init(PARENT, device, stream=False)
    if fingerprint(old.state_dict()) != fingerprint(parent["locator"]):
        raise ValueError("Bad parent locator")
    torch.manual_seed(SEED)
    head = build_head(old)
    if (sum(p.numel() for p in old.gru.parameters()) != cfg["encoder"]["replaces_gru_parameters"]
            or sum(p.numel() for p in head.encoder.parameters()) != cfg["encoder"]["parameters"]
            or head.encoder.n_heads != cfg["encoder"]["heads"]):
        raise ValueError("Unexpected encoder dimensions")
    del old
    bb.mode(training=True)
    head.train()
    hp = [p for p in head.parameters() if p.requires_grad]
    lp = list(bb.weights().values())
    if ({id(p) for p in bb.model.parameters() if p.requires_grad} != {id(p) for p in lp}
            or any(p.requires_grad for p in head.types.parameters())):
        raise RuntimeError("Unexpected trainable parameters")
    initial = initialization(bb, head, parent)
    if (run/"initial.json").exists() and json.loads((run/"initial.json").read_text()) != initial:
        raise ValueError("Initial weights differ from the saved run")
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
                    or fingerprint(head.encoder.state_dict()) == initial["encoder"]
                    or fingerprint(head.types.state_dict()) != initial["types"]):
                raise RuntimeError("Expected updated LoRA and locator only")
            print("Confirmed updates to LoRA and Transformer, types frozen", flush=True)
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
    reload_best(bb, head, state, initial)
    if [r["step"] for r in history] != sorted(eval_steps) or state["step"] != max(
            history, key=lambda x:x["dev"]["macro_localization_f1"])["step"]:
        raise ValueError("Missing or incorrect dev selection")
    result = dict(**cfg, encoder_updated=True, reload_verified=True, changed=True, type_mlp_unchanged=True, steps=steps, best_step=state["step"],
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
    os.umask(0o077)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        main(args)
