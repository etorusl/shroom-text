"""One RAGTruth QA-only token detector, then a paired test against ragtruth-echo."""
import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import token_qa_backbone as bk
from shroom.rag_data import ensure_disjoint, load_rag
from shroom.token_locator import TokenLocator, decode, targets, token_loss
from shroom.train import load, save
from shroom.untyped_metrics import untyped_scores

DATA = Path("data/ragtruth-qa")
BASELINE = Path("runs/ragtruth-echo/test/predictions.jsonl")
DIGESTS = {
    DATA/"train.jsonl": "2f082978bd4a97972c7c62ae0f01c98aa7a0460683a65509516b10bc879a8092",
    DATA/"dev.jsonl": "041fc3db0390391fa47adf8ba1237b77e26b2a7f1c2f2d3b922ee2ad298e2c94",
    DATA/"test.jsonl": "7c4ef27c1dd036332d531b884fba9b1cc476e4f151ceeb4edc10315b5f358e61",
    BASELINE: "428cc0786217b2861bd6a15a25267f549f1480c323577dc56f8a93d04dea1d57",
}
SEED, EPOCHS, BATCH, BUDGET = 13, 5, 16, 4096


def write(path, obj, lines=False):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for x in (obj if lines else [obj]):
            f.write(json.dumps(x, allow_nan=False, indent=None if lines else 2)+"\n")
    tmp.replace(path)


def optimizer(bb, head):
    return torch.optim.AdamW([dict(params=list(head.parameters()), lr=3e-4),
                              dict(params=list(bb.weights().values()), lr=1e-4)])


def backward(bb, head, rows, gold, joint, budget):
    value = 0.
    for group in bk.batches(rows, budget):
        features = bk.upper(bb, group, checkpointing=joint)
        loss = sum(token_loss(head(h), gold[e.uid]) for h, e in zip(features, group, strict=True))
        (loss/len(rows)).backward()
        value = value + loss.detach()
        del features, loss
    return value.item()


def step(bb, head, opt, rows, gold, joint, budget, log, check=None):
    rng = torch.cuda.get_rng_state()
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            loss = backward(bb, head, rows, gold, joint, budget)
            break
        except torch.cuda.OutOfMemoryError:
            if max(len(g) for g in bk.batches(rows, budget)) == 1:
                raise
            budget //= 2
        # No optimizer step has been taken. Replay the entire effective batch.
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.set_rng_state(rng)
        log(phase="retry", budget=budget)
    params = [p for g in opt.param_groups for p in g["params"] if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    if check:
        check(norm)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss, budget


def smoke(bb, head, train, gold, log):
    snapshot = {k:v.detach().cpu().clone() for k,v in bb.weights().items()}
    initial = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    bb.mode(training=True)
    head.train()
    rows = sorted(train, key=lambda e:-e.n)[:4] + [e for e in train if (gold[e.uid]==1).any()][:4]
    budget = BUDGET
    with torch.random.fork_rng(devices=[0]):
        opt = optimizer(bb, head)
        for i in (1, 2):
            def check(norm):
                def gradient(params):
                    return torch.stack([p.grad.norm() for p in params]).norm().item()
                up = gradient(m.up for m in bb.adapters.values())
                down = gradient(m.down for m in bb.adapters.values())
                new = gradient(head.parameters())
                if min(new, up) <= 0 or (i == 2 and down <= 0):
                    raise RuntimeError("Missing gradient in token head or LoRA")
                log(phase="smoke", step=i, longest=rows[0].n, grad=norm.item(),
                    head=new, up=up, down=down)
            _, budget = step(bb, head, opt, rows, gold, True, budget, log, check)
        del opt
    bb.restore(snapshot)
    head.load_state_dict(initial)
    if any(m.up.count_nonzero() for m in bb.adapters.values()):
        raise RuntimeError("Smoke left nonzero LoRA")
    return budget


@torch.no_grad()
def infer(bb, head, entries, budget):
    bb.mode(training=False)
    head.eval()
    scores = {}
    for group in bk.batches(entries, budget):
        features = bk.upper(bb, group, checkpointing=False)
        for entry, h in zip(group, features, strict=True):
            scores[entry.uid] = head(h).sigmoid().tolist()
    return scores


def predictions(items, entries, scores, threshold):
    for item, e in zip(items, entries, strict=True):
        if item["id"] != e.uid:
            raise ValueError("ID mismatch")
        yield dict(id=e.uid, labels=decode(item["response"], e.offsets, scores[e.uid], threshold))


def choose(items, entries, scores):
    results = []
    for i in range(1, 100):
        p = list(predictions(items, entries, scores, i/100))
        metrics = untyped_scores(items, p)
        results.append(dict(threshold=i/100, dev_iou=metrics["iou"], response=metrics["response"],
                            char=metrics["char"], dirty_hits=metrics["dirty_hits"]))
    return max(results, key=lambda x:x["dev_iou"]), results


def fit(run, bb, head, train, gold, dev, valid, log, resume):
    history, budget = [], BUDGET
    rng = np.random.default_rng(SEED)
    if not resume:
        budget = smoke(bb, head, train, gold, log)
    opt = optimizer(bb, head)
    if resume:
        last = load(run/"last.pt")
        history, budget = last["history"], last["budget"]
        bb.restore(last["lora"])
        head.load_state_dict(last["head"])
        opt.load_state_dict(last["opt"])
        torch.set_rng_state(last["cpu"])
        torch.cuda.set_rng_state(last["cuda"])
        for _ in history:
            rng.permutation(len(train))
        del last
    for epoch in range(len(history)+1, EPOCHS+1):
        start = time.monotonic()
        joint = epoch > 1
        bb.mode(training=joint, enabled=joint)
        head.train()
        order = rng.permutation(len(train))
        total = 0.
        for j in range(0, len(train), BATCH):
            rows = [train[i] for i in order[j:j+BATCH]]
            loss, budget = step(bb, head, opt, rows, gold, joint, budget, log)
            total += loss
            n = j + len(rows)
            if j == 0 or n % 160 == 0 or n == len(train):
                log(phase="train", epoch=epoch, count=n, n=len(train), loss=round(total/n, 6),
                    joint=joint, budget=budget, seconds=round(time.monotonic()-start, 1))
        scores = infer(bb, head, valid, budget)
        best, table = choose(dev, valid, scores)
        write(run/f"dev-{epoch}.json", table)
        improved = not history or best["dev_iou"] > max(x["dev_iou"] for x in history)
        report = dict(epoch=epoch, train_loss=total/len(train), **best,
                      seconds=round(time.monotonic()-start, 2))
        history.append(report)
        state = dict(epoch=epoch, head=head.state_dict(), lora=bb.weights(),
                     threshold=best["threshold"], revision=bk.REVISION, taps=bk.TAPS)
        # Keep each epoch as a separate candidate until selection is finalized.
        if improved:
            save(run/f"candidate-{epoch}.pt", state)
        save(run/"last.pt", dict(**state, history=history, budget=budget, opt=opt.state_dict(),
                                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        write(run/"history.json", history)
        log(phase="validation", **report)
    best = max(history, key=lambda x:x["dev_iou"])
    state = load(run/f"candidate-{best['epoch']}.pt")
    if state["threshold"] != best["threshold"] or state["epoch"] != best["epoch"]:
        raise RuntimeError("Selection mismatch")
    save(run/"best.pt", state)
    write(run/"selection.json", dict(**best, history=history))
    return budget


def experiment(run, resume, log):
    for path, digest in DIGESTS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data or predictions in {path}")
    device = bk.device_one()
    torch.manual_seed(SEED)
    train, dev = (load_rag(DATA, s) for s in ("train", "dev"))
    ensure_disjoint(train, dev)
    log(phase="load", train=len(train), dev=len(dev))
    bb = bk.load_base(device)
    head = TokenLocator().to(device)
    inputs, valid = ([bk.tokenize(bb.processor, r) for r in split] for split in (train, dev))
    gold = {e.uid:targets(r["response"], e.offsets, r["labels"])
            for e, r in zip(inputs, train, strict=True)}
    if any(not (t >= 0).any() for t in gold.values()):
        raise ValueError("Empty train example")
    log(phase="encoded", max_tokens=max(e.n for e in inputs+valid), tokens=sum(e.n for e in inputs+valid))
    bk.fill_prefix(bb, inputs+valid, log)
    bk.move_upper(bb)
    budget = fit(run, bb, head, inputs, gold, dev, valid, log, resume)
    del inputs, gold, valid
    # Test texts and labels are first parsed after the decision has been recorded.
    best = load(run/"best.pt")
    log(phase="test", epoch=best["epoch"], threshold=best["threshold"])
    bb.mode(training=False)
    lm = bb.model.language_model
    for layer in lm.layers[bk.FIRST:]:
        layer.cpu()
    lm.norm.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    test = load_rag(DATA, "test")
    ensure_disjoint(train+dev, test)
    entries = [bk.tokenize(bb.processor, r) for r in test]
    bk.fill_prefix(bb, entries, log)
    bk.move_upper(bb)
    bb.restore(best["lora"])
    head.load_state_dict(best["head"])
    scores = infer(bb, head, entries, budget)
    (run/"test").mkdir(exist_ok=True)
    path = run/"test/predictions.jsonl"
    write(path, predictions(test, entries, scores, best["threshold"]), lines=True)
    write(run/"test/tokens.jsonl", (dict(id=e.uid, offsets=e.offsets, scores=scores[e.uid])
                                    for e in entries), lines=True)
    subprocess.run([sys.executable, "scripts/compare_token_qa.py", "--test", DATA/"test.jsonl",
                    "--baseline", BASELINE, "--new", path, "--out", run/"comparison.json"], check=True)
    subprocess.run([sys.executable, "scripts/report_token_qa.py", "--run", run], check=True)
    log(phase="complete", test=len(test), epoch=best["epoch"], threshold=best["threshold"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    def log(**row):
        row.update(elapsed=round(time.monotonic()-start, 1),
                   peak_gib=round(torch.cuda.max_memory_reserved()/2**30, 2))
        print(json.dumps(row), flush=True)
        write(run/"status.json", row)

    with open("."+os.environ["CUDA_VISIBLE_DEVICES"]+".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run/"last.pt").exists() != args.resume or (run/"RESULTS.md").exists():
            parser.error("Choose a fresh run or resume an interrupted one with --resume")
        files = [Path(__file__), Path(bk.__file__), Path("shroom/backbone.py"),
                 Path("shroom/token_locator.py"), Path("scripts/compare_token_qa.py"),
                 Path("scripts/report_token_qa.py")]
        write(run/"manifest.json", dict(pid=os.getpid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"],
              torch=str(torch.__version__), model=bk.MODEL, revision=bk.REVISION, seed=SEED,
              data={str(k):v for k,v in DIGESTS.items()},
              code={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            experiment(run, args.resume, log)


if __name__ == "__main__":
    main()
