"""Measure response sensitivity to one fixed derangement of English contexts."""
import argparse
import copy
import fcntl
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
from scripts import rag_transfer_queue as transfer
from scripts.english_shuffle_plan import build_plan
from scripts.eval_rag_mix import read, verify_parent, load_mixed
from scripts.guardian_gate import init, prepare_one, digest, read as read_jsonl
from scripts.train_guardian_binary import fingerprint
from shroom.guardian_binary import features
from shroom.scoring import RAG_CATS, decode, topk_confidence
from shroom.train import load

ORDER = ("techqa", "cuad", "trivia")
MODELS = ("base", "mixed")
SIZES = dict(zip(transfer.ORDER, transfer.SIZES, strict=True))
write = transfer.write


def check_run(folder, spec):
    status = read(folder/"status.json")
    if status["status"] != "complete" or status["smoke"] or status["spec"] != spec:
        raise ValueError(f"Unmatched reference run {folder}")
    refs = {}
    for name in ORDER:
        path = folder/name
        info = status["completed"][name]
        file = path/"predictions.jsonl"
        if (info["smoke"] or info["n"] != SIZES[name] or info != read(path/"complete.json")
                or digest(file) != info["sha256"] or digest(path/"metrics.json") != info["metrics_sha256"]):
            raise ValueError(f"Incomplete reference: {path}")
        refs[name] = {r["id"]:r for r in read_jsonl(file)}
        if len(refs[name]) != info["n"]:
            raise ValueError(f"Duplicate reference IDs: {path}")
    return refs


def preflight(bb, rows, lens, pairs):
    old = {r["id"]:r for r in rows}
    if ([key for key, _ in pairs] != list(old)
            or sorted(key for _, key in pairs) != sorted(old)):
        raise ValueError("Not a permutation of this dataset")
    prepared, lengths = {}, {}
    for key, donor in pairs:
        x = transfer.blind(old[key])
        x["context"] = old[donor]["context"]
        if x["context"] == old[key]["context"]:
            raise ValueError("Found an unchanged context")
        a = prepare_one(bb, x)
        n = a.inputs["input_ids"].shape[1]
        if n > bb.model.language_model.config.max_position_embeddings:
            raise ValueError("Oversized full input")
        if a.review.stop - a.review.start != lens[key][4] - lens[key][3]:
            raise ValueError("Review length changed")
        prepared[key] = (a.inputs["input_ids"], a.review, a.offsets)
        lengths[key] = [key, n, lens[donor][2], a.review.start, a.review.stop]
    return prepared, lengths


@torch.inference_mode()
def predict(bb, head, item, cached, lengths):
    cpu_ids, review, offsets = cached
    key, n, ctx, start, end = lengths
    if (item["id"], cpu_ids.shape[1], review.start, review.stop) != (key, n, start, end):
        raise ValueError("Input cache mismatch")
    answer = item["response"]
    h = features(bb, cpu_ids.to(bb.device), review, checkpointing=False)
    z = head(h, offsets, len(answer))
    raw = dict(g=z["g"].sigmoid().item(), p=z["p"].sigmoid().tolist(),
               bio=z["bio"].argmax(-1).tolist(), types=z["types"].sigmoid().tolist())
    # Same provisional types and cleanup as transfer.predict. The second, frozen
    # type classifier only relabels already-final spans. No type is scored here.
    spans = decode(raw, answer, categories=RAG_CATS, **transfer.GATES, **transfer.CLEANUP)
    return dict(id=key, g=raw["g"], topk=topk_confidence(raw["p"]), tokens=n,
                context_tokens=ctx, truncated=False,
                labels=[dict(start=s["start"], end=s["end"]) for s in spans])


def checked(*args):
    try:
        return predict(*args)
    except torch.cuda.OutOfMemoryError:
        print("OOM: retry single full input", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return predict(*args)


def validate(r, p, length):
    if (p["id"] != r["id"] or p["tokens"] != length[1] or p["context_tokens"] != length[2]
            or p["truncated"] is not False or not all(0 <= p[k] <= 1 for k in ("g","topk"))
            or (p["labels"] and min(p["g"], p["topk"]) < .5)):
        raise ValueError("Invalid prediction")
    prev = 0
    for s in p["labels"]:
        if not prev <= s["start"] < s["end"] <= len(r["response"]):
            raise ValueError("Invalid boundaries")
        prev = s["end"]


def restore(bb, head, model):
    bb.restore(model["lora"])
    head.load_state_dict(model["locator"])
    bb.mode(training=False)
    head.eval()
    if (fingerprint(bb.weights()) != fingerprint(model["lora"])
            or fingerprint(head.state_dict()) != fingerprint(model["locator"])):
        raise ValueError("Incorrect checkpoint weights")


def replay(bb, head, rows, lens, refs):
    if set(refs) != {r["id"] for r in rows}:
        raise ValueError("Different IDs")
    chosen = []
    for flagged in (False, True):
        matches = [r for r in rows if bool(refs[r["id"]]["labels"]) == flagged]
        chosen.append(min(matches, key=lambda x:lens[x["id"]][1]))
    delta = 0.
    for r in chosen:
        key = r["id"]
        a = prepare_one(bb, transfer.blind(r))
        p = checked(bb, head, r, (a.inputs["input_ids"], a.review, a.offsets), lens[key])
        validate(r, p, lens[key])
        reference = refs[key]
        delta = max(delta, *(abs(reference[k]-p[k]) for k in ("g", "topk")))
        if delta > .001 or p["labels"] != [dict(start=x["start"], end=x["end"]) for x in reference["labels"]]:
            raise ValueError(f"Control replay mismatch {key} {delta}")
    return dict(n=len(chosen), max_delta=delta, spans_match=True)


def evaluate(bb, head, rows, cache, lens, folder, model, name, plan_sha, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    parts = folder/"parts"
    parts.mkdir(exist_ok=True)
    step = 1 if smoke else 16
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    tokens, preds = 0, []
    for i in range(0, len(rows), step):
        group = rows[i:i+step]
        part = parts/f"{i:05}.json"
        if part.exists():
            result = read(part)
        else:
            result = [checked(bb, head, r, cache[r["id"]], lens[r["id"]]) for r in group]
            tokens += sum(p["tokens"] for p in result)
            write(part, result)
        for r,p in zip(group, result, strict=True):
            validate(r,p,lens[r["id"]])
        preds.extend(result)
        transfer.progress(folder, f"{model}/{name}", len(preds), len(rows), start, tokens)
    dest = folder/"predictions.jsonl"
    with dest.with_suffix(".tmp").open("w") as f:
        for p in preds:
            print(json.dumps(p, ensure_ascii=False, allow_nan=False), file=f)
    dest.with_suffix(".tmp").replace(dest)
    info = dict(model=model, name=name, smoke=smoke, plan_sha256=plan_sha,
                sha256=digest(dest), n=len(preds), longest=max(p["tokens"] for p in preds),
                tokens=sum(p["tokens"] for p in preds), seconds_this_session=time.monotonic()-start,
                peak_gib=torch.cuda.max_memory_reserved()/2**30, flagged=sum(bool(p["labels"]) for p in preds),
                mean_gate=sum(p["g"] for p in preds)/len(preds))
    write(folder/"complete.json", info)
    print("DONE", model, name, len(preds), "flagged", info["flagged"], flush=True)
    return info


def run(args):
    if (torch.cuda.device_count()!=1 or args.gpu != "GPU-"+str(torch.cuda.get_device_properties(0).uuid)):
        raise RuntimeError("Unexpected GPU")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    base_spec = transfer.make_spec(args)
    verify_parent(args.baseline, base_spec)
    mix_spec = copy.deepcopy(base_spec)
    ck = ROOT/"runs/ragtruth-echo/best.pt"
    models = dict(base=load(ck), mixed=load_mixed(args.train, args.tokens, mix_spec))
    refs = dict(base=check_run(args.baseline,base_spec), mixed=check_run(args.mixed,mix_spec))
    sets = transfer.inputs(args.data, False)
    plan = build_plan(sets, seed=13)
    if set(plan["datasets"]) != set(ORDER):
        raise ValueError("Wrong selection of datasets")
    if (out/"plan.json").exists() and read(out/"plan.json") != plan:
        raise ValueError("Different permutation, use a fresh directory")
    write(out/"plan.json", plan)
    sha = digest(out/"plan.json")
    spec = dict(plan_sha256=sha, base=base_spec["checkpoint"], mixed=mix_spec["checkpoint"],
                mixed_step=mix_spec["step"], data=base_spec["data"], lengths=base_spec["lengths"],
                thresholds=transfer.GATES, cleanup=transfer.CLEANUP, code=mix_spec["code"],
                references={k:digest(f/"status.json") for k,f in (("base",args.baseline),("mixed",args.mixed))})
    for f in ("scripts/eval_english_shuffle.py", "scripts/english_shuffle_plan.py"):
        spec["code"][f] = digest(ROOT/f)
    status = out/"status.json"
    if status.exists():
        prev = read(status)
        if prev["spec"] != spec:
            raise ValueError("Settings changed, use a fresh directory")
        if prev["status"] == "complete":
            print("Already completed")
            return
    elif set(out.iterdir()) != {out/"plan.json"}:
        raise ValueError("Untracked directory")
    s = dict(spec=spec, status="loading", started=time.time(), control={}, smoke={}, completed={})
    write(status, s)
    print("VERIFIED",sha, spec["base"],spec["mixed"],flush=True)
    try:
        free,total = torch.cuda.mem_get_info()
        if free < 52*2**30:
            raise RuntimeError("Insufficient GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(.86,(free-5*2**30)/total))
        torch.manual_seed(13)
        bb, head = init(ck, torch.device("cuda:0"), False)
        cache, lengths, probes = {}, {}, {}
        s["status"] = "tokenizing"
        write(status,s)
        for name in ORDER:
            rows, lens = sets[name]
            cache[name], lengths[name] = preflight(bb, rows, lens, plan["datasets"][name]["pairs"])
            probes[name] = transfer.select_smoke(rows, lengths[name])
            print("PREFLIGHT", name, len(rows), plan["datasets"][name]["groups"],
                  max(r[1] for r in lengths[name].values()), flush=True)
        write(out/"lengths.json", lengths)
        s["lengths_sha256"] = digest(out/"lengths.json")
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            for tag in MODELS:
                restore(bb, head, models[tag])
                for name in ORDER:
                    key = f"{tag}/{name}"
                    s.update(status="smoke", current=key)
                    write(status,s)
                    s["control"][key] = replay(bb, head, *sets[name], refs[tag][name])
                    folder = out/"smoke"/key
                    proof = evaluate(bb, head, probes[name], cache[name], lengths[name],
                                     folder, tag, name, sha, True)
                    if (not proof["smoke"] or proof["n"]!=3 or proof["sha256"]!=digest(folder/"predictions.jsonl")
                            or proof["longest"]!=max(l[1] for l in lengths[name].values())
                            or {r["meta"]["gold"] for r in probes[name]}!={0,1}):
                        raise RuntimeError("Incomplete smoke")
                    s["smoke"][key] = proof
                    write(status,s)
            if len(s["smoke"]) != 6:
                raise RuntimeError("All six smoke tests must complete first")
            print("SMOKE_COMPLETE",flush=True)
            for name in ORDER:
                for tag in MODELS:
                    key = f"{tag}/{name}"
                    s.update(status="running",current=key)
                    write(status,s)
                    restore(bb, head, models[tag])
                    s["completed"][key] = evaluate(bb, head, sets[name][0], cache[name], lengths[name],
                                                    out/key, tag, name, sha, False)
                    write(status,s)
                    torch.cuda.empty_cache()
        s.update(status="complete",current=None,finished=time.time())
        write(status,s)
        print("QUEUE_COMPLETE",flush=True)
    except BaseException as e:
        s.update(status="failed",finished=time.time(),error=str(e)[:360])
        write(status,s)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",required=True)
    p.add_argument("--data",type=Path,default=ROOT/"data/transfer01")
    p.add_argument("--train",type=Path,default=ROOT/"runs/rag-mix-01/train")
    p.add_argument("--tokens",type=Path,default=ROOT/"data/mix-tokens01")
    p.add_argument("--baseline",type=Path,default=ROOT/"runs/rag-transfer-01")
    p.add_argument("--mixed",type=Path,default=ROOT/"runs/rag-mix-eval-01")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if (args.gpu != os.environ.get("CUDA_VISIBLE_DEVICES")
            or not args.gpu.startswith("GPU-") or "/" in args.gpu):
        p.error("Mask exactly one GPU by its UUID")
    os.umask(0o077)
    with (ROOT/f".{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
