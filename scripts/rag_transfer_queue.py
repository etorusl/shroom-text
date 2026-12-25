"""Frozen RAGTruth Echo on the four prepared external benchmarks, in sequence."""
import argparse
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
from scripts.guardian_gate import CHECKPOINT, init, reference, prepare_one, digest, read
from scripts.report_rag_transfer import report, save
from shroom.backbone import MODEL, REVISION, prepare
from shroom.guardian_binary import features
from shroom.scoring import RAG_CATS, decode, topk_confidence
from shroom.span_types import classifier, span_features
from shroom.train import load

ORDER = ("techqa", "rushallu", "cuad", "trivia")
SIZES = (314, 816, 510, 645)
GATES = dict(g_thr=0.5, tau=0.5)
CLEANUP = dict(min_len=3, merge_gap=2)
FIELDS = ("id", "prompt", "context", "response")


def write(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    tmp.replace(path)


def blind(row):
    return {k: row[k] for k in FIELDS}


def lengths(processor, data):
    result = {}
    for name in ORDER:
        stats = []
        for r in read(data/(name+".jsonl")):
            x = blind(r)
            a = prepare(processor, x, None, False, False)
            if a.inputs["attention_mask"].min() != 1 or a.inputs["mm_token_type_ids"].any():
                raise ValueError(f"Unexpected masks in {x['id']}")
            n = len(processor.tokenizer(x["context"], add_special_tokens=False)["input_ids"])
            stats.append([x["id"], a.inputs["input_ids"].shape[1], n, a.review.start, a.review.stop])
        result[name] = stats
        print("preflight", name, len(stats), max(r[1] for r in stats), flush=True)
    (data/"lengths.json").write_text(json.dumps(result, separators=(",",":")))


def select_smoke(rows, lens):
    # Include the longest full Echo input and both classes. No text shortening.
    selected = [max(rows, key=lambda x:lens[x["id"]][1])]
    for y in (0, 1):
        pool = [r for r in rows if r["meta"]["gold"]==y and r["id"] != selected[0]["id"]]
        selected.append(min(pool, key=lambda x:lens[x["id"]][1]))
    return selected


def inputs(data, smoke):
    manifest = json.loads((data/"manifest.json").read_text())
    lengths_by_set = json.loads((data/"lengths.json").read_text())
    sets = {}
    for name, size in zip(ORDER, SIZES, strict=True):
        f = data/(name+".jsonl")
        if digest(f) != manifest["datasets"][name]["sha256"]:
            raise ValueError(f"Unexpected inputs for {name}")
        rows = list(read(f))
        lens = {r[0]:r for r in lengths_by_set[name]}
        if (len(rows)!=size or len(lens)!=size or set(lens)!={r["id"] for r in rows}
                or len(lengths_by_set[name])!=size):
            raise ValueError(f"Wrong count or IDs for {name}")
        if smoke:
            rows = select_smoke(rows, lens)
        sets[name] = rows,lens
    return sets


@torch.inference_mode()
def predict(bb, head, mlp, x, lengths, *, check_type=False):
    if set(x) != set(FIELDS):
        raise ValueError("Unexpected metadata in model input")
    a = prepare_one(bb, x)
    ids = a.inputs["input_ids"].to(bb.device)
    uid, length, context_tokens, start, end = lengths
    if (uid, length, start, end) != (x["id"], ids.shape[1], a.review.start, a.review.stop):
        raise ValueError(f"Tokenization mismatch {uid}")
    if length > bb.model.language_model.config.max_position_embeddings:
        raise ValueError(f"Length {length} outside model limit")
    answer = x["response"]
    h = features(bb, ids, a.review, checkpointing=False)
    z = head(h, a.offsets, len(answer))
    raw = dict(g=z["g"].sigmoid().item(), p=z["p"].sigmoid().tolist(),
               bio=z["bio"].argmax(-1).tolist(), types=z["types"].sigmoid().tolist())
    spans = decode(raw, answer, categories=RAG_CATS, **GATES, **CLEANUP)
    del h, z
    # In smoke, even a clean prediction exercises the MLP on a probe span.
    # This never inserts a span into the returned predictions.
    if spans or check_type:
        bb.mode(training=False, enabled=False)
        try:
            h = features(bb, ids, a.review, checkpointing=False)
            probe = spans or [dict(start=0,end=len(answer))]
            logits = mlp(span_features(h, a.offsets, len(answer), probe))
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite type prediction")
            if spans:
                for s,t in zip(spans, logits.argmax(-1).tolist(), strict=True):
                    s["label"] = RAG_CATS[t]
        finally:
            bb.mode(training=False, enabled=True)
    return dict(id=uid, g=raw["g"], topk=topk_confidence(raw["p"]), labels=spans,
                tokens=length, context_tokens=context_tokens, truncated=False)


def checked_predict(*args, **kwargs):
    try:
        return predict(*args, **kwargs)
    except torch.cuda.OutOfMemoryError:
        print("OOM: retry after releasing cached allocations", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return predict(*args, **kwargs)


def progress(path, name, n, size, t0, tokens):
    sec=time.monotonic()-t0
    record=dict(name=name, done=n, total=size, seconds=round(sec,2), tokens_this_session=tokens,
                tok_s=round(tokens/max(sec,.001)), peak_gib=round(torch.cuda.max_memory_reserved()/2**30,2),
                free_gib=round(torch.cuda.mem_get_info()[0]/2**30,2), timestamp=time.time())
    write(path/"progress.json", record)
    print("progress", json.dumps(record), flush=True)


def evaluate_one(name, rows, lens, bb, head, mlp, out, smoke):
    out.mkdir(exist_ok=True, parents=True)
    dest = out/"predictions.jsonl"
    # Atomically append validated mini-shards so replay cannot see a partial line.
    parts = out/"parts"
    parts.mkdir(exist_ok=True)
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    batch = 1 if smoke else 8
    results, tokens = [], 0
    for i in range(0,len(rows),batch):
        group = rows[i:i+batch]
        f = parts/f"{i:05}.json"
        if f.exists():
            preds = json.loads(f.read_text())
        else:
            preds = []
            for row in group:
                pred = checked_predict(bb, head, mlp, blind(row), lens[row["id"]], check_type=smoke)
                tokens += pred["tokens"]
                preds.append(pred)
            write(f,preds)
        for r,p in zip(group,preds,strict=True):
            if r["id"]!=p["id"] or p["tokens"]!=lens[r["id"]][1] or p["truncated"]:
                raise ValueError("Inconsistent inference result")
        results.extend(preds)
        progress(out, name, len(results), len(rows), t0, tokens)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8") as file:
        for p in results:
            print(json.dumps(p,ensure_ascii=False,allow_nan=False),file=file)
    tmp.replace(dest)
    metrics = report(rows, results)
    save(out, metrics)
    summary = dict(name=name,n=len(results),positive=sum(r["meta"]["gold"] for r in rows),
                   longest=max(r["tokens"] for r in results),tokens=sum(r["tokens"] for r in results),
                   seconds_this_session=time.monotonic()-t0, peak_gib=torch.cuda.max_memory_reserved()/2**30,
                   sha256=digest(dest),metrics_sha256=digest(out/"metrics.json"),smoke=smoke)
    write(out/"complete.json",summary)
    print("finished",summary,flush=True)
    return summary


def make_spec(args):
    tracked = ("scripts/rag_transfer_queue.py","scripts/report_rag_transfer.py",
               "scripts/guardian_gate.py","scripts/report_guardian_gate.py",
               "shroom/backbone.py","shroom/guardian_binary.py","shroom/scoring.py",
               "shroom/locator.py","shroom/span_types.py")
    return dict(order=list(ORDER),gpu=args.gpu,checkpoint=CHECKPOINT,model=MODEL,revision=REVISION,
                echo=True,epoch=4,thresholds=GATES,cleanup=CLEANUP,torch=str(torch.__version__),
                data=digest(args.data/"manifest.json"),lengths=digest(args.data/"lengths.json"),
                code={f:digest(ROOT/f) for f in tracked})


def check_smoke(path, spec, sets):
    status = json.loads((path/"status.json").read_text())
    if not (status["status"]=="complete" and status["smoke"] and status["spec"]==spec
            and list(status["completed"])==list(ORDER)):
        raise ValueError("No matching completed smoke run")
    for name, (rows,lens) in sets.items():
        result = status["completed"][name]
        if (not result["smoke"] or result["n"]!=3 or result["positive"] not in (1,2)
                or result["longest"]!=max(lens[x["id"]][1] for x in rows)
                or digest(path/name/"predictions.jsonl")!=result["sha256"]
                or digest(path/name/"metrics.json")!=result["metrics_sha256"]):
            raise ValueError(f"Invalid smoke for {name}")


def run(args):
    os.umask(0o077)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=args.gpu or torch.cuda.device_count()!=1:
        raise ValueError("Use exactly one selected H100 UUID")
    if "GPU-"+str(torch.cuda.get_device_properties(0).uuid) != args.gpu:
        raise ValueError("GPU UUID mismatch")
    spec = make_spec(args)
    sets = inputs(args.data, args.smoke)
    if not args.smoke:
        check_smoke(args.smoke_proof,spec,sets)
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    state_path = out/"status.json"
    if state_path.exists():
        old = json.loads(state_path.read_text())
        if old["spec"]!=spec or old["smoke"]!=args.smoke:
            raise ValueError("Use a fresh output directory for changed settings")
        if old["status"]=="complete":
            print("Already completed")
            return
    state = dict(status="starting",spec=spec,smoke=args.smoke,pid=os.getpid(),started=time.time(),
                 current=None,pending=list(ORDER),completed={})
    write(state_path, state)
    try:
        device = torch.device("cuda:0")
        free,total=torch.cuda.mem_get_info()
        if free < 52*2**30:
            raise RuntimeError("Insufficient free GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(.86,(free-5*2**30)/total))
        ck = ROOT/"runs/ragtruth-echo/best.pt"
        torch.manual_seed(13)
        bb, head = init(ck,device,False)
        state_dict = load(ck)
        if state_dict["thresholds"] != GATES or not state_dict["classifier"]:
            raise ValueError("Unexpected RAG gate or missing type classifier")
        mlp = classifier(bb.hidden,len(RAG_CATS))
        mlp.load_state_dict(state_dict["classifier"])
        mlp.eval().to(device)
        del state_dict
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            state["control_max_delta"] = reference(bb,head,ROOT,device,False)
            for name in ORDER:
                state.update(status="running",current=name)
                state["pending"].remove(name)
                write(state_path,state)
                state["completed"][name] = evaluate_one(name,*sets[name],bb,head,mlp,out/name,args.smoke)
                write(state_path,state)
                torch.cuda.empty_cache()
        state.update(status="complete",current=None,finished=time.time())
        write(state_path,state)
        print("QUEUE_COMPLETE",flush=True)
    except BaseException as e:
        state.update(status="failed",finished=time.time(),error=str(e)[:360])
        write(state_path,state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--gpu")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--smoke-proof",type=Path)
    mode.add_argument("--processor",type=Path,help="Preflight all inputs and save lengths, CPU only")
    args = parser.parse_args()
    if args.processor:
        from transformers import AutoProcessor
        lengths(AutoProcessor.from_pretrained(args.processor,local_files_only=True),args.data)
        return
    if not args.out or not args.gpu or not args.gpu.startswith("GPU-") or "/" in args.gpu:
        parser.error("Provide --out and --gpu")
    with (ROOT/f".{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__=="__main__":
    main()
