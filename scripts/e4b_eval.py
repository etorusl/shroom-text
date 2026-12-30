"""Evaluate the selected E4B mixed checkpoint on the frozen English transfer tests."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.decoder_metrics import aggregate
from scripts.report_guardian_gate import read_unique, scorer
from shroom.backbone import prepare
from shroom.evaluation import write_jsonl
from shroom.scoring import RAG_CATS, decode, topk_confidence


# Pin the 12B cohorts, but never reuse the 12B tokenizer's lengths or offsets.
TESTS = {
    "techqa": (314, "0ba6b5cff4eb64c4bccf45471663675f9a5068390c2ab656b0c2143fc03026a8"),
    "cuad": (510, "fa2a5457c5ba12abfe077fa2a1d461df975bbe1082e41f8e6ad237bee44e7f5f"),
    "trivia": (645, "1f26f5e6c35964b26d4cf494c4a528fc3a7c773941404ee5a2c233551bcb0a02"),
}
THRESHOLDS = dict(g_thr=.5, tau=.5)
CLEANUP = dict(min_len=3, merge_gap=2)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load_selected(args, device):
    from scripts.e4b_train import init_model, load, restore
    from shroom.e4b import MODEL, REVISION

    source = digest(args.parent)
    state = load(args.parent)
    expected = dict(model=MODEL, revision=REVISION, stage="mixed", smoke=args.smoke,
                    variant=args.variant, data_hash=digest(args.data/"ready.json"),
                    thresholds=THRESHOLDS)
    if any(state.get(k) != v for k, v in expected.items()) or state.get("step", 0) <= 0:
        raise ValueError("Mixed checkpoint does not match model, data, variant or thresholds")
    bb, head = init_model(args.model, args.variant, device)
    restore(bb, head, state)
    bb.mode(training=False)
    head.eval()
    if not bb.processor.tokenizer.is_fast or digest(args.parent) != source:
        raise ValueError("Invalid E4B tokenizer or changed checkpoint")
    return bb, head, source, state["step"]


def tokenize(bb, row):
    blind = {k: row[k] for k in ("id", "prompt", "context", "response")}
    prepared = prepare(bb.processor, blind, None, False, False)
    data = prepared.inputs
    ids, mask = data["input_ids"], data["attention_mask"]
    mm = data.get("mm_token_type_ids")
    if (ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long
            or ids.shape != mask.shape or (mask != 1).any()
            or (mm is not None and (mm.shape != ids.shape or mm.any()))
            or any(k in data for k in ("pixel_values", "pixel_values_videos", "input_features"))):
        raise ValueError(f"{row['id']}: invalid text-only attention or multimodal mask")
    if ids.shape[1] > bb.model.language_model.config.max_position_embeddings:
        raise ValueError(f"{row['id']}: input exceeds model limit")
    start, stop = prepared.review.start, prepared.review.stop
    if not (0 <= start < stop <= ids.shape[1] and stop-start == len(prepared.offsets)):
        raise ValueError(f"{row['id']}: invalid review slice")
    answer = blind["response"]
    covered = bytearray(len(answer))
    for a, b in prepared.offsets:
        if not 0 <= a <= b <= len(answer):
            raise ValueError(f"{row['id']}: invalid offsets")
        covered[a:b] = b"\x01" * (b-a)
    if any(not valid and not c.isspace() for valid, c in zip(covered, answer)):
        raise ValueError(f"{row['id']}: incomplete answer mapping")
    return ids, prepared.review, prepared.offsets


def cohort(bb, path, smoke):
    n, expected = TESTS[path.stem]
    if digest(path) != expected:
        raise ValueError(f"{path}: unexpected test data")
    rows = list(read_unique(path).values())
    if len(rows) != n:
        raise ValueError(f"{path}: wrong test size")
    samples = [(r, tokenize(bb, r)) for r in rows]
    if not smoke:
        return samples

    def length(pair):
        return pair[1][0].shape[1]

    longest = max(samples, key=length)
    rest = [pair for pair in samples if pair is not longest]
    return [longest] + [min((p for p in rest if p[0]["meta"]["gold"] == y), key=length)
                        for y in (0, 1)]


@torch.inference_mode()
def predict(bb, head, uid, answer, prepared):
    from shroom.e4b import features

    ids, review, offsets = prepared
    h = features(bb, ids.to(bb.device), review, checkpointing=False)
    z = head(h, offsets, len(answer))
    if (z["p"].shape != (len(answer),) or z["bio"].shape != (len(answer), 3)
            or z["types"].shape != (len(answer), len(RAG_CATS))
            or not torch.stack([z[k].isfinite().all() for k in ("g", "p", "bio", "types")]).all()):
        raise ValueError(f"{uid}: incomplete or nonfinite model output")
    raw = dict(g=z["g"].sigmoid().item(), p=z["p"].sigmoid().tolist(),
               bio=z["bio"].argmax(-1).tolist(), types=z["types"].sigmoid().tolist())
    spans = decode(raw, answer, categories=RAG_CATS, **THRESHOLDS, **CLEANUP)
    # Provisional types affect merging but must not be reported as MLP predictions.
    return dict(id=uid, g=raw["g"], topk=topk_confidence(raw["p"]), tokens=ids.shape[1],
                labels=[dict(start=s["start"], end=s["end"]) for s in spans], truncated=False)


def predict_retry(*args):
    try:
        return predict(*args)
    except torch.cuda.OutOfMemoryError:
        print("GPU OOM, retrying the complete example once", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return predict(*args)


def metrics(rows, preds):
    result = aggregate(rows, preds)
    gates = {p["id"]: p["g"] for p in preds}
    gate = scorer([dict(label=r["meta"]["gold"], g=gates[r["id"]]) for r in rows])()
    if gate["auroc"] is None:
        raise ValueError("Both classes are required for gate AUROC")
    return dict(**result, gate=gate, gate_auc=gate["auroc"])


def evaluate(args, gpu):
    bb, head, source, step = load_selected(args, torch.device("cuda:0"))
    out = args.run
    out.mkdir(parents=True, exist_ok=True)
    results, files = {}, {}
    all_rows, all_preds = [], []
    for name in TESTS:
        samples = cohort(bb, ROOT/"data/transfer01"/(name+".jsonl"), args.smoke)
        rows, preds = [], []
        for i, (row, inputs) in enumerate(samples, 1):
            preds.append(predict_retry(bb, head, row["id"], row["response"], inputs))
            rows.append(row)
            if i % 25 == 0 or i == len(samples):
                print("eval", name, i, "/", len(samples), flush=True)
        results[name] = metrics(rows, preds)
        dest = out/(name+".jsonl")
        write_jsonl(dest, preds)
        files[name] = dict(sha256=digest(dest), test_sha256=TESTS[name][1],
                           longest=max(p["tokens"] for p in preds), n=len(preds))
        all_rows.extend(rows)
        all_preds.extend(preds)
        del samples
    results["english"] = metrics(all_rows, all_preds)
    n = len(all_rows)
    if n != sum(3 if args.smoke else size for size, _ in TESTS.values()):
        raise ValueError("Incomplete English test")
    write(out/"metrics.json", results)
    proof = dict(status="complete", stage="eval", variant=args.variant, smoke=args.smoke,
                 gpu=gpu, n=n, step=step, source=source, metrics_sha256=digest(out/"metrics.json"),
                 thresholds=THRESHOLDS, cleanup=CLEANUP, files=files,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    write(out/"complete.json", proof)
    print("DONE", args.variant, n, flush=True)


def run(args):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if torch.cuda.device_count() != 1 or gpu != "GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Unexpected GPU")
    free, total = torch.cuda.mem_get_info()
    if free <= 5*2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.86, (free-5*2**30)/total))
    torch.manual_seed(13)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        evaluate(args, gpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "model", "data", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--variant", choices=("gru", "encoder"), required=True)
    parser.add_argument("--smoke", action="store_true")
    os.umask(0o077)
    run(parser.parse_args())
