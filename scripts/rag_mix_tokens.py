"""Cache complete Echo sequences and review character offsets for the five-way RAG mix."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shroom.backbone import MODEL, REVISION, prepare

DATASETS = ("ragtruth", "ragognize", "techqa", "cuad", "trivia")
LIMITS = {"dev": 65536, "train": 98304}
processor = None


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(line):
    row = json.loads(line)
    x = {k: row[k] for k in ("id", "prompt", "context", "response")}
    answer, labels = x["response"], row["labels"]
    meta = dict(id=x["id"], dataset=row["meta"]["dataset"], response=answer,
                labels=labels, units=row["meta"].get("units", []))
    if meta["dataset"] not in DATASETS or not isinstance(labels, list):
        raise ValueError(f"Unknown source or missing span list for {x['id']}")
    for s in labels:
        a, b = s["start"], s["end"]
        if not (0 <= a < b <= len(answer) and answer[a:b].strip()
                and 0 < float(s.get("prob", 1.0)) <= 1):
            raise ValueError(f"Invalid span for {x['id']}")
    if not answer.strip():
        return meta, "empty_answer", None
    try:
        p = prepare(processor, x, None, False, False)
    except ValueError as exc:
        if str(exc).startswith("Review tokens not found"):
            return meta, "unmatched_review", None
        raise
    ids, mask = p.inputs["input_ids"], p.inputs["attention_mask"]
    mm = p.inputs.get("mm_token_type_ids")
    if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape != mask.shape
            or mask.min() != 1 or (mm is not None and mm.any()) or "pixel_values" in p.inputs):
        return meta, "invalid_mask", None
    start, end = p.review.start, p.review.stop
    meta.update(n=ids.shape[1], start=start, end=end, offsets=p.offsets)
    if not (0 <= start < end <= meta["n"] and len(p.offsets) == end-start):
        return meta, "invalid_review", None
    # Leading and trailing whitespace may be trimmed by the processor. Repeated
    # offsets for byte fallback are valid, but every non-space character must map.
    covered = bytearray(len(answer))
    for a, b in p.offsets:
        if not 0 <= a <= b <= len(answer):
            return meta, "invalid_offsets", None
        covered[a:b] = b"\x01" * (b-a)
    if any(not seen and not c.isspace() for seen, c in zip(covered, answer)):
        return meta, "uncovered_characters", None
    return meta, None, ids[0].numpy().astype("<i4").tobytes()


def summarize(rows, excluded):
    sizes = [r["n"] for r in rows]
    return dict(count=len(rows)+len(excluded), n=len(rows),
                positive=sum(bool(r["labels"]) for r in rows),
                spans=sum(len(r["labels"]) for r in rows),
                tokens=sum(sizes), longest=max(sizes, default=0),
                p50=int(np.median(sizes)) if sizes else 0,
                p95=int(np.percentile(sizes, 95)) if sizes else 0,
                dropped=dict(Counter(r["reason"] for r in excluded)),
                dropped_positive=sum(r["positive"] for r in excluded))


def cache(src, out, jobs):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (out/"ready.json").exists():
        raise FileExistsError(out)
    if jobs < 1:
        raise ValueError("jobs must be positive")
    manifest = dict(model=MODEL, revision=REVISION, echo=True, splits={})
    offset, seen, t0 = 0, set(), time.monotonic()
    # Fork the loaded read-only processor on Linux. A single worker also runs
    # without fork, for local auditing and CPU smoke tests.
    workers = mp.get_context("fork").Pool(jobs) if jobs > 1 else nullcontext()
    with workers as pool, (out/"ids.bin").open("wb") as w:
        for split, limit in LIMITS.items():
            source = src/f"{split}.jsonl"
            rows, excluded = [], []
            with source.open("rb") as f:
                data = pool.imap(encode, f, chunksize=4) if pool else map(encode, f)
                for i, (meta, reason, raw) in enumerate(data, 1):
                    uid = meta["id"]
                    if uid in seen:
                        raise ValueError(f"Repeated id {uid}")
                    seen.add(uid)
                    if reason is None and meta["n"] > limit:
                        reason = "over_limit"
                    if reason:
                        excluded.append(dict(id=uid, dataset=meta["dataset"], n=meta.get("n"),
                                             reason=reason, positive=int(bool(meta["labels"]))))
                    else:
                        meta["offset"] = offset
                        offset += meta["n"]
                        w.write(raw)
                        rows.append(meta)
                    if i % 1000 == 0:
                        print(split, i, "elapsed", round(time.monotonic()-t0),
                              "excluded", len(excluded), flush=True)
            index = out/f"{split}.json"
            index.write_text(json.dumps(rows, separators=(",", ":"), ensure_ascii=False))
            drops = out/f"{split}.excluded.json"
            drops.write_text(json.dumps(excluded, indent=2))
            info = summarize(rows, excluded)
            info.update(max_tokens=limit, source_sha256=sha(source), sha256=sha(index),
                        excluded_sha256=sha(drops), datasets={})
            for name in DATASETS:
                stats = summarize([r for r in rows if r["dataset"] == name],
                                  [r for r in excluded if r["dataset"] == name])
                info["datasets"][name] = stats
                print(split, name, stats, flush=True)
                if not 0 < stats["positive"] < stats["n"]:
                    raise ValueError(f"Empty or single-class dataset {name} in {split}")
            manifest["splits"][split] = info
    manifest["ids"] = sha(out/"ids.bin")
    tmp = out/"ready.tmp"
    tmp.write_text(json.dumps(manifest, indent=2)+"\n")
    tmp.replace(out/"ready.json")
    return manifest


def build(src, out, jobs):
    global processor
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    if not processor.tokenizer.is_fast:
        raise ValueError("Fast tokenizer required for offsets")
    return cache(src, out, jobs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    build(args.src, args.out, args.jobs)
