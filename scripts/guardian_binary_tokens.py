"""Tokenize the fixed Guardian splits on Linux once for both training jobs."""
import argparse
from collections import Counter
import gzip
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


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(line):
    row = json.loads(line)
    x = {k: row[k] for k in ("id", "prompt", "context", "response")}
    try:
        p = prepare(processor, x, None, False, False)
        ids = p.inputs["input_ids"]
        mm = p.inputs.get("mm_token_type_ids")
        if (ids.shape[0] != 1 or p.inputs["attention_mask"].min() != 1
                or (mm is not None and mm.any())):
            return "invalid_mask", None
        a, b = p.review.start, p.review.stop
        if not (0 <= a < b <= ids.shape[1]):
            return "invalid_review", None
        meta = {k: row[k] for k in ("id", "label", "kind", "cluster", "origin", "domain")}
        meta.update(n=ids.shape[1], start=a, end=b)
        return meta, ids[0].numpy().astype("<i4").tobytes()
    except ValueError as exc:
        # Never log raw input text or skip failures without recording them.
        if str(exc).startswith("Review tokens not found"):
            return "unmatched_review", None
        raise


def build(src, out, jobs, max_tokens):
    global processor
    from transformers import AutoProcessor
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    manifest = json.loads((src/"manifest.json").read_text())
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (out/"ready.json").exists():
        raise FileExistsError(out)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    details = dict(model=MODEL, revision=REVISION, echo=True, max_tokens=max_tokens,
                   source=sha(src/"manifest.json"), splits={})
    offset = 0
    start = time.monotonic()
    with mp.get_context("fork").Pool(jobs) as pool, (out/"ids.bin").open("wb") as w:
        for split in ("test", "dev", "train"):
            gz = src/f"{split}.jsonl.gz"
            if sha(gz) != manifest["splits"][split]["sha256"]:
                raise ValueError(f"{split} data checksum mismatch")
            rows, dropped = [], Counter()
            with gzip.open(gz, "rb") as f:
                for i, (meta, data) in enumerate(pool.imap(encode, f, chunksize=4), 1):
                    if data is None or meta["n"] > max_tokens:
                        dropped[meta if data is None else "over_limit"] += 1
                    else:
                        meta["offset"] = offset
                        offset += meta["n"]
                        w.write(data)
                        rows.append(meta)
                    if i % 1000 == 0:
                        print(split, i, "elapsed", round(time.monotonic()-start), dict(dropped), flush=True)
            if split == "test" and dropped:
                raise ValueError(f"Refusing to shrink the pilot test set {dropped}")
            if (len(rows)+sum(dropped.values()) != manifest["splits"][split]["n"]
                    or {r["label"] for r in rows} != {0, 1}):
                raise ValueError(f"Incomplete or single-class {split}")
            path = out/f"{split}.json"
            path.write_text(json.dumps(rows, separators=(",", ":")))
            info = dict(n=len(rows), positive=sum(r["label"] for r in rows),
                        dropped=dict(dropped), tokens=sum(r["n"] for r in rows),
                        longest=max(r["n"] for r in rows), sha256=sha(path))
            details["splits"][split] = info
            print(split, info, flush=True)
    details["ids"] = sha(out/"ids.bin")
    tmp = out/"ready.tmp"
    tmp.write_text(json.dumps(details, indent=2))
    tmp.replace(out/"ready.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=32768)
    a = p.parse_args()
    build(a.src, a.out, a.jobs, a.max_tokens)
