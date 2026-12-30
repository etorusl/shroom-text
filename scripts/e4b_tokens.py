"""Tokenize the frozen mixed corpus with the local E4B processor in Echo mode."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import rag_mix_tokens as mix
from shroom.e4b import MODEL, REVISION

# Frozen source files, in the order used by rag_mix_tokens.cache.
SOURCES = {
    "dev": "9c5c25828fe18a4252f4c2e64547bfdfb0510bf4b8b5455097bec653790c8c41",
    "train": "df5f727b7e5feab37e6da0b03cbb6ba4c024519ca21ae1375db62d932a15ad8d",
}
TOKENIZER = "91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc"
LIMITS = dict.fromkeys(SOURCES, 131072)


class CompleteText:
    """Preserve both copies of the answer and every preceding context token."""

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.apply_chat_template = processor.apply_chat_template

    def __call__(self, **kwargs):
        return self.processor(**kwargs, truncation=False)


def cache(src, out, jobs, processor):
    for name, expected in SOURCES.items():
        if mix.sha(src/f"{name}.jsonl") != expected:
            raise ValueError(f"Unexpected mixed {name} split")
    if not processor.tokenizer.is_fast:
        raise ValueError("A fast E4B tokenizer is required for character offsets")
    # The original cache uses an ordered imap and forks its read-only processor.
    # Scope its module-level options to this call, including on worker failures.
    original = mix.MODEL, mix.REVISION, mix.LIMITS, mix.processor
    try:
        mix.MODEL, mix.REVISION, mix.LIMITS = MODEL, REVISION, LIMITS
        mix.processor = CompleteText(processor)
        manifest = mix.cache(src, out, jobs)
    finally:
        mix.MODEL, mix.REVISION, mix.LIMITS, mix.processor = original
    for name, expected in SOURCES.items():
        if manifest["splits"][name]["source_sha256"] != expected:
            raise ValueError(f"Mixed {name} changed during tokenization")
    return manifest


def build(model, src, out, jobs=8):
    if mix.sha(model/"tokenizer.json") != TOKENIZER:
        raise ValueError("Unexpected local E4B tokenizer")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    return cache(src, out, jobs, processor)


def read_data(directory):
    """Return read-only packed int32 token IDs and ordered rows for train_rag_mix."""
    directory = Path(directory)
    manifest = json.loads((directory/"ready.json").read_text())
    if (manifest["model"] != MODEL or manifest["revision"] != REVISION
            or manifest["echo"] is not True or set(manifest["splits"]) != set(SOURCES)):
        raise ValueError("Unexpected E4B tokenizer, prompt mode or splits")
    raw = directory/"ids.bin"
    if mix.sha(raw) != manifest["ids"]:
        raise ValueError("Token checksum mismatch")
    ids = np.memmap(raw, dtype="<i4", mode="r")
    sets, seen, offset = {}, set(), 0
    for part, limit in LIMITS.items():
        info = manifest["splits"][part]
        index, drops = directory/f"{part}.json", directory/f"{part}.excluded.json"
        if (info["max_tokens"] != limit or info["source_sha256"] != SOURCES[part]
                or mix.sha(index) != info["sha256"] or mix.sha(drops) != info["excluded_sha256"]):
            raise ValueError(f"{part} source, limit or checksum mismatch")
        rows = sets[part] = json.loads(index.read_text())
        excluded = json.loads(drops.read_text())
        labels = {(r["dataset"], bool(r["labels"])) for r in rows}
        if (labels != {(ds, y) for ds in mix.DATASETS for y in (True, False)}
                or any(info[k] != v for k, v in mix.summarize(rows, excluded).items())):
            raise ValueError(f"Invalid {part} labels or counts")
        for r in rows:
            if (r["id"] in seen or r["offset"] != offset
                    or not 0 <= r["start"] < r["end"] <= r["n"] <= limit
                    or len(r["offsets"]) != r["end"] - r["start"]
                    or (part == "dev" and bool(r["units"]) != (r["dataset"] in mix.DATASETS[2:]))):
                raise ValueError(f"Invalid {part} record {r['id']}")
            offset += r["n"]
            seen.add(r["id"])
        for r in excluded:
            if r["id"] in seen or (r["reason"] == "over_limit" and r["n"] <= limit):
                raise ValueError(f"Invalid {part} exclusion {r['id']}")
            seen.add(r["id"])
    if len(ids) != offset:
        raise ValueError("Token count mismatch")
    return ids, sets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "src", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    build(args.model, args.src, args.out, args.jobs)
    ids, sets = read_data(args.out)
    print("E4B_TOKENS_READY", len(ids), {k: len(v) for k,v in sets.items()}, flush=True)
