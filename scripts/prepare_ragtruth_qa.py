#!/usr/bin/env python3
"""Prepare the optional RAGTruth QA corpus for training a two-class span classifier."""

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen


REVISION = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
REPO = "ParticleMedia/RAGTruth"
BASE = f"https://raw.githubusercontent.com/{REPO}/{REVISION}"
# SHA-256 digests of the pinned files, also checked on offline reruns.
FILES = {
    "LICENSE": (1071, "b7fd7d6bdfe0cbba63c63a310914beb4a4acb8bf08da73849219f45385f5b244"),
    "dataset/source_info.jsonl": (15_117_971, "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b"),
    "dataset/response.jsonl": (21_458_735, "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073"),
}
TYPES = {
    "Evident Conflict": "contradiction",
    "Subtle Conflict": "contradiction",
    "Evident Baseless Info": "unsupported",
    "Subtle Baseless Info": "unsupported",
}


def atomic_write(path: Path, data: bytes) -> None:
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(data)
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def download(remote: str, size: int) -> bytes:
    # Keep ranges short for proxies with response-size limits.
    data = bytearray()
    while len(data) < size:
        start = len(data)
        end = min(size, start + 5_000_000) - 1
        url = f"{BASE}/{remote}?part={start // 5_000_000}"
        request = Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=90) as response:
            if response.status == 200 and start == 0:
                return response.read(size + 1)
            expected = f"bytes {start}-{end}/{size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError(f"{remote}: expected {expected}")
            chunk = response.read()
            if len(chunk) != end - start + 1:
                raise ValueError(f"{remote}: incomplete response for {expected}")
            data.extend(chunk)
    return bytes(data)


def prepare_raw(raw: Path, offline: bool) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for remote, (size, digest) in FILES.items():
        path = raw / Path(remote).name
        cached = path.is_file()
        if offline and not cached:
            raise FileNotFoundError(f"Missing offline input {path}")
        data = path.read_bytes() if cached else download(remote, size)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{path}: checksum mismatch for revision {REVISION}")
        if not cached:
            atomic_write(path, data)


def read_unique(path: Path, key: str) -> dict:
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            identifier = row[key]
            if not isinstance(identifier, str) or not identifier or identifier in rows:
                raise ValueError(f"{path}: invalid or duplicate {key} {identifier!r}")
            rows[identifier] = row
    return rows


def convert_labels(row: dict) -> list:
    """Keep the original span order and multiplicity for per-span classification."""
    answer = row["response"]
    labels = []
    for item in row["labels"]:
        start, end = item["start"], item["end"]
        if not (type(start) is int and type(end) is int and 0 <= start < end <= len(answer)
                and answer[start:end] == item["text"] and item["text"].strip()):
            raise ValueError(f"Invalid span {start}:{end} in response {row['id']}")
        label = {
            "start": start, "end": end, "text": item["text"],
            "label": TYPES[item["label_type"]], "prob": 1.0,
            "label_type": item["label_type"], "implicit_true": item["implicit_true"],
        }
        labels.append(label)
    return labels


def audit_labels(rows: list) -> dict:
    """Record affected response IDs without merging overlapping annotations."""
    audit = {key: [] for key in ("duplicate_span", "different_implicit_true", "overlap")}
    for row in rows:
        issues = set()
        for a, b in combinations(row["labels"], 2):
            if (a["start"], a["end"]) == (b["start"], b["end"]):
                if a["label"] != b["label"]:
                    raise ValueError(f"Ambiguous target in response {row['id']}")
                if a["implicit_true"] != b["implicit_true"]:
                    issues.add("different_implicit_true")
                elif a == b:
                    issues.add("duplicate_span")
            elif a["start"] < b["end"] and b["start"] < a["end"]:
                issues.add("overlap")
        for issue in issues:
            audit[issue].append(row["id"])
    return audit


def prepare_splits(raw: Path):
    sources = read_unique(raw / "source_info.jsonl", "source_id")
    responses = read_unique(raw / "response.jsonl", "id")
    qa = [r for r in responses.values() if sources[r["source_id"]]["task_type"] == "QA"]
    rows = [r for r in qa if r["quality"] == "good"]
    # Match the first (QA) draw from baseline/prepare_dataset.py before cleaning.
    train_ids = list(dict.fromkeys(r["source_id"] for r in rows if r["split"] == "train"))
    test_ids = {r["source_id"] for r in rows if r["split"] == "test"}
    if test_ids.intersection(train_ids) or {r["split"] for r in rows} != {"train", "test"}:
        raise ValueError("Invalid upstream QA split")
    dev_ids = set(random.Random(2024).sample(train_ids, 50))
    splits = {key: [] for key in ("train", "dev", "test")}
    counts = {key: Counter() for key in splits}
    for row in rows:
        sid = row["source_id"]
        split = "dev" if sid in dev_ids else row["split"]
        source = sources[sid]["source_info"]
        splits[split].append({
            "id": row["id"], "prompt": source["question"], "context": source["passages"],
            "response": row["response"], "labels": convert_labels(row),
            "meta": {"source_id": sid, "model": row["model"], "split": row["split"],
                     "quality": row["quality"], "temperature": row["temperature"]},
        })

    groups = {key: {r["meta"]["source_id"] for r in items} for key, items in splits.items()}
    if any(a & b for a, b in combinations(groups.values(), 2)) or groups["dev"] != dev_ids:
        raise ValueError("Unexpected source membership after splitting")
    for split, items in splits.items():
        spans = [label for item in items for label in item["labels"]]
        counts[split].update(Counter(s["label"] for s in spans))
        counts[split].update(
            responses=len(items), sources=len(groups[split]), spans=len(spans),
            positive_responses=sum(bool(x["labels"]) for x in items),
            implicit_true=sum(s["implicit_true"] for s in spans),
        )
    stats = {
        "revision": REVISION, "qa_quality": Counter(r["quality"] for r in qa),
        "dev_source_ids": sorted(dev_ids), "splits": counts,
        "affected_response_ids": {key: audit_labels(items) for key, items in splits.items()},
    }
    return splits, stats


ATTRIBUTION = f"""# RAGTruth QA

Prepared from [ParticleMedia/RAGTruth](https://github.com/{REPO}/tree/{REVISION}/dataset).
The upstream repository contains the [MIT license](LICENSE), copyright © 2023 Particle Media.
The QA questions and passages derive from [MS MARCO](https://microsoft.github.io/msmarco/),
which Microsoft provides for non-commercial research. Review its terms before reuse.

Please cite Wu et al. (2024), [RAGTruth](https://aclanthology.org/2024.acl-long.585/),
and Nguyen et al. (2016), [MS MARCO](https://arxiv.org/abs/1611.09268).

Only QA responses with good quality are used. The dev set contains 50 original
training sources selected with seed 2024 following the authors' [baseline](https://github.com/{REPO}/blob/{REVISION}/baseline/prepare_dataset.py).
The original test sources remain separate. The split in meta is the original split.
Each interval uses Python character offsets [start, end) in the unchanged response.
Repeated and nested spans are retained for independent classification. Offsets and
target consistency are checked. [stats.json](stats.json) lists response IDs with
duplicate labels, varying implicit_true flags for one interval or overlapping spans.

Evident and Subtle Conflict map to contradiction. Evident and Subtle Baseless Info
map to unsupported, including implicit_true facts absent from the reference.
The label_type and implicit_true fields preserve upstream annotations. The constant
prob of 1.0 marks a gold label and is not a calibrated model probability.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/ragtruth-qa"))
    parser.add_argument("--offline", action="store_true", help="Require cached inputs in ROOT/raw")
    args = parser.parse_args()
    root = args.root
    raw = root / "raw"
    prepare_raw(raw, args.offline)
    splits, stats = prepare_splits(raw)
    for split, rows in splits.items():
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        atomic_write(root / f"{split}.jsonl", payload.encode())
    atomic_write(root / "LICENSE", (raw / "LICENSE").read_bytes())
    atomic_write(root / "README.md", ATTRIBUTION.encode())
    atomic_write(root / "stats.json", (json.dumps(stats, indent=2) + "\n").encode())
    print(json.dumps(stats["splits"], indent=2))


if __name__ == "__main__":
    main()
