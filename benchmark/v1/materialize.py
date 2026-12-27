"""Reconstruct the frozen test split of SHROOM Text Benchmark v1 locally."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

# Hub snapshots may symlink each file to a different content-addressed blob.
HERE = Path(__file__).absolute().parent
SOURCES = ("techqa", "cuad", "trivia")
INPUTS = ("id", "prompt", "context", "response")
TYPES = {"contradicts": "contradiction", "not-mentioned": "unsupported",
         "supports": None, "supplementary": None}
BENCH_COLUMNS = ["id", "question", "documents", "generation_model_name", "response",
                 "response_sentences", "unsupported_response_sentence_keys", "adherence_score"]
TRIVIA_COLUMNS = ["question", "article", "answer", "model", "source", "answer_sentence_list",
                  "sentence_level_majority_vote", "response_level_label_binary",
                  "__index_level_0__", "split"]


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def line(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def group(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:24]


def align_sentences(text, sentences):
    """Align in order, ignoring only whitespace and preserving exact response offsets."""
    positions = [i for i, c in enumerate(text) if not c.isspace()]
    compact = "".join(text.split())
    units, pos = [], 0
    for sentence in sentences:
        needle = "".join(sentence.split())
        if not needle or not compact.startswith(needle, pos):
            raise ValueError(f"Sentence alignment failed at nonspace offset {pos}")
        end = pos + len(needle)
        units.append([positions[pos], positions[end - 1] + 1])
        pos = end
    if pos != len(positions):
        raise ValueError("Uncovered response suffix")
    return units


def span(text, bounds, label):
    a, b = bounds
    return dict(start=a, end=b, label=label, text=text[a:b])


def normalize(name, r):
    # Field order and whitespace are part of the original JSONL serialization.
    prompt = r["question"]
    if name == "trivia":
        context, response = r["article"], r["answer"]
        units = align_sentences(response, r["answer_sentence_list"])
        types = (TYPES[v] for v in r["sentence_level_majority_vote"])
        labels = [span(response, u, v) for u, v in zip(units, types, strict=True) if v is not None]
        meta = dict(group=group(prompt, context), generator=r["model"], source=r["source"],
                    position=None, units=units, gold=r["response_level_label_binary"])
        uid = f"trivia:{r['__index_level_0__']}"
    elif name in ("techqa", "cuad"):
        context, response = "\n\n".join(r["documents"]), r["response"]
        keys = [k.rstrip(".") for k, _ in r["response_sentences"]]
        raw = r["unsupported_response_sentence_keys"]
        missing = {k.rstrip(".") for k in raw}
        if len(set(keys)) != len(keys) or len(missing) != len(raw) or not missing.issubset(keys):
            raise ValueError(f"Ambiguous sentence key for {r['id']}")
        units = align_sentences(response, [s for _, s in r["response_sentences"]])
        labels = [span(response, u, None) for k, u in zip(keys, units, strict=True) if k in missing]
        if type(r["adherence_score"]) is not bool:
            raise ValueError("Expected boolean adherence_score")
        generator = r["generation_model_name"]
        uid = f"{name}:{r['id']}:{generator}"
        meta = dict(group=group(context) if name == "cuad" else group(prompt, context),
                    generator=generator, source=name, position=None, units=units,
                    gold=int(not r["adherence_score"]), key_cleanup=any(k.endswith(".") for k in raw))
    else:
        raise ValueError(f"Unknown source {name}")
    if not all(x.strip() for x in (prompt, context, response)) or meta["gold"] != int(bool(labels)):
        raise ValueError(f"Incomplete example or inconsistent gold for {uid}")
    return dict(id=uid, context=context, prompt=prompt, response=response, labels=labels, meta=meta)


def source_rows(name, path):
    columns = TRIVIA_COLUMNS if name == "trivia" else BENCH_COLUMNS
    for pos, raw in enumerate(pq.read_table(path, columns=columns).to_pylist()):
        if name != "trivia" or raw["split"] == "test":
            yield pos, normalize(name, raw)


def index_entry(order, name, pos, row):
    return dict(order=order, dataset=name, id=row["id"], source_row=pos,
                pair_id=group(row["prompt"], row["context"]), group_id=row["meta"]["group"],
                row_sha256=hashlib.sha256(line(row)).hexdigest())


def obtain(directory, spec, offline):
    """Only use public upstream resources and always verify contents before processing."""
    target = directory / spec["filename"]
    if not target.exists():
        if offline:
            raise FileNotFoundError(target)
        req = Request(spec["url"], headers={"User-Agent": "shroom-text-benchmark/1.0"})
        for attempt in range(3):
            try:
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    dest = Path(tmp) / "download"
                    with urlopen(req, timeout=100) as response, dest.open("wb") as f:
                        for chunk in iter(lambda: response.read(1 << 20), b""):
                            f.write(chunk)
                    if checksum(dest) != spec["sha256"]:
                        raise ValueError(f"Unexpected upstream checksum for {target.name}")
                    dest.replace(target)
                break
            except (TimeoutError, URLError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if checksum(target) != spec["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for cached source {target}")
    return target


def build(out, source_dir=None, offline=False):
    """Write the full test set and a separate model-input file. Return the test path."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    directory = Path(source_dir) if source_dir else out / "sources"
    directory.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    index = HERE / "data/test.parquet"
    if checksum(index) != manifest["index_sha256"]:
        raise ValueError("Index checksum mismatch")
    rows = pq.read_table(index).to_pylist()
    if len(rows) != manifest["answers"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Index size or ID uniqueness check failed")
    i = positive = 0
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        with (tmp/"test.jsonl").open("wb") as full, (tmp/"inputs.jsonl").open("wb") as blind:
            for name in SOURCES:
                spec = manifest["sources"][name]
                path = obtain(directory, spec, offline)
                start, digest = i, hashlib.sha256()
                for pos, row in source_rows(name, path):
                    if i >= len(rows) or index_entry(i, name, pos, row) != rows[i]:
                        raise ValueError(f"Mismatch at row {i} ({name}, upstream row {pos})")
                    b = line(row)
                    digest.update(b)
                    full.write(b)
                    blind.write(line({k: row[k] for k in INPUTS}))
                    positive += row["meta"]["gold"]
                    i += 1
                if i-start != spec["answers"] or digest.hexdigest() != spec["normalized_sha256"]:
                    raise ValueError(f"Original test shard differs for {name}")
        if i != len(rows) or positive != manifest["positive"]:
            raise ValueError("Incomplete test split")
        for file in ("test.jsonl", "inputs.jsonl"):
            if checksum(tmp/file) != manifest["files"][file]:
                raise ValueError(f"Checksum mismatch for {file}")
            if (out/file).exists() and checksum(out/file) != manifest["files"][file]:
                raise FileExistsError(f"Choose an empty output directory to avoid overwriting {out/file}")
        for file in ("test.jsonl", "inputs.jsonl"):
            if not (out/file).exists():
                (tmp/file).replace(out/file)
    return out / "test.jsonl"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Local output directory")
    parser.add_argument("--source-dir", type=Path, help="Directory for pinned Parquet files (default OUT/sources)")
    parser.add_argument("--offline", action="store_true", help="Only use previously downloaded files")
    args = parser.parse_args()
    test = build(args.out, args.source_dir, args.offline)
    print(f"Verified 1,469 responses in {test} (SHA-256 {checksum(test)}).")
