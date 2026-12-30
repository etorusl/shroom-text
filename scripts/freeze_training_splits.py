"""Freeze the three-domain train/validation indexes against the archived five-source run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.v1_1 import auxiliary, build_splits as b
from scripts.prepare_rag_mix import keys

NEW = ROOT / "benchmark/v1_1"
OLD = ROOT / "benchmark/v1"
REPORT = ROOT / "output/analysis/rag-datasets/mix/data.json"
OLD_FILES = ("manifest.json", "data/test.parquet", "materialize.py", "reference_metrics.json", "score.py")
NEW_FILES = ("README.md", "data/train.parquet", "data/validation.parquet", "splits.json",
             "build_splits.py", "auxiliary.py")


def _archive(path, report):
    if b.m.checksum(path) != report["sha256"]:
        raise ValueError(f"{path} differs from the original run")
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["meta"]["dataset"] in b.m.SOURCES:
                yield row


def freeze(cache, archive, out):
    audit = b.read(REPORT)
    test = b.read(OLD / "manifest.json")
    result = dict(version="1.1.0", test_sha256=test["files"]["test.jsonl"], splits={},
                  mixed={}, auxiliary=auxiliary.SOURCES)
    (out / "data").mkdir(parents=True, exist_ok=True)
    used = set()
    for name in b.m.SOURCES:
        spec = test["sources"][name]
        for _, row in b.m.source_rows(name, b.m.obtain(cache, spec, True)):
            used.update(keys(name, row))
            used.add(("id", row["id"]))
    for split, legacy in (("validation", "dev"), ("train", "train")):
        original = audit["outputs"][legacy]
        result["mixed"][split] = original
        rows = _archive(archive / (legacy + ".jsonl"), original)
        target = next(rows)
        entries, sources, current = [], {}, set()
        digest = hashlib.sha256()
        for name in b.m.SOURCES:
            filename, sha = next(iter(audit["sources"][f"{name}/{legacy}"].items()))
            base = test["sources"][name]
            url = base["url"].replace("/test-", f"/{split}-")
            spec = dict(filename=filename, sha256=sha, revision=base["revision"], url=url)
            path = b.m.obtain(cache, spec, True)
            stats = audit["splits"][legacy][name]
            n = positive = marks = sentences = raw = 0
            for pos, row in b.raw_rows(name, split, path):
                raw += 1
                if not target or row["id"] != target["id"]:
                    continue
                if b.compact(row, split) != target:
                    raise ValueError(f"Different content at {name}/{split} row {pos}")
                identity = set(keys(name, row)) | {("id", row["id"])}
                if identity.intersection(used):
                    raise ValueError(f"Split overlap at {row['id']}")
                current.update(identity)
                entries.append(b.m.index_entry(len(entries), name, pos, row))
                digest.update(b.m.line(row))
                n += 1
                positive += row["meta"]["gold"]
                sentences += len(row["meta"]["units"])
                marks += len(row["labels"])
                target = next(rows, None)
            if (n, positive, marks, raw) != (stats["n"], stats["positive"], stats["spans"], stats["raw"]):
                raise ValueError(f"Counts differ for {name}/{split}")
            part = "valid" if name == "trivia" and split == "validation" else split
            sources[name] = dict(spec, upstream_split=part, raw=raw, answers=n, positive=positive,
                                 sentences=sentences, positive_sentences=marks,
                                 excluded={k[9:]: v for k, v in stats.items() if k.startswith("excluded_")})
        if target is not None or len({e["id"] for e in entries}) != len(entries):
            raise ValueError(f"Incomplete or duplicated {split}")
        used.update(current)
        index = out / "data" / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(entries), index, compression="zstd")
        result["splits"][split] = dict(answers=len(entries), positive=sum(s["positive"] for s in sources.values()),
            unique_pairs=len({e["pair_id"] for e in entries}), sha256=digest.hexdigest(),
            index_sha256=b.m.checksum(index), sources=sources)
    (out / "splits.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def pack(out, additions=NEW):
    """Assemble a clean Hub tree without copying or mutating previous Git release files."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for root, files in ((OLD, OLD_FILES), (additions, NEW_FILES)):
        for name in files:
            shutil.copyfile(root / name, out / name)
    # GitHub keeps v1 files in a sibling folder. The frozen Hub release is flat.
    card = out / "README.md"
    body = card.read_text(encoding="utf-8").replace("](../v1/", "](")
    checksum_url = "https://huggingface.co/datasets/ruslann00/shroom-text-benchmark-v1/blob/v1.1.0/SHA256SUMS"
    card.write_text(body.replace(checksum_url, "SHA256SUMS"), encoding="utf-8")
    hashes = "".join(f"{b.m.checksum(out / name)}  {name}\n" for name in sorted(OLD_FILES + NEW_FILES))
    (out / "SHA256SUMS").write_text(hashes, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "data/shroom-v1/sources")
    p.add_argument("--archive", type=Path, default=ROOT / ".scratch/mix01")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Recreate the index files for auditing")
    action.add_argument("--pack", type=Path, help="Stage existing frozen files for the Hub")
    args = p.parse_args()
    if args.pack:
        pack(args.pack)
    else:
        info = freeze(args.cache, args.archive, args.out)
        for key, split in info["splits"].items():
            print(key, split["answers"], split["sha256"])
