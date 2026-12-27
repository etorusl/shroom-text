"""Reproduce the v1 release index and reference report from the audited runs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.v1 import materialize as m
from benchmark.v1.score import score

RAGBENCH = "97808f3e5fd16ede40bbff6c2949af8139b2eb7b"
TRIVIA = "c133bbf1fe751b7c0d04ea79f92cfbc9bef8f611"
EXPECTED = {"techqa": ("techqa.parquet", 314, 131, "0ba6b5cff4eb64c4bccf45471663675f9a5068390c2ab656b0c2143fc03026a8"),
            "cuad": ("cuad.parquet", 510, 38, "fa2a5457c5ba12abfe077fa2a1d461df975bbe1082e41f8e6ad237bee44e7f5f"),
            "trivia": ("triviaplus_dataset.parquet", 645, 224, "1f26f5e6c35964b26d4cf494c4a528fc3a7c773941404ee5a2c233551bcb0a02")}
REPORTS = ROOT / "output/analysis/rag-datasets"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+"\n", encoding="utf-8")


def freeze(src, original, out, predictions=None):
    rows, entries, sources = [], [], {}
    full, blind = hashlib.sha256(), hashlib.sha256()
    audit = read(REPORTS / "metrics.json")["files"]
    for name in m.SOURCES:
        filename, n, pos, expected = EXPECTED[name]
        ref = original / f"{name}.jsonl"
        path = src / filename
        if m.checksum(ref) != expected or m.checksum(path) != audit[filename]["sha256"]:
            raise ValueError(f"{name}: mismatched original inputs")
        revision = TRIVIA if name == "trivia" else RAGBENCH
        url = audit[filename]["url"].replace("/main/", f"/{revision}/")
        if revision not in url:
            raise ValueError("Unpinned input URL")
        part = []
        with ref.open("rb") as f:
            for (index, row), old in zip(m.source_rows(name, path), f, strict=True):
                if m.line(row) != old:
                    raise ValueError(f"{name}: row {index} differs from original run")
                full.update(old)
                blind.update(m.line({k: row[k] for k in m.INPUTS}))
                entries.append(m.index_entry(len(entries), name, index, row))
                part.append(row)
        if len(part) != n or sum(r["meta"]["gold"] for r in part) != pos:
            raise ValueError("Changed cohort")
        sources[name] = dict(filename=filename, url=url, revision=revision, sha256=m.checksum(path),
                             filter="split == test" if name == "trivia" else "entire test shard",
                             normalized_sha256=expected, answers=n, positive=pos,
                             sentences=sum(len(r["meta"]["units"]) for r in part),
                             positive_sentences=sum(len(r["labels"]) for r in part))
        rows.extend(part)
    if len({r["id"] for r in entries}) != 1469 or len({r["pair_id"] for r in entries}) != 1124:
        raise ValueError("Changed IDs or pairs")
    (out / "data").mkdir(parents=True, exist_ok=True)
    index = out / "data/test.parquet"
    pq.write_table(pa.Table.from_pylist(entries), index, compression="zstd")
    manifest = dict(name="SHROOM Text Benchmark", version="1.0.0", language="en", split="test",
                    answers=1469, positive=393, negative=1076, unique_pairs=1124,
                    positive_sentences=1256, order=list(m.SOURCES), index_sha256=m.checksum(index),
                    sources=sources, files={"test.jsonl":full.hexdigest(),"inputs.jsonl":blind.hexdigest()})
    dump(out / "manifest.json", manifest)
    if predictions:
        reports = {}
        for variant, stats in (("base", "baseline"), ("mixed", "mixed-test")):
            saved = read(REPORTS / stats / "run.json")
            preds = []
            for name in m.SOURCES:
                p = predictions / variant / name / "predictions.jsonl"
                if m.checksum(p) != saved["completed"][name]["sha256"]:
                    raise ValueError(f"Unverified predictions for {variant}/{name}")
                with p.open(encoding="utf-8") as f:
                    preds.extend(json.loads(x) for x in f)
            reports[variant] = score(rows, preds)
        dump(out / "reference_metrics.json", reports)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT/".scratch/rag_candidates")
    parser.add_argument("--original", type=Path, default=ROOT/".scratch/transfer_data")
    parser.add_argument("--predictions", type=Path, default=ROOT/".scratch/rag-mix-eval")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.sources, args.original, args.out, args.predictions)["files"])
