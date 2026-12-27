"""Reconstruct the three SHROOM Text splits and optionally the original Mixed inputs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

# Keep the snapshot directory even when Hugging Face caches files as symlinks.
HERE = Path(__file__).absolute().parent
V1 = HERE if (HERE / "materialize.py").is_file() else HERE.parent / "v1"
PARTS = ("train", "validation")


def _module(path):
    spec = spec_from_file_location(path.stem, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


m = _module(V1 / "materialize.py")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raw_rows(name, split, source):
    """Preserve physical file offsets even for TRIVIA+ with interleaved partitions."""
    part = "valid" if split == "validation" else split
    columns = m.TRIVIA_COLUMNS if name == "trivia" else m.BENCH_COLUMNS
    pos = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=64, columns=columns):
        for raw in batch.to_pylist():
            if name != "trivia" or raw["split"] == part:
                yield pos, m.normalize(name, raw)
            pos += 1


def compact(row, split):
    """Project sentence labels to the exact input format of the Mixed run."""
    spans = [dict(start=s["start"], end=s["end"], label=s["label"]) for s in row["labels"]]
    meta = dict(dataset=row["id"].partition(":")[0])
    if split == "validation":
        meta["units"] = row["meta"]["units"]
    return dict(id=row["id"], context=row["context"], prompt=row["prompt"],
                response=row["response"], labels=spans, meta=meta)


def _records(split, config, directory, offline):
    index = HERE / "data" / f"{split}.parquet"
    if m.checksum(index) != config["index_sha256"]:
        raise ValueError(f"{split} index checksum mismatch")
    entries = pq.read_table(index).to_pylist()
    if len(entries) != config["answers"] or len({e["id"] for e in entries}) != len(entries):
        raise ValueError(f"{split} index size or ID uniqueness mismatch")
    i = positive = 0
    for name in m.SOURCES:
        spec = config["sources"][name]
        file = m.obtain(directory, spec, offline)
        start = i
        for pos, row in raw_rows(name, split, file):
            if i == len(entries) or (entries[i]["dataset"], entries[i]["source_row"]) != (name, pos):
                continue  # Excluded before training. Only frozen index positions are eligible.
            if m.index_entry(i, name, pos, row) != entries[i]:
                raise ValueError(f"{split} membership or content changed at index {i}")
            yield row
            i += 1
            positive += row["meta"]["gold"]
        if i - start != spec["answers"]:
            raise ValueError(f"Incorrect row count for {split}/{name}")
    if i != len(entries) or positive != config["positive"]:
        raise ValueError(f"Incomplete {split} split")


def build(out, source_dir=None, offline=False, mixed=False, include_test=True):
    """Verify all new files before installing them. Reuse an existing v1.0.0 test."""
    out = Path(out)
    directory = Path(source_dir) if source_dir else out / "sources"
    for folder in (out, directory):
        folder.mkdir(parents=True, exist_ok=True)
    spec = read(HERE / "splits.json")
    if spec["test_sha256"] != read(V1 / "manifest.json")["files"]["test.jsonl"]:
        raise ValueError("Incompatible test manifest")
    if include_test:
        m.build(out, directory, offline)
    expected = {f"{s}.jsonl": spec["splits"][s]["sha256"] for s in PARTS}
    with TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        with ExitStack() as stack:
            if mixed:
                aux = _module(HERE / "auxiliary.py")
                if aux.SOURCES != spec["auxiliary"]:
                    raise ValueError("Auxiliary revision mismatch")
                paths = {k: m.obtain(directory, v, offline) for k, v in aux.SOURCES.items()}
                (tmp / "mixed").mkdir()
                streams = {}
                for s in PARTS:
                    name = "mixed/train.jsonl" if s == "train" else "mixed/dev.jsonl"
                    streams[s] = stack.enter_context((tmp / name).open("wb"))
                    expected[name] = spec["mixed"][s]["sha256"]
                for s, row in aux.iter_rows(paths):
                    streams[s].write(m.line(row))
            for s in PARTS:
                with (tmp / f"{s}.jsonl").open("wb") as target:
                    for row in _records(s, spec["splits"][s], directory, offline):
                        target.write(m.line(row))
                        if mixed:
                            streams[s].write(m.line(compact(row, s)))
        for file, digest in expected.items():
            if m.checksum(tmp / file) != digest:
                raise ValueError(f"Output checksum mismatch for {file}")
            if (out / file).exists() and m.checksum(out / file) != digest:
                raise FileExistsError(f"Refusing to overwrite {out / file}")
        for file in expected:
            target = out / file
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                (tmp / file).replace(target)
    return [out / file for file in expected] + ([out / "test.jsonl"] if include_test else [])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, help="Cache directory (default OUT/sources)")
    p.add_argument("--offline", action="store_true", help="Only use previously downloaded files")
    p.add_argument("--skip-test", action="store_true", help="Build training and validation only")
    p.add_argument("--mixed", action="store_true", help="Also write the five-source Mixed files")
    args = p.parse_args()
    for path in build(args.out, args.source_dir, args.offline, args.mixed, not args.skip_test):
        with path.open("rb") as file:
            print(f"Verified {sum(1 for _ in file):,} rows in {path}")
