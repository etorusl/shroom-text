"""Replay saved decoder policies and compare Mixed with and without Gate by source group."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.v1.score import _counts, score
from scripts.run_decoder import project

RESULTS = ROOT / "output/analysis/rag-datasets"
DECODER = RESULTS / "decoder"
BENCH = ROOT / "benchmark/v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def paired(gold, a, b, repeats=5000, seed=13):
    """Stratify by dataset. Preserve group membership and pool before computing F1."""
    groups = defaultdict(lambda: defaultdict(lambda: np.zeros((2, 6), dtype=np.int64)))
    tables = [{x["id"]: x for x in preds} for preds in (a, b)]
    for item in gold:
        uid = item["id"]
        block = groups[uid.split(":", 1)[0]][item["meta"]["group"]]
        for j, index in enumerate(tables):
            c = _counts(item, index[uid])
            block[j] += (c["hits"], c["actual"], c["predicted"], c["tp"], c["positive"], c["flagged"])
    rng = np.random.default_rng(seed)
    sums = np.zeros((repeats, 2, 6), dtype=np.int64)
    for name in sorted(groups):
        units = np.array(list(groups[name].values()))
        n = len(units)
        for start in range(0, repeats, 128):
            chunk = sums[start:start+128]
            idx = rng.integers(n, size=(len(chunk),n))
            chunk += units[idx].sum(axis=1)
    intervals = {}
    for i, label in ((0, "sentence_f1"), (3, "response_f1")):
        f1 = 2*sums[:,:,i] / np.maximum(sums[:,:,i+1]+sums[:,:,i+2], 1)
        intervals[label] = np.quantile(f1[:,1]-f1[:,0], [.025, .975]).tolist()
    return dict(delta="topk minus baseline", seed=seed, repeats=repeats,
                source_groups={s:len(g) for s,g in groups.items()}, delta_interval95=intervals)


def validate(result, ref):
    for section in ("response","localization","char"):
        for name,value in result[section].items():
            if isinstance(value, (int,float)) and name in ref[section]:
                if abs(ref[section][name] - value) > 1e-10:
                    raise ValueError(f"{section}/{name} mismatch")


def replay(gold_file):
    manifest = read(BENCH/"manifest.json")
    if sha256(gold_file.read_bytes()).hexdigest() != manifest["files"]["test.jsonl"]:
        raise ValueError("Expected the frozen English test file")
    gold = rows(gold_file)
    reference = read(BENCH/"reference_metrics.json")
    for model in ("base","mixed"):
        pred = rows(RESULTS/"benchmark-predictions"/f"{model}.jsonl")
        if score(gold, pred) != reference[model]:
            raise ValueError(f"Changed reference results for {model}")
    state = read(DECODER/"learned/pool.json")
    policies = {}
    for folder,variant in (("base","base"), ("mixed","mixed"), ("encoder","encoder"),
                           ("fresh/eval","encoder")):
        source = DECODER/folder
        raw = []
        for dataset in manifest["order"]:
            raw.extend(rows(source/"predictions"/f"{dataset}.jsonl"))
        checks = read(source/"metrics.json")[variant]
        if folder == "mixed":
            checks.update(read(DECODER/"learned/metrics.json")[variant])
        for mode,expected in checks.items():
            pred = [dict(project(x,mode,state), g=x["g"]) for x in raw]
            result = score(gold,pred)
            validate(result["overall"],expected["english"])
            for name,part in result["by_dataset"].items():
                validate(part,expected[name])
            if folder=="mixed":
                policies[mode] = pred
    for name in ("gru","encoder"):
        folder = RESULTS/"e4b/full"/name/"eval"
        pred = [x for ds in manifest["order"] for x in rows(folder/f"{ds}.jsonl")]
        result = score(gold,pred)
        expected = read(folder/"metrics.json")
        validate(result["overall"],expected["english"])
        for ds,part in result["by_dataset"].items():
            validate(part,expected[ds])
    return paired(gold,policies["baseline"],policies["topk"]),policies["topk"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=ROOT/"data/shroom-v1/test.jsonl")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    ci, predictions = replay(args.gold)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"topk-intervals.json").write_text(json.dumps(ci,indent=2)+"\n")
    (args.out/"topk.jsonl").write_text("".join(json.dumps(x)+"\n" for x in predictions))
    print("Verified 12 decoder variants, two E4B models and both reference runs",ci)
