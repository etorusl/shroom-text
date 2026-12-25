"""Replay the dev grid of the selected RAGTruth epoch. No test data or GPU."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shroom.scoring import G_GRID, TAUS, _pairs, _mask, topk_confidence, tune_thresholds


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dev_grid(items, raws):
    chosen = tune_thresholds(items, raws)
    records = []
    for item, raw in _pairs(items, raws):
        gold = _mask(item["labels"], len(item["response"]))
        selected = np.asarray(raw["bio"]) != 0
        if selected.shape != gold.shape:
            raise ValueError(f"Unaligned dev output for {item['id']}")
        records.append((raw["g"], topk_confidence(raw["p"]), gold.sum(), selected.sum(),
                        (gold & selected).sum()))
    g, local, gold, pred, hit = np.asarray(records, dtype=float).T
    dirty = gold > 0
    if not dirty.any() or dirty.all():
        raise ValueError("Both classes are required for the dev report")
    rows = []
    for gate in G_GRID:
        for tau in TAUS:
            keep = (g >= gate) & (local >= tau)
            highlighted = keep & (pred > 0)
            union = gold + keep * (pred - hit)
            iou = np.divide(keep * hit, union, out=np.ones_like(union), where=union > 0)
            rows.append(dict(g_thr=gate, tau=tau, selected=int((gate, tau) == (chosen["g_thr"], chosen["tau"])),
                             mean_iou=iou.mean(), dirty_iou=iou[dirty].mean(),
                             dirty_hits=int((keep & (hit > 0)).sum()),
                             false_alarms=int((highlighted & ~dirty).sum()),
                             flagged=int(highlighted.sum())))
    best = max(rows, key=lambda row: row["mean_iou"])
    if not best["selected"] or abs(best["mean_iou"]-chosen["iou"]) > 1e-10:
        raise ValueError("Grid disagrees with training-time selection")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=ROOT/"data/ragtruth-qa/dev.jsonl")
    parser.add_argument("--run", type=Path, default=ROOT/"runs/ragtruth-echo")
    parser.add_argument("--out", type=Path, default=ROOT/"output/ragtruth/dev-grid.csv")
    args = parser.parse_args()
    epoch = max(read(args.run/"history.jsonl"), key=lambda x:x["tune"]["iou"])
    rows = dev_grid(read(args.dev), read(args.run/"best_tune.raw.jsonl"))
    best = next(row for row in rows if row["selected"])
    if ({key:best[key] for key in ("g_thr","tau")} != epoch["thresholds"]
            or abs(best["mean_iou"]-epoch["tune"]["iou"]) > 1e-10
            or any(best[k] != epoch["tune"][k] for k in ("false_alarms","dirty_hits"))):
        raise ValueError("Saved history and dev replay differ")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Selected", epoch["epoch"], best)


if __name__ == "__main__":
    main()
