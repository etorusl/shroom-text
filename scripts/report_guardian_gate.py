"""Audit frozen binary Guardian Gate scores. Requires only NumPy and Python 3.12.

The decision threshold is fixed. No BIO, secondary confidence or type is used.
Undefined AUROC or AP is null. A zero denominator in P/R/F1 gives zero.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


THRESHOLD = 0.5
BANDS = ("1-4096", "4097-8192", "8193-16384", "16385-32768", "32769+")


def read_unique(path):
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line_no, row in enumerate(map(json.loads, file), 1):
            uid = row.get("id") if isinstance(row, dict) else None
            if not isinstance(uid, str) or not uid.strip() or uid in rows:
                raise ValueError(f"{path}:{line_no}: missing, invalid or duplicate ID")
            rows[uid] = row
    return rows


def paired(labels, predictions):
    gold, pred = read_unique(labels), read_unique(predictions)
    if not gold or gold.keys() != pred.keys():
        raise ValueError(f"Empty or unmatched inputs. Missing {len(gold.keys() - pred.keys())}, "
                         f"extra {len(pred.keys() - gold.keys())}")
    rows = []
    for uid, item in gold.items():
        out = pred[uid]
        y, g, n = item.get("label"), out.get("g"), out.get("tokens")
        if type(y) is not int or y not in (0, 1):
            raise ValueError(f"{uid}: expected binary label")
        if type(g) not in (int, float) or not 0 <= g <= 1:
            raise ValueError(f"{uid}: expected Gate probability in [0,1]")
        if type(n) is not int or n < 1:
            raise ValueError(f"{uid}: expected positive input token count")
        if "truncated" in out and type(out["truncated"]) is not bool:
            raise ValueError(f"{uid}: expected boolean truncated")
        fields = ("kind", "origin", "cluster")
        if any(not isinstance(item.get(k), str) or not item[k].strip() for k in fields):
            raise ValueError(f"{uid}: expected nonempty kind, origin and cluster")
        if "domain" not in item or not isinstance(item["domain"], (str, type(None))):
            raise ValueError(f"{uid}: expected domain string or null")
        rows.append(dict(label=y, g=g, tokens=n, truncated=out.get("truncated"),
                         **{k: item[k] for k in (*fields, "domain")}))
    return rows


def scorer(rows):
    """Bin equal scores together once, then optionally weight entire clusters."""
    y = np.array([r["label"] for r in rows], dtype=bool)
    levels, bins = np.unique([r["g"] for r in rows], return_inverse=True)
    cutoff = np.searchsorted(levels, THRESHOLD)

    def compute(weights=None):
        w = np.ones(len(rows)) if weights is None else weights
        pos = np.bincount(bins, w * y)
        neg = np.bincount(bins, w * ~y)
        tp, fp = int(pos[cutoff:].sum()), int(neg[cutoff:].sum())
        fn, tn = int(pos[:cutoff].sum()), int(neg[:cutoff].sum())
        actual, predicted, n = tp + fn, tp + fp, tp + tn + fp + fn
        # AUROC gives half credit to tied pairs. AP is a step integral over
        # descending thresholds, including all items sharing each threshold.
        auc = ap = None
        if 0 < actual < n:
            wins = pos * (neg.cumsum() - 0.5 * neg)
            auc = float(wins.sum() / (actual * (n - actual)))
        if actual:
            precision = pos[::-1].cumsum() / np.maximum((pos + neg)[::-1].cumsum(), 1)
            ap = float((pos[::-1] * precision).sum() / actual)
        f1 = 2 * tp / max(actual + predicted, 1)
        baseline = 2 * actual / (n + actual)
        return dict(n=n, tp=tp, fp=fp, fn=fn, tn=tn, positive_rate=actual / n,
                    predicted_rate=predicted / n, accuracy=(tp + tn) / n,
                    precision=tp / max(predicted, 1), recall=tp / max(actual, 1), f1=f1,
                    auroc=auc, average_precision=ap, always_one_f1=baseline,
                    delta_f1_vs_always_one=f1 - baseline)
    return compute


def bootstrap(rows, draws=2000, seed=13):
    """Percentile intervals. Each draw keeps all examples of sampled clusters."""
    levels, idx = np.unique([r["cluster"] for r in rows], return_inverse=True)
    n = len(levels)
    rng = np.random.default_rng(seed)
    compute = scorer(rows)
    point = compute()
    keys = ("auroc", "average_precision", "accuracy", "precision", "recall", "f1",
            "delta_f1_vs_always_one")
    values = {k: [] for k in keys}
    if n > 1:
        for _ in range(draws):
            weights = np.bincount(rng.integers(n, size=n), minlength=n)
            metrics = compute(weights[idx])
            for k in keys:
                if metrics[k] is not None:
                    values[k].append(metrics[k])
    estimates = {}
    for k, sample in values.items():
        interval = np.quantile(sample, [.025, .975]).tolist() if sample else None
        estimates[k] = dict(value=point[k], interval95=interval, valid_draws=len(sample))
    return dict(group="cluster", n_clusters=n, seed=seed, draws=draws if n > 1 else 0,
                estimates=estimates)


def report(rows):
    result = dict(threshold=THRESHOLD, overall=scorer(rows)(), bootstrap=bootstrap(rows))
    for field in ("kind", "domain", "origin", "tokens", "truncated"):
        if field == "truncated" and all(r[field] is None for r in rows):
            continue
        groups = defaultdict(list)
        for r in rows:
            value = r[field]
            if field == "tokens":
                value = BANDS[bisect_left((4096, 8192, 16384, 32768), value)]
            if not isinstance(value, str):
                value = json.dumps(value)
            groups[value].append(r)
        order = BANDS if field == "tokens" else sorted(groups)
        result["by_" + field] = {k: scorer(groups[k])() for k in order if k in groups}
    return result


def save(out, result):
    out.mkdir(exist_ok=True, parents=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False,
                                                 ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["group", "value", *result["overall"]])
        writer.writeheader()
        writer.writerow(dict(group="overall", value="all", **result["overall"]))
        for group, subsets in result.items():
            if group.startswith("by_"):
                for value, scores in subsets.items():
                    writer.writerow(dict(group=group, value=value, **scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("labels", "predictions", "out"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    result = report(paired(args.labels, args.predictions))
    save(args.out, result)
    print(json.dumps(result["overall"], indent=2, allow_nan=False))
