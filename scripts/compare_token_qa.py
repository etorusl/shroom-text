"""Paired, untyped RAGTruth QA comparison on final predictions, without threshold fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 13
COLUMNS = ("n", "positive", "flagged", "tp", "chars", "gold_chars", "pred_chars", "shared_chars",
           "iou_sum", "dirty_iou_sum", "dirty_hits", "nonwhite_hits", "near_hits",
           "gold_spans", "pred_spans", "matched_gold", "matched_pred", "near_gold", "near_pred")


def _spans(row, length):
    labels = row.get("labels")
    if not isinstance(labels, list):
        raise ValueError(f"{row['id']}: expected a list of labels")
    mask = np.zeros(length, dtype=bool)
    spans = set()
    for span in labels:
        a, b = span.get("start"), span.get("end")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= length:
            raise ValueError(f"{row['id']}: invalid interval [{a}, {b})")
        spans.add((a, b))
        mask[a:b] = True
    return mask, spans


def _counts(item, pred):
    text = item["response"]
    gold, a = _spans(item, len(text))
    selected, b = _spans(pred, len(text))
    shared = int((gold & selected).sum())
    union = int((gold | selected).sum())
    iou = shared / union if union else 1.
    hit_gold, hit_pred, near_gold, near_pred = set(), set(), set(), set()
    nonwhite = False
    for g in a:
        for p in b:
            # Python half-open offsets. Adjacent spans have gap 0, not an overlap.
            start, end = max(g[0], p[0]), min(g[1], p[1])
            gap = max(g[0] - p[1], p[0] - g[1])
            if start < end:
                hit_gold.add(g)
                hit_pred.add(p)
                nonwhite |= bool(text[start:end].strip())
            if gap <= 10:
                near_gold.add(g)
                near_pred.add(p)
    return (1, bool(a), bool(b), bool(a and b), len(text), gold.sum(), selected.sum(), shared,
            iou, iou if a else 0., bool(shared), nonwhite, bool(near_gold),
            len(a), len(b), len(hit_gold), len(hit_pred), len(near_gold), len(near_pred))


def _ratio(num, den):
    return num / np.maximum(den, 1)


def _rates(counts):
    c = dict(zip(COLUMNS, counts.T, strict=True))
    result = dict(iou=_ratio(c["iou_sum"], c["n"]),
                  dirty_iou=_ratio(c["dirty_iou_sum"], c["positive"]),
                  highlighted_fraction=_ratio(c["pred_chars"], c["chars"]),
                  false_positive_rate=_ratio(c["flagged"]-c["tp"], c["n"]-c["positive"]))
    for label, tp, pred, gold in (("response","tp","flagged","positive"),
                                  ("char","shared_chars","pred_chars","gold_chars")):
        result[label+"_precision"] = _ratio(c[tp], c[pred])
        result[label+"_recall"] = _ratio(c[tp], c[gold])
        result[label+"_f1"] = _ratio(2*c[tp], c[pred]+c[gold])
    for key in ("dirty", "nonwhite", "near"):
        result[key+"_hit_rate"] = _ratio(c[key+"_hits"], c["positive"])
    for label, key in (("span_overlap","matched"), ("span_near","near")):
        result[label+"_precision"] = _ratio(c[key+"_pred"], c["pred_spans"])
        result[label+"_recall"] = _ratio(c[key+"_gold"], c["gold_spans"])
    return result


def _summary(counts):
    c = dict(zip(COLUMNS, map(int, counts), strict=True))
    r = {k:float(v) for k,v in _rates(counts).items()}
    report = dict(n=c["n"], n_dirty=c["positive"], n_clean=c["n"]-c["positive"],
                  dirty_hits=c["dirty_hits"], nonwhite_hits=c["nonwhite_hits"], near_hits=c["near_hits"])
    for label, tp, pred, gold in (("response","tp","flagged","positive"),
                                  ("char","shared_chars","pred_chars","gold_chars")):
        report[label] = dict(tp=c[tp], fp=c[pred]-c[tp], fn=c[gold]-c[tp], support=c[gold],
                             **{m:r.pop(label+"_"+m) for m in ("precision","recall","f1")})
    report["response"]["tn"] = report["n_clean"] - report["response"]["fp"]
    for label, key in (("span_overlap","matched"), ("span_near","near")):
        report[label] = dict(gold=c["gold_spans"], predicted=c["pred_spans"],
                             matched_gold=c[key+"_gold"], matched_pred=c[key+"_pred"],
                             precision=r.pop(label+"_precision"), recall=r.pop(label+"_recall"))
    return dict(report, **r)


def _paired(counts, sources, repeats):
    # All responses from the same source, and both predictions of every response,
    # enter the same bootstrap draw. Recompute pooled ratios within each draw.
    groups = {}
    indices = [groups.setdefault(k, len(groups)) for k in sources]
    units = np.zeros((len(groups), 2, len(COLUMNS)), dtype=float)
    np.add.at(units, indices, counts)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(groups), size=(repeats, len(groups)))
    # Draw multiplicities avoid allocating [repeats, sources, models, metrics].
    freq = np.stack([np.bincount(d, minlength=len(groups)) for d in draws])
    samples = (freq @ units.reshape(len(groups), -1)).reshape(repeats, 2, len(COLUMNS))
    old, new = [_rates(samples[:,i]) for i in (0, 1)]
    return dict(unit="source_id", sources=len(groups), repeats=repeats, seed=SEED,
                delta_interval95={k:np.quantile(new[k]-old[k], [.025,.975]).tolist() for k in old})


def compare(items, old_predictions, new_predictions, repeats=5000):
    """IDs must match. Deltas are token minus character, in fractions, not percentage points."""
    if not items or repeats <= 0:
        raise ValueError("Expected nonempty data and positive bootstrap repeats")
    all_ids = {row["id"] for row in items}
    paired = []
    for predictions in (old_predictions, new_predictions):
        by_id = {p["id"]:p for p in predictions}
        if len(all_ids) != len(items) or len(predictions) != len(items) or by_id.keys() != all_ids:
            raise ValueError("Duplicate or unmatched IDs")
        paired.append(np.asarray([_counts(row, by_id[row["id"]]) for row in items], dtype=float))
    counts = np.stack(paired, axis=1)
    sources = [r["meta"]["source_id"] for r in items]
    models = np.asarray([r["meta"].get("model", "unknown") for r in items])
    total = counts.sum(axis=0)
    old, new = map(_rates, total)
    subgroups = {}
    for model in sorted(set(models.tolist())):
        a, b = counts[models == model].sum(axis=0)
        subgroups[model] = dict(baseline=_summary(a), token=_summary(b))
    return dict(baseline=_summary(total[0]), token=_summary(total[1]),
                delta={k:float(new[k]-old[k]) for k in old},
                bootstrap=_paired(counts, sources, repeats), per_generator=subgroups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("test","baseline","new","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5000)
    args = parser.parse_args()
    files = dict(test=args.test, baseline=args.baseline, token=args.new)
    if args.out.resolve() in {path.resolve() for path in files.values()}:
        parser.error("Choose an output distinct from the inputs")
    blobs = {k:p.read_bytes() for k,p in files.items()}
    items, old, new = ([json.loads(line) for line in b.splitlines() if line.strip()] for b in blobs.values())
    result = compare(items, old, new, args.repeats)
    result["sha256"] = {k:hashlib.sha256(b).hexdigest() for k,b in blobs.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix+".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(args.out)
    print("Paired QA comparison", result["baseline"]["response"], result["token"]["response"])


if __name__ == "__main__":
    main()
