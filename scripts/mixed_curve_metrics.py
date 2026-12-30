"""Response and BIO diagnostics shared by Mixed train and dev, without sentence units."""
from collections import Counter


SOURCES = ("ragtruth", "ragognize", "techqa", "cuad", "trivia")
BENCHMARK = ("techqa", "cuad", "trivia")


def _bounds(spans, text, uid):
    if not isinstance(spans, list):
        raise ValueError(f"{uid}: expected a list of spans")
    bounds = []
    for span in spans:
        a, b = span.get("start"), span.get("end")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError(f"{uid}: invalid span [{a}, {b})")
        bounds.append((a, b))
    return bounds


def _metrics(c):
    n, pos = c["n"], c["positives"]

    def binary(key):
        tp, predicted = c[key, "tp"], c[key]
        fp, fn = predicted - tp, pos - tp
        return dict(tp=tp, fp=fp, fn=fn, tn=n-pos-fp, precision=tp/max(predicted, 1),
                    recall=tp/max(pos, 1), f1=2*tp/max(predicted+pos, 1))

    result = dict(n=n, positives=pos, response=binary("response"), gate=binary("gate"),
                  topk=binary("topk"), all_o_rate_all=c["all_o_all"]/n if n else None)
    for key in ("all_o", "empty_bio", "hit"):
        result[key] = c[key]
        result[key + "_rate"] = c[key]/pos if pos else None
    return result


def summarize(rows, preds):
    """Pool answer counts before computing rates, using the original 0.5 cutoffs.

    all_o and empty_bio count positive answers before either filter, respectively
    before and after cleanup. A hit needs a non-whitespace overlap after both filters.
    """
    if not rows or len(rows) != len(preds):
        raise ValueError("Missing or mismatched predictions")
    seen = set()
    counts = {name: Counter() for name in SOURCES}
    for row, pred in zip(rows, preds, strict=True):
        uid, name = row["id"], row["dataset"]
        if pred.get("id") != uid or uid in seen or name not in counts:
            raise ValueError(f"{uid}: mismatched ID, duplicate or unknown source")
        seen.add(uid)
        if (any(type(pred.get(k)) not in (int, float) or not 0 <= pred[k] <= 1
                for k in ("g", "topk")) or type(pred.get("raw_bio")) is not bool):
            raise ValueError(f"{uid}: invalid probability or BIO flag")
        text = row["response"]
        gold = _bounds(row["labels"], text, uid)
        spans = _bounds(pred.get("bio_spans"), text, uid)
        if spans and not pred["raw_bio"]:
            raise ValueError(f"{uid}: spans from all-O tags")

        gate, topk = pred["g"] >= .5, pred["topk"] >= .5
        final = gate and topk and bool(spans)
        c = counts[name]
        c["n"] += 1
        c["positives"] += bool(gold)
        c["all_o_all"] += not pred["raw_bio"]
        for key, active in (("gate", gate), ("topk", topk), ("response", final)):
            c[key] += active
            c[key, "tp"] += active and bool(gold)
        if gold:
            c["all_o"] += not pred["raw_bio"]
            c["empty_bio"] += not spans
            c["hit"] += final and any(text[max(a, i):min(b, j)].strip()
                                      for a, b in gold for i, j in spans)

    return dict(micro=_metrics(sum(counts.values(), Counter())),
                benchmark=_metrics(sum((counts[s] for s in BENCHMARK), Counter())),
                datasets={name: _metrics(c) for name, c in counts.items()})
