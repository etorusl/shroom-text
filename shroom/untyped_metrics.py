"""Response, character and interval scores for untyped hallucination spans."""

import numpy as np

from .rag_metrics import _Counts, _prf
from .scoring import _pairs


def _coverage(row, length):
    """Keep distinct intervals for exact matching and union them for character metrics."""
    spans = row.get("labels")
    if not isinstance(spans, list):
        raise ValueError(f"{row['id']}: expected a labels list")
    mask = np.zeros(length, dtype=bool)
    intervals = set()
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError(f"{row['id']}: expected a span object")
        start, end = span.get("start"), span.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= length:
            raise ValueError(f"{row['id']}: invalid span [{start}, {end}) for {length} characters")
        mask[start:end] = True
        intervals.add((start, end))
    return mask, intervals


def untyped_scores(items: list[dict], rows: list[dict]) -> dict:
    """Pair rows by ID and score half-open offsets into unmodified Python strings.

    Span types and probabilities are ignored. A response-level true positive
    requires nonempty masks on both sides, while a dirty hit requires overlap.
    F1 pools counts across responses. IoU averages per answer, scoring a pair
    of empty masks as 1. The empty-prediction baseline is the clean fraction.
    """
    char, exact = _Counts(), _Counts()
    tp = fp = fn = tn = dirty_hits = 0
    ious, dirty = [], []
    for item, prediction in _pairs(items, rows):
        if not isinstance(item.get("response"), str):
            raise ValueError(f"{item['id']}: expected a response string")
        length = len(item["response"])
        gold, gold_spans = _coverage(item, length)
        pred, pred_spans = _coverage(prediction, length)
        exact.update(gold_spans, pred_spans)
        overlap = int(np.count_nonzero(gold & pred))
        extra = int(np.count_nonzero(pred)) - overlap
        missed = int(np.count_nonzero(gold)) - overlap
        char.tp += overlap
        char.fp += extra
        char.fn += missed
        union = overlap + extra + missed
        iou = overlap / union if union else 1.0
        ious.append(iou)
        if gold_spans:
            tp += bool(pred_spans)
            fn += not pred_spans
            dirty.append(iou)
            dirty_hits += overlap > 0
        else:
            fp += bool(pred_spans)
            tn += not pred_spans

    n = len(items)
    clean = n - len(dirty)
    return {
        "n": n, "n_clean": clean, "n_dirty": len(dirty),
        "response": {**_prf(tp, fp, fn), "tn": tn},
        "char": char.report(), "exact_span": exact.report(),
        "iou": float(np.mean(ious)), "floor": clean / n,
        "dirty_iou": float(np.mean(dirty)) if dirty else 0.0, "dirty_hits": dirty_hits,
    }
