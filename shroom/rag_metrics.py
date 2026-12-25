"""Binary localization and two-class attribution metrics for RAGTruth QA.

All counts are pooled across answers. Precision, recall and F1 default to zero
when their denominator is zero. Macro-F1 always averages both RAGTruth classes.
"""
from dataclasses import dataclass

from .scoring import RAG_CATS, _pairs


def _prf(tp, fp, fn):
    return {
        "tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def _by_class(per_class):
    return {"per_class": per_class,
            "macro_f1": sum(row["f1"] for row in per_class.values()) / len(RAG_CATS)}


def type_scores(gold: list[str], pred: list[str]) -> dict:
    """Evaluate the MLP on aligned gold spans. Confusion rows are gold labels."""
    matrix = {g: dict.fromkeys(RAG_CATS, 0) for g in RAG_CATS}
    for g, p in zip(gold, pred, strict=True):
        if g not in RAG_CATS or p not in RAG_CATS:
            raise ValueError(f"Unknown RAGTruth type in gold={g!r}, prediction={p!r}")
        matrix[g][p] += 1
    per_class = {}
    for label in RAG_CATS:
        tp = matrix[label][label]
        fp = sum(row[label] for row in matrix.values()) - tp
        fn = sum(matrix[label].values()) - tp
        per_class[label] = _prf(tp, fp, fn)
    correct = sum(matrix[label][label] for label in RAG_CATS)
    return {"n": len(gold), "accuracy": correct / len(gold) if gold else 0.0,
            "confusion": matrix, **_by_class(per_class)}


@dataclass
class _Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def update(self, gold: set, pred: set):
        hits = len(gold & pred)
        self.tp += hits
        self.fp += len(pred) - hits
        self.fn += len(gold) - hits

    def report(self):
        return _prf(self.tp, self.fp, self.fn)


def _coverage(spans, length):
    chars = {label: set() for label in RAG_CATS}
    exact = set()
    for span in spans:
        start, end, label = span["start"], span["end"], span["label"]
        if not 0 <= start < end <= length:
            raise ValueError(f"Invalid span [{start}, {end}) for {length} characters")
        if label not in RAG_CATS:
            raise ValueError(f"Unknown RAGTruth type {label!r}")
        chars[label].update(range(start, end))
        exact.add((start, end, label))
    return chars, exact


def rag_scores(items: list[dict], rows: list[dict]) -> dict:
    """Score typed responses paired by ID, using half-open Python character offsets.

    Duplicate spans count once within a response. Overlapping spans are unioned
    independently per class, so a character can be positive for both classes.
    A response-level hit only requires both sides to contain at least one span.
    """
    char, exact, exact_typed = _Counts(), _Counts(), _Counts()
    typed = {label: _Counts() for label in RAG_CATS}
    tp = fp = fn = tn = 0
    for item, prediction in _pairs(items, rows):
        length = len(item["response"])
        gold, gold_spans = _coverage(item["labels"], length)
        pred, pred_spans = _coverage(prediction["labels"], length)
        if gold_spans:
            tp += bool(pred_spans)
            fn += not pred_spans
        else:
            fp += bool(pred_spans)
            tn += not pred_spans
        char.update(set.union(*gold.values()), set.union(*pred.values()))
        for label in RAG_CATS:
            typed[label].update(gold[label], pred[label])
        exact.update({(a, b) for a, b, _ in gold_spans}, {(a, b) for a, b, _ in pred_spans})
        exact_typed.update(gold_spans, pred_spans)

    per_class = {label: counts.report() for label, counts in typed.items()}
    micro = _prf(sum(c.tp for c in typed.values()), sum(c.fp for c in typed.values()),
                 sum(c.fn for c in typed.values()))
    return {
        "n": len(items),
        "response": {**_prf(tp, fp, fn), "tn": tn},
        "char": char.report(),
        "typed_char": {"micro": micro, **_by_class(per_class)},
        "exact_span": exact.report(),
        "exact_typed_span": exact_typed.report(),
    }
