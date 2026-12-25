"""SHROOM-Visions BIO decoding, threshold selection and official per-answer metrics.

The temporary types are used by the merge rule before the external MLP relabels
spans. For saved camera-ready dumps, `targ` contains only the winning type at
each character, so the authors' offline sweeps use one-hot votes instead.
Reference: sckwokyboom/Vision-Hallucination-Detector @ 3ac76c3 (THIRD_PARTY.md).
"""

import unicodedata

import numpy as np


CATS = ["invention", "mischaracterization", "OCR", "miscounting", "other"]
RAG_CATS = ("contradiction", "unsupported")
TAUS = (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
G_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def topk_confidence(p) -> float:
    """Mean of the highest 5% of character scores, at least three if available."""
    if not len(p):
        return 0.0
    k = max(3, len(p) // 20)
    return float(np.sort(np.asarray(p, dtype=float))[-k:].mean())


def _trim(c):
    return c.isspace() or unicodedata.category(c)[0] in "PZ"


def decode(raw: dict, text: str, *, tau=0.0, g_thr=0.5, min_len=3, merge_gap=2,
           postprocess=True, categories=CATS) -> list[dict]:
    """Return half-open character spans. Both thresholds gate the entire answer."""
    offline = "types" not in raw and "targ" in raw
    # Live decoder outputs are float32. JSON dumps were rounded and reloaded as doubles.
    p = np.asarray(raw["p"], dtype=float if offline else np.float32)
    tags = np.asarray(raw["bio"])
    g = float(raw["g"])
    if p.ndim != 1 or tags.shape != p.shape or not np.isin(tags, [0, 1, 2]).all():
        raise ValueError(f"{raw.get('id')}: expected one BIO tag (0, 1 or 2) per score")
    if not np.isfinite(g) or not np.isfinite(p).all():
        raise ValueError(f"{raw.get('id')}: nonfinite model output")
    if not len(p) or g < g_thr or (tau > 0 and topk_confidence(p) < tau):
        return []
    if offline:
        votes = np.asarray(raw["targ"], dtype=int)
        if votes.shape != p.shape or np.any((votes < 0) | (votes >= len(categories))):
            raise ValueError(f"{raw.get('id')}: invalid provisional type IDs")
        types = np.eye(len(categories))[votes]
    else:
        types = np.asarray(raw["types"], dtype=np.float32)
    if types.shape != (len(p), len(categories)) or not np.isfinite(types).all():
        raise ValueError(f"{raw.get('id')}: expected {len(categories)} finite type scores per character")

    spans = []
    i = 0
    while i < len(tags):
        if tags[i] == 0:
            i += 1
            continue
        # A B always starts a new span, as does an orphan I after O.
        a = i
        i += 1
        while i < len(tags) and tags[i] == 2:
            i += 1
        prob = float(p[a:i].mean())
        label = categories[int(types[a:i].mean(axis=0).argmax())]
        b = min(i, len(text))
        if postprocess:
            # Trimming changes the boundaries but retains the original mean score.
            while a < b and _trim(text[a]):
                a += 1
            while b > a and _trim(text[b - 1]):
                b -= 1
            if b - a < min_len:
                continue
        if b <= a:
            continue
        if (postprocess and spans and spans[-1]["label"] == label
                and a - spans[-1]["end"] <= merge_gap):
            prev = spans[-1]
            left = prev["end"] - prev["start"]
            right = b - a
            prev["prob"] = (left * prev["prob"] + right * prob) / (left + right)
            prev["end"] = b
        else:
            spans.append({"start": a, "end": b, "prob": prob, "label": label})
    return spans


def _pairs(items, rows):
    if not items:
        raise ValueError("An evaluation split must contain at least one answer")
    by_id = {row["id"]: row for row in rows}
    expected = {item["id"] for item in items}
    if len(by_id) != len(rows) or len(expected) != len(items):
        raise ValueError("Duplicate IDs in references or predictions")
    if expected != by_id.keys():
        raise ValueError(f"Unmatched IDs: {len(expected - by_id.keys())} missing, "
                         f"{len(by_id.keys() - expected)} extra")
    for item in items:
        yield item, by_id[item["id"]]


def _mask(spans, n):
    covered = np.zeros(n, dtype=bool)
    for span in spans:
        start, end = span["start"], span["end"]
        if not 0 <= start < end <= n:
            raise ValueError(f"Invalid span [{start}, {end}) for {n} characters")
        covered[start:end] = True
    return covered


def _iou(gold, pred):
    union = np.count_nonzero(gold | pred)
    return float(np.count_nonzero(gold & pred) / union) if union else 1.0


def tune_thresholds(items: list[dict], raws: list[dict]) -> dict:
    """Maximize pre-cleanup IoU on tune. Break ties by lower g_thr then lower tau."""
    # Before trimming, the union of all BIO spans is exactly the non-O mask.
    # Each threshold pair can only choose between that mask and the empty mask.
    rows = []
    for item, raw in _pairs(items, raws):
        gold = _mask(item["labels"], len(item["response"]))
        tags = np.asarray(raw["bio"])
        if tags.shape != (len(raw["p"]),) or not np.isin(tags, [0, 1, 2]).all():
            raise ValueError(f"{item['id']}: invalid BIO sequence")
        pred = np.zeros_like(gold)
        pred[:len(tags)] = tags[:len(gold)] != 0
        rows.append((raw["g"], topk_confidence(raw["p"]), _iou(gold, pred), not gold.any()))
    g, local, opened, closed = np.asarray(rows, dtype=float).T
    if not np.isfinite(g).all() or not np.isfinite(local).all():
        raise ValueError("Nonfinite gate or local confidence during threshold search")
    passes = ((g >= np.asarray(G_GRID)[:, None, None])
              & (local >= np.asarray(TAUS)[None, :, None]))
    means = np.where(passes, opened, closed).mean(axis=-1)
    i, j = np.unravel_index(means.argmax(), means.shape)
    return {"tau": TAUS[j], "g_thr": G_GRID[i], "iou": float(means[i, j])}


def _ranks(values):
    # Average ranks for ties, already centered at the mean rank.
    _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + len(values)) / 2)[indices]


def _correlation(gold, pred, n, category=None):
    a = np.zeros(n)
    b = np.zeros(n)
    for span in gold:
        if category is None or category == span["label"]:
            a[span["start"]:span["end"]] += span.get("prob", 1.0)
    for span in pred:
        if category is None or category == span["label"]:
            b[span["start"]:span["end"]] = span["prob"]

    # The official scorer tests for constant series at eight decimal places,
    # then ranks unrounded scores. Gold overlaps add and predicted overlaps overwrite.
    if not n:
        return 1.0
    a_const = round(float(a.min()), 8) == round(float(a.max()), 8)
    b_const = round(float(b.min()), 8) == round(float(b.max()), 8)
    if a_const or b_const:
        return float(a_const and b_const
                     and bool(round(float(a[0]), 8)) == bool(round(float(b[0]), 8)))
    x, y = _ranks(a), _ranks(b)
    return float((x @ y) / np.sqrt((x @ x) * (y @ y)))


def score(items: list[dict], predictions: list[dict]) -> dict:
    """Mean per-answer metrics. A correct empty answer receives 1 for all three."""
    ious, cors, typed, dirty = [], [], [], []
    clean_hits = nonempty = overlaps = 0
    for item, prediction in _pairs(items, predictions):
        n = len(item["response"])
        gold, pred = item["labels"], prediction["labels"]
        iou = _iou(_mask(gold, n), _mask(pred, n))
        ious.append(iou)
        nonempty += bool(pred)
        if gold:
            dirty.append(iou)
            overlaps += iou > 0
        else:
            clean_hits += not pred
        cors.append(_correlation(gold, pred, n))
        categories = sorted({s["label"] for s in gold + pred})
        if categories:
            total = sum(_correlation(gold, pred, n, c) for c in categories)
            typed.append(total / len(categories))
        else:
            typed.append(1.0)

    n = len(items)
    clean = n - len(dirty)
    return {
        "n": n, "n_clean": clean, "n_dirty": len(dirty),
        "iou": float(np.mean(ious)), "cor": float(np.mean(cors)),
        "cor_lbl": float(np.mean(typed)), "floor": clean / n,
        "dirty_iou": float(np.mean(dirty)) if dirty else 0.0,
        "clean_ok": clean_hits / clean if clean else 1.0,
        "false_alarms": clean - clean_hits, "dirty_hits": overlaps,
        "empty_rate": (n - nonempty) / n,
    }
