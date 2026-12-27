"""Score the English RAG hallucination benchmark v1 with Python's standard library.

    python score.py --verify-v1 --gold test.jsonl --predictions predictions.jsonl [--out metrics.json]

Supply one UTF-8 JSON object per gold ID, in any order. For example,
    {"id":"example:1","labels":[{"start":0,"end":2}],"g":0.8}
    {"id":"example:2","labels":[],"g":0.1}

Offsets are zero-based Unicode code points [start, end) in the exact response.
Use [] for clean answers. Span types are ignored. Optional g is a probability
of hallucination in [0, 1]. Supply it for every answer or omit it throughout.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def _unique(rows, kind):
    seen = set()
    for i, row in enumerate(rows, 1):
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{kind} row {i}: expected a nonempty string ID")
        if key in seen:
            raise ValueError(f"{kind} row {i}: duplicate ID {key!r}")
        seen.add(key)
        yield key, row


def _coverage(row, text, kind):
    spans = row.get("labels")
    if not isinstance(spans, (list, tuple)):
        raise ValueError(f"{row['id']}: expected a {kind} labels array")
    covered = set()
    for i, span in enumerate(spans):
        if not isinstance(span, dict):
            raise ValueError(f"{row['id']}: expected an object in {kind} labels[{i}]")
        a, b = span.get("start"), span.get("end")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError(f"{row['id']}: invalid offsets in {kind} labels[{i}]")
        if kind == "gold" and "text" in span and span["text"] != text[a:b]:
            raise ValueError(f"{row['id']}: gold labels[{i}] text differs from response")
        covered.update(range(a, b))
    return covered


def _counts(row, pred):
    key, text, meta = row["id"], row.get("response"), row.get("meta")
    if not isinstance(text, str) or not text.strip() or not isinstance(meta, dict):
        raise ValueError(f"{key}: missing response or metadata")
    if pred.get("truncated", False) is not False:
        raise ValueError(f"{key}: expected a complete prediction")
    if "g" in pred and (type(pred["g"]) not in (int, float) or not 0 <= pred["g"] <= 1):
        raise ValueError(f"{key}: expected g in [0, 1]")
    gold = _coverage(row, text, "gold")
    marked = _coverage(pred, text, "prediction")
    y = meta.get("gold")
    if type(y) not in (int, bool) or y != bool(gold):
        raise ValueError(f"{key}: meta.gold disagrees with labels")

    units = meta.get("units")
    if not isinstance(units, (list, tuple)) or not units:
        raise ValueError(f"{key}: missing scoring units")
    previous = actual = predicted = hits = 0
    for i, unit in enumerate(units):
        if not isinstance(unit, (list, tuple)) or len(unit) != 2:
            raise ValueError(f"{key}: expected two offsets in meta.units[{i}]")
        a, b = unit
        if (type(a) is not int or type(b) is not int or not previous <= a < b <= len(text)
                or text[previous:a].strip() or not text[a:b].strip()):
            raise ValueError(f"{key}: invalid or incomplete scoring units at index {i}")
        previous = b
        # A sentence can be a hit even if the two spans touch different words.
        ink = {j for j in range(a, b) if not text[j].isspace()}
        relevant = not ink.isdisjoint(gold)
        found = not ink.isdisjoint(marked)
        actual += relevant
        predicted += found
        hits += relevant and found
    if text[previous:].strip() or bool(actual) != bool(y):
        raise ValueError(f"{key}: uncovered response suffix or blank gold")
    return dict(positive=int(y), flagged=int(bool(marked)), tp=int(y and bool(marked)),
                actual=actual, predicted=predicted, hits=hits, answer_hits=int(hits > 0),
                partial=int(0 < actual < len(units)), chars=len(text), gold_chars=len(gold),
                predicted_chars=len(marked), shared_chars=len(gold & marked),
                share=len(marked) / len(text))


def _auroc(items):
    """Compare every positive with all lower-scoring negatives and half the ties."""
    bins = defaultdict(lambda: [0, 0])
    for counts, g in items:
        bins[g][counts["positive"]] += 1
    positives = negatives = wins = 0
    for g in sorted(bins):
        neg, pos = bins[g]
        wins += pos * (negatives + 0.5 * neg)
        positives += pos
        negatives += neg
    return wins / (positives * negatives) if positives and negatives else None


def _metrics(tp, predicted, gold):
    precision = tp / max(predicted, 1)
    recall = tp / max(gold, 1)
    return dict(tp=tp, fp=predicted - tp, fn=gold - tp, predicted=predicted, gold=gold,
                hit_predicted=tp, hit_gold=tp, precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall) if tp else 0.0)


def _summary(items):
    n = len(items)
    c = Counter()
    for counts, _ in items:
        c.update(counts)
    tp = c["tp"]
    fp, fn = c["flagged"] - tp, c["positive"] - tp
    tn = n - tp - fp - fn
    response = dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / max(1, tp + fp),
                    recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                    accuracy=(tp + tn) / n, false_positive_rate=fp / (tn + fp) if tn + fp else None)
    local = _metrics(c["hits"], c["predicted"], c["actual"])
    local.update(mode="sentence", answer_hits=c["answer_hits"], partial_answers=c["partial"])
    char = _metrics(c["shared_chars"], c["predicted_chars"], c["gold_chars"])
    char.update(total=c["chars"], highlighted_fraction=c["predicted_chars"] / c["chars"],
                mean_highlighted_fraction=c["share"] / n)
    gate = dict(auroc=_auroc(items)) if items[0][1] is not None else None
    return dict(n=n, response=response, localization=local, char=char, gate=gate)


def score(rows, predictions):
    """Return micro scores overall and by dataset for two iterables of JSON objects."""
    pending = dict(_unique(predictions, "prediction"))
    n_scores = sum("g" in pred for pred in pending.values())
    if n_scores not in (0, len(pending)):
        raise ValueError("provide g for all predictions or none")
    items = []
    groups = defaultdict(list)
    for key, row in _unique(rows, "gold"):
        dataset, _, suffix = key.partition(":")
        if not dataset.strip() or not suffix.strip():
            raise ValueError(f"{key!r}: expected a dataset-prefixed ID")
        if key not in pending:
            raise ValueError(f"missing prediction for {key!r}")
        pred = pending.pop(key)
        item = (_counts(row, pred), pred.get("g"))
        items.append(item)
        groups[dataset].append(item)
    if pending:
        raise ValueError(f"unexpected prediction ID {next(iter(pending))!r}")
    if not items:
        raise ValueError("empty gold split")
    return dict(overall=_summary(items),
                by_dataset={name: _summary(groups[name]) for name in sorted(groups)})


def _read(path):
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{i}: {error.msg}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--verify-v1", action="store_true",
                        help="require the exact frozen test file specified by the adjacent manifest.json")
    parser.add_argument("--out", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    try:
        if args.verify_v1:
            path = Path(__file__).absolute().with_name("manifest.json")
            spec = json.loads(path.read_text(encoding="utf-8"))
            digest = hashlib.sha256()
            with args.gold.open("rb") as gold:
                for chunk in iter(lambda: gold.read(1 << 20), b""):
                    digest.update(chunk)
            if spec["version"] != "1.0.0" or digest.hexdigest() != spec["files"]["test.jsonl"]:
                raise ValueError("Gold does not match SHROOM Text Benchmark v1.0.0")
        result = score(_read(args.gold), _read(args.predictions))
        report = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
        if args.out:
            args.out.write_text(report + "\n", encoding="utf-8")
        else:
            print(report)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
