"""Score a fixed RAGTruth Echo run on one external test set.

Intervals use Python Unicode offsets [start, end). Hits require shared non-space
text. Character coverage counts the full intervals, including whitespace. Type
accuracy is conditional on detection. No threshold is fitted to any test set.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

if __package__:
    from .report_guardian_gate import THRESHOLD, bootstrap, read_unique, scorer
else:
    from report_guardian_gate import THRESHOLD, bootstrap, read_unique, scorer


TYPES = ("contradiction", "unsupported")
BANDS = ("<4096", "4096-8191", "8192-16383", "16384+")


def _index(rows):
    by_id = {}
    for r in rows:
        key = r.get("id")
        if not isinstance(key, str) or not key.strip() or key in by_id:
            raise ValueError(f"Missing or duplicate ID {key!r}")
        by_id[key] = r
    return by_id


def _spans(labels, text, gold):
    spans = set()
    for r in labels:
        a, b, label = r["start"], r["end"], r.get("label")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError("Invalid answer span")
        if label not in TYPES and not (gold and label is None):
            raise ValueError(f"Invalid span type {label!r}")
        if gold and "text" in r and r["text"] != text[a:b]:
            raise ValueError("Gold quote differs from the answer slice")
        spans.add((a, b, label))
    return sorted(spans, key=lambda x: (x[0], x[1], x[2] or ""))


def _coverage(spans):
    return {i for a,b,*_ in spans for i in range(a,b)}


def _measure(row, pred):
    text, m = row["response"], row["meta"]
    y, g, n = m["gold"], pred["g"], pred["context_tokens"]
    if not text.strip() or type(y) is not int or y not in (0, 1) or y != bool(row["labels"]):
        raise ValueError("Invalid answer or inconsistent answer and span labels")
    if type(g) not in (int,float) or not 0 <= g <= 1:
        raise ValueError("Invalid Gate probability")
    if type(n) is not int or n < 1 or type(pred["tokens"]) is not int or pred["tokens"] < 1:
        raise ValueError("Invalid token counts")
    if pred.get("truncated", False):
        raise ValueError("Truncated input cannot be scored as full context")
    if any(not isinstance(m[k], str) or not m[k] for k in ("generator","source","group")):
        raise ValueError("Missing stratification or bootstrap key")
    gold = _spans(row["labels"], text, True)
    found = _spans(pred["labels"], text, False)
    true_chars, pred_chars = _coverage(gold), _coverage(found)
    ink = {i for i,c in enumerate(text) if not c.isspace()}
    overlap = true_chars & pred_chars
    a, b = true_chars & ink, pred_chars & ink
    counts = Counter(chars=len(text), gold_chars=len(true_chars), pred_chars=len(pred_chars),
                     shared_chars=len(overlap), share=len(pred_chars)/len(text))
    units = m["units"]
    if units:
        # A long highlight across multiple sentences predicts all of them.
        prev = 0
        for start,end in units:
            if not 0 <= prev <= start < end <= len(text):
                raise ValueError("Bad sentence offsets")
            prev = end
            gold_unit = not a.isdisjoint(range(start,end))
            pred_unit = not b.isdisjoint(range(start,end))
            counts["gold"] += gold_unit
            counts["pred"] += pred_unit
            counts["hit_gold"] += gold_unit and pred_unit
            counts["hit_pred"] += gold_unit and pred_unit
    else:
        # Deduplicate coordinates; one prediction may hit several gold spans.
        for key, spans, other in (("gold", gold, b), ("pred", found, a)):
            intervals = {(start,end) for start,end,_ in spans}
            counts[key] = len(intervals)
            counts["hit_"+key] = sum(not other.isdisjoint(range(i,j)) for i,j in intervals)
    if y and not counts["gold"]:
        raise ValueError("Gold interval has no non-space text in the scoring units")
    counts["partial"] = bool(units and 0 < counts["gold"] < len(units))
    counts["answer_hit"] = counts["hit_gold"] > 0
    # Vote once per typed reference. Longest non-space intersection wins.
    # Predictions are ordered by offsets for deterministic tie breaking.
    for start,end,kind in gold:
        if kind is None:
            continue
        counts[("support",kind)] += 1
        sizes = [sum(k in ink for k in range(max(start,i), min(end,j))) for i,j,_ in found]
        if sizes and max(sizes):
            predicted = found[sizes.index(max(sizes))][2]
            counts[(kind,predicted)] += 1
    return dict(label=y, g=g, cluster=m["group"], generator=m["generator"],
                source=m["source"], position=m.get("position"), counts=counts,
                pair=(m["group"],row["prompt"],row["context"]),
                context_tokens=BANDS[bisect_right((4096,8192,16384), n)],
                answer_shape=("clean" if not y else "partial" if counts["partial"] else "all")
                if units else "spans", mode="sentence" if units else "span",
                flagged=bool(found))


def _prf(hit_pred, pred, hit_gold, gold):
    p, r = hit_pred/max(1,pred), hit_gold/max(1,gold)
    return dict(predicted=pred, gold=gold, hit_predicted=hit_pred, hit_gold=hit_gold,
                precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.0)


def _response(tp,fp,fn,tn):
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1),
                f1=2*tp/max(2*tp+fp+fn,1), accuracy=(tp+tn)/(tp+fp+fn+tn),
                false_positive_rate=fp/(tn+fp) if tn+fp else None)


def _types(c):
    matrix = {g:{p:c[g,p] for p in TYPES} for g in TYPES}
    support = {k:c["support",k] for k in TYPES}
    if not sum(support.values()):
        return None
    detected = {k:sum(matrix[k].values()) for k in TYPES}
    hits = sum(detected.values())
    correct = sum(matrix[k][k] for k in TYPES)
    recalls = {k:matrix[k][k]/support[k] if support[k] else None for k in TYPES}
    return dict(n=hits, correct=correct, accuracy=correct/hits if hits else None,
                confusion=matrix, gold_by_type=support, detected_by_type=detected,
                end_to_end_recall=recalls)


def _summarize(rows):
    gate = scorer(rows)()
    gate["false_positive_rate"] = gate["fp"]/(gate["fp"]+gate["tn"]) if gate["fp"]+gate["tn"] else None
    cm = Counter((r["label"],r["flagged"]) for r in rows)
    response = _response(cm[1,True], cm[0,True], cm[1,False], cm[0,False])
    c = Counter()
    for r in rows:
        c.update(r["counts"])
    modes = {r["mode"] for r in rows}
    local = _prf(c["hit_pred"],c["pred"],c["hit_gold"],c["gold"])
    local.update(mode=next(iter(modes)) if len(modes)==1 else "mixed",
                 answer_hits=c["answer_hit"], partial_answers=c["partial"])
    char = _prf(c["shared_chars"],c["pred_chars"],c["shared_chars"],c["gold_chars"])
    char.update(total=c["chars"], highlighted_fraction=c["pred_chars"]/c["chars"],
                mean_highlighted_fraction=c["share"]/len(rows))
    return dict(n=len(rows), gate=gate, response=response, localization=local, char=char,
                type_on_hits=_types(c))


def _pairs(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair"]].append(r)
    wins = ties = separated = n = 0
    for group in groups.values():
        if len(group) != 2 or group[0]["label"] == group[1]["label"]:
            continue
        low, high = sorted(group,key=lambda r:r["label"])
        n += 1
        wins += high["g"] > low["g"]
        ties += high["g"] == low["g"]
        separated += low["g"] < THRESHOLD <= high["g"]
    return dict(n=n, wins=wins, ties=ties, losses=n-wins-ties,
                ranking_accuracy=(wins+0.5*ties)/n if n else None,
                both_correct=separated, both_correct_rate=separated/n if n else None)


def report(rows, preds):
    gold, predicted = _index(rows), _index(preds)
    if not gold or gold.keys() != predicted.keys():
        raise ValueError("Empty dataset or unmatched IDs")
    data = [_measure(r,predicted[key]) for key,r in gold.items()]
    out = dict(threshold=THRESHOLD, overall=_summarize(data), bootstrap=bootstrap(data),
               pairs=_pairs(data))
    for k in ("generator", "source", "position", "context_tokens", "answer_shape"):
        groups = defaultdict(list)
        for r in data:
            if r[k] is not None and not (k=="answer_shape" and r[k]=="spans"):
                groups[str(r[k])].append(r)
        if groups:
            order = BANDS if k=="context_tokens" else sorted(groups)
            out["by_"+k] = {key:_summarize(groups[key]) for key in order if key in groups}
    return out


def _flat(group, value, scores):
    row = dict(group=group, value=value, n=scores["n"])
    for k in ("gate", "response", "localization", "char"):
        for key, val in scores[k].items():
            if key != "n":
                row[f"{k}_{key}"] = val
    for k in ("n","correct","accuracy"):
        row["type_on_hits_"+k] = (scores["type_on_hits"] or {}).get(k)
    return row


def save(out: Path, result: dict):
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,
                                              allow_nan=False)+"\n",encoding="utf-8")
    top = _flat("overall","all",result["overall"])
    with (out/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(top))
        writer.writeheader()
        writer.writerow(top)
        for group, subsets in result.items():
            if group.startswith("by_"):
                for value, scores in subsets.items():
                    writer.writerow(_flat(group,value,scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","predictions","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    save(args.out, report(read_unique(args.data).values(),read_unique(args.predictions).values()))
