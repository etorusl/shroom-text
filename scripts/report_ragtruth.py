"""Recompute RAGTruth predictions, summarize errors and bootstrap by source."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shroom.rag_data import load_rag
from shroom.rag_metrics import rag_scores, type_scores
from shroom.scoring import RAG_CATS, _pairs, _trim, decode, score, topk_confidence, tune_thresholds


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def paired(items, path):
    return [pred for _, pred in _pairs(items, read_rows(path))]


def rank_metrics(targets, values):
    """AUROC and average precision at distinct thresholds, with equal scores grouped."""
    y = np.asarray(targets, dtype=bool)
    z = np.asarray(values, dtype=float)
    if y.shape != z.shape or not np.isfinite(z).all() or not (y.any() and (~y).any()):
        raise ValueError("Ranking needs finite scores and both classes")
    order = np.argsort(-z)
    change = np.r_[np.diff(z[order]) != 0, True]
    tp = y[order].cumsum()[change]
    n = np.arange(1, len(z)+1)[change]
    fpr = np.r_[0, (n-tp) / (~y).sum()]
    tpr = np.r_[0, tp / y.sum()]
    return {"auroc": float(np.trapezoid(tpr, fpr)),
            "average_precision": float(np.sum(np.diff(tpr) * (tp/n))),
            "positive_rate": float(y.mean())}


def describe_ranking(items, raw):
    y = [bool(r["labels"]) for r in items]
    return {"gate": rank_metrics(y, [r["g"] for r in raw]),
            "topk": rank_metrics(y, [topk_confidence(r["p"]) for r in raw])}


def verify_checkpoint(run, data, history, chosen):
    from shroom.train import load
    ck = load(run / "best.pt")
    recipe = ck["recipe"]
    if ck["metrics"] != chosen or ck["epoch"] != chosen["epoch"]:
        raise ValueError("Selected epoch and checkpoint differ")
    if recipe["task"] != "rag" or recipe["single"] or recipe["frozen"] or ck["classifier"] is None:
        raise ValueError("Expected the two-class RAGTruth Echo run with LoRA")
    if ck["classifier"]["4.bias"].shape != (2,) or ck["locator"]["types.bias"].shape != (2,):
        raise ValueError("Expected two outputs for both heads")
    dev = load_rag(data, "dev")
    train = load_rag(data, "train")
    digest = hashlib.sha256(json.dumps([train, dev], sort_keys=True).encode()).hexdigest()
    if digest != ck["data_hash"]:
        raise ValueError("Training data do not match the checkpoint")
    raw = paired(dev, run / "best_tune.raw.jsonl")
    tuned = tune_thresholds(dev, raw)
    np.testing.assert_allclose(tuned.pop("iou"), chosen["tune"]["iou"], rtol=0, atol=1e-10)
    if not tuned == ck["thresholds"] == chosen["thresholds"]:
        raise ValueError("Replayed dev threshold selection differs from the checkpoint")
    return dict(model=recipe["model"], revision=recipe["revision"], seed=recipe["seed"],
                data_hash=digest, dev_thresholds=tuned, mlp_validation=ck["type_report"],
                dev_ranking=describe_ranking(dev, raw),
                seconds=sum(h["seconds"] for h in history))


def compare_stages(items, rows, raws, results):
    """Re-decode the frozen test outputs. Exclude provisional types from scoring."""
    opts = results["postprocessing"]
    gates = results["thresholds"]
    stages = {"before_cleanup": [], "without_gates": [], "without_gates_or_cleanup": []}
    flow = Counter()
    failed_trim = too_short = total = 0
    for item, row, raw in zip(items, rows, raws, strict=True):
        text = item["response"]
        if not (item["id"] == row["id"] == raw["id"]) or len(text) != len(raw["p"]):
            raise ValueError("Mismatch between test rows and raw outputs")

        def replay(**kw):
            return decode(raw, text, categories=RAG_CATS, **opts, **kw)

        final = replay(**gates)
        for a,b in zip(final, row["labels"], strict=True):
            if (a["start"],a["end"]) != (b["start"],b["end"]):
                raise ValueError("Decoded span boundaries do not match saved outputs")
            np.testing.assert_allclose(a["prob"], b["prob"], atol=1e-6, rtol=1e-5)
        stages["before_cleanup"].append(dict(id=item["id"], labels=replay(**gates, postprocess=False)))
        stages["without_gates"].append(dict(id=item["id"], labels=replay(g_thr=0)))
        stages["without_gates_or_cleanup"].append(dict(id=item["id"], labels=replay(g_thr=0, postprocess=False)))
        for start,end in {(s["start"],s["end"]) for s in item["labels"]}:
            total += 1
            if _trim(text[start]) or _trim(text[end-1]):
                failed_trim += 1
            elif end-start < opts["min_len"]:
                too_short += 1
        if not item["labels"]:
            continue
        passed = raw["g"] >= gates["g_thr"] and topk_confidence(raw["p"]) >= gates["tau"]
        if not any(raw["bio"]):
            flow["no_bio"] += 1
        elif not passed:
            flow["blocked_with_bio"] += 1
        elif not final:
            flow["removed_by_cleanup"] += 1
        elif (mask(final,len(text)) & mask(item["labels"],len(text))).any():
            flow["overlap"] += 1
        else:
            flow["disjoint"] += 1
    reports = {}
    for name,preds in stages.items():
        scores = rag_scores(items,preds)
        reports[name] = {k:scores[k] for k in ("response","char","exact_span")}
        loc = score(items,preds)
        for k,expected in results[name].items():
            np.testing.assert_allclose(loc[k], expected, atol=1e-10, rtol=0)
    return dict(untyped=reports, positive_outcomes=dict(flow), ranking=describe_ranking(items, raws),
                gold_boundaries=dict(total=total,trimmed_edge=failed_trim,short_only=too_short,
                                     exact_recall_ceiling=(total-failed_trim-too_short)/total))


def mask(spans, n):
    values = np.zeros(n, dtype=bool)
    for s in spans:
        values[s["start"]:s["end"]] = True
    return values


def per_source(items, rows):
    # All responses sharing a prompt are kept together in each resample.
    units = defaultdict(lambda: np.zeros(10, dtype=float))
    for item, row in zip(items, rows, strict=True):
        assert item["id"] == row["id"]
        n = len(item["response"])
        a, b = mask(item["labels"], n), mask(row["labels"], n)
        x, y = bool(a.any()), bool(b.any())
        inter, union = (a & b).sum(), (a | b).sum()
        iou = inter / union if union else 1.0
        units[item["meta"]["source_id"]] += (
            1, iou, int(not x), x and y, y, x, inter, b.sum(), a.sum(), iou if x else 0)
    return np.stack(list(units.values()))


def summary(units, draws=5000):
    def metrics(x):
        n, iou, clean, matched, p, a, inter, p_chars, a_chars, dirty_iou = x.T
        return dict(iou=iou/n, delta_vs_empty=(iou-clean)/n,
                    response_f1=2*matched/np.maximum(p+a, 1),
                    char_f1=2*inter/np.maximum(p_chars+a_chars, 1),
                    dirty_iou=dirty_iou/np.maximum(a, 1))
    rng = np.random.default_rng(13)
    point = metrics(units.sum(0))
    indices = rng.integers(len(units), size=(draws, len(units)))
    runs = metrics(units[indices].sum(axis=1))
    return {k: {"value": float(v), "interval95": np.quantile(runs[k],[0.025,0.975]).tolist()}
            for k,v in point.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ragtruth-qa"))
    parser.add_argument("--run", type=Path, default=Path("runs/ragtruth-echo"))
    args = parser.parse_args()
    items = load_rag(args.data, "test")
    src = args.run / "test"
    rows = paired(items, src / "predictions.jsonl")
    obtained = json.loads((src / "metrics.json").read_text())
    if (obtained["condition"] != "correct" or obtained["types"] != "mlp" or
            obtained["postprocessing"] != {"min_len":3,"merge_gap":2}):
        raise ValueError("Unexpected evaluation protocol")
    complete = score(items, rows)
    rag = rag_scores(items, rows)
    for name in complete:
        np.testing.assert_allclose(complete[name], obtained["final"][name], rtol=0, atol=1e-10)
    if rag != obtained["rag"]:
        raise ValueError("RAG metrics differ from saved metrics")
    units = per_source(items, rows)
    intervals = summary(units)
    for k, v in (("iou", complete["iou"]), ("dirty_iou", complete["dirty_iou"]),
                 ("response_f1", rag["response"]["f1"]), ("char_f1", rag["char"]["f1"])):
        np.testing.assert_allclose(intervals[k]["value"], v, rtol=0, atol=1e-10)
    history = read_rows(args.run / "history.jsonl")
    if len(history) != 5 or any(h["epoch"] != i for i,h in enumerate(history,1)):
        raise ValueError("Expected five completed epochs")
    chosen = max(history, key=lambda x:x["tune"]["iou"])
    if chosen["thresholds"] != obtained["thresholds"]:
        raise ValueError("Unexpected thresholds in test results")
    checkpoint = verify_checkpoint(args.run, args.data, history, chosen)
    diagnostics = compare_stages(items, rows, paired(items, src / "raw.jsonl"), obtained)
    gold = [s["label"] for item in items for s in item["labels"]]
    constant = type_scores(gold, ["unsupported"] * len(gold))
    for label in RAG_CATS:
        if obtained["types_on_gold_spans"]["per_class"][label]["support"] != gold.count(label):
            raise ValueError("Gold type counts do not match MLP diagnostic")
    models = {}
    for model in sorted({i["meta"]["model"] for i in items}):
        idx = [j for j,i in enumerate(items) if i["meta"]["model"]==model]
        sub = [items[j] for j in idx]
        preds = [rows[j] for j in idx]
        models[model] = {"location":score(sub,preds),"detection":rag_scores(sub,preds)}
    report = dict(sources=len(units), test_rows=len(rows), best_epoch=chosen["epoch"],
                  bootstrap_draws=5000, bootstrap_group="source_id", bootstrap_seed=13,
                  metrics=intervals, by_generator=models, checkpoint=checkpoint,
                  constant_unsupported_on_gold=constant, **diagnostics)
    (src / "audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "by_generator"},indent=2))


if __name__ == "__main__":
    main()
