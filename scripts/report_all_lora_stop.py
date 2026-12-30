"""Recount dev misses and compare two LoRA runs from saved outputs, without GPU access."""
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def predictions(folder, rows):
    stamp = None
    data = []
    for i in range(0, len(rows), 128):
        chunk = read(folder / "dev" / f"{i:05}.json")
        if stamp is None:
            stamp = chunk["stamp"]
        if stamp != chunk["stamp"] or stamp["step"] != int(folder.name):
            raise ValueError("Mixed checkpoints in dev predictions")
        data.extend(chunk["preds"])
    if [p["id"] for p in data] != [r["id"] for r in rows]:
        raise ValueError("Invalid prediction order")
    return data


def decisions(rows, preds):
    result = []
    for row, p in zip(rows, preds, strict=True):
        text = row["response"]
        spans = p["bio_spans"]
        gold = row["labels"]
        hit = any(text[max(a["start"],b["start"]):min(a["end"],b["end"])].strip()
                  for a in spans for b in gold)
        score = min(p["g"], p["topk"])
        if not p["raw_bio"]:
            miss = "all_o"
        elif not spans:
            miss = "cleanup"
        elif score < .5:
            miss = "filtered"
        elif not hit:
            miss = "wrong_area"
        else:
            miss = "hit"
        # If min_len makes any highlight impossible, use the whole short
        # response only when the two original response filters agree.
        short = 0 < len(text.strip()) <= 2
        fallback = short and score >= .5 and not spans
        result.append(dict(source=row["dataset"], positive=bool(gold), hit=hit, spans=bool(spans),
                           score=score, miss=miss, fallback=fallback,
                           fallback_hit=fallback and any(text[a["start"]:a["end"]].strip() for a in gold)))
    return result


def summarize(rows, budget=None):
    threshold = .5
    if budget is not None:
        negatives = sorted((r["score"] for r in rows if not r["positive"] and r["spans"]), reverse=True)
        threshold = negatives[budget] if len(negatives)>budget else -1.
    counts = Counter()
    for r in rows:
        flagged = r["spans"] and (r["score"] >= threshold if budget is None else r["score"] > threshold)
        if r["positive"]:
            counts["n_pos"] += 1
            counts["tp"] += flagged
            counts["hits"] += flagged and r["hit"]
            counts["possible_hits"] += r["hit"]
            counts["fallback_hit"] += r["fallback_hit"]
            counts["fallback_tp"] += r["fallback"]
            if budget is None:
                counts[r["miss"]] += 1
                if not r["spans"] and r["score"] >= .5:
                    counts["passed_but_empty"] += 1
                if r["miss"] == "filtered" and r["hit"]:
                    counts["hidden_hits"] += 1
        else:
            counts["n_neg"] += 1
            counts["fp"] += flagged
            counts["fallback_fp"] += r["fallback"]
    if budget is None:
        assert sum(counts[m] for m in ("all_o","cleanup","filtered","wrong_area","hit")) == counts["n_pos"]
        assert counts["hit"] == counts["hits"]
    return dict(counts, threshold=threshold)


def compare(root):
    original = root / "runs/mixed-epochs-02-04/train"
    current = root / "runs/ragtruth-mixed-r32-01"
    rows = read(root / "data/mix-tokens01/dev.json")
    assert len(rows) == len({r["id"] for r in rows}) == 2129
    result = dict(stop=read(current/"pause.json"), qa=[], mixed={})
    for line in (current/"qa/history.jsonl").read_text().splitlines():
        r = json.loads(line)
        result["qa"].append(dict(epoch=r["epoch"], iou=r["tune"]["iou"], hits=r["tune"]["dirty_hits"],
                                 empty=r["tune"]["empty_rate"], thresholds=r["thresholds"]))
    for label, run, steps in [("r16",original,[1262,1514,2018]),
                              ("r32",current/"train",result["stop"]["dev_steps"])]:
        history = {h["step"]:h for h in read(run/"history.json")}
        for step in steps:
            h = history[step]
            data = decisions(rows, predictions(run/"eval"/str(step),rows))
            standard = summarize(data)
            micro = h["curve"]["dev"]["micro"]
            assert standard["tp"] == micro["response"]["tp"] and standard["fp"] == micro["response"]["fp"]
            assert standard["hits"] == micro["hit"] and standard.get("cleanup",0)+standard.get("all_o",0)==micro["empty_bio"]
            assert standard["n_pos"] == 613 and standard["n_neg"] == 1516
            record = dict(standard=standard, localization_f1=h["dev"]["macro_localization_f1"],
                          response_f1=micro["response"]["f1"])
            if "train" in h["curve"]:
                record["train"]=h["curve"]["train"]["micro"]["response"]
            record["by_source"]={name:summarize([r for r in data if r["source"]==name])
                                 for name in sorted({r["source"] for r in data})}
            record["fp_budgets"]={str(n):summarize(data,n) for n in (75,78,104)}
            result["mixed"][f"{label}_{step}"] = record
    return result


def short_answer_test(root):
    """Replay only the short-answer rule on the archived first-epoch English test."""
    data = root / ".scratch/transfer_data"
    outputs = root / ".scratch/rag-mix-eval/mixed"
    run = read(root / "output/analysis/rag-datasets/mixed-test/run.json")
    assert run["spec"]["step"] == 1009 and run["spec"]["cleanup"]["min_len"] == 3
    assert run["spec"]["thresholds"] == dict(g_thr=.5, tau=.5)
    def verified(path, sha):
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != sha:
            raise ValueError(f"Unmatched file {path}")
        return [json.loads(line) for line in blob.splitlines()]

    totals, by_source = Counter(), {}
    for name in ("techqa","cuad","trivia"):
        rows = verified(data / (name+".jsonl"), read(data/"manifest.json")["datasets"][name]["sha256"])
        preds = verified(outputs/name/"predictions.jsonl", run["completed"][name]["sha256"])
        counts = Counter()
        for r, p in zip(rows, preds, strict=True):
            assert r["id"] == p["id"]
            text = r["response"]
            short = 0 < len(text.strip()) <= 2
            added = short and not p["labels"] and min(p["g"], p["topk"]) >= .5
            counts["short"] += short
            counts["positive"] += bool(r["labels"])
            counts["n"] += 1
            for case in ("original","fallback"):
                spans = p["labels"]
                if added and case == "fallback":
                    spans = [dict(start=0,end=len(text))]
                counts[case+"_tp"] += bool(spans) and bool(r["labels"])
                counts[case+"_fp"] += bool(spans) and not r["labels"]
                counts[case+"_hits"] += any(text[max(a["start"],b["start"]):min(a["end"],b["end"])].strip()
                                            for a in spans for b in r["labels"])
        by_source[name] = counts
        totals.update(counts)
    return dict(checkpoint=run["spec"]["checkpoint"],step=1009,overall=totals,by_source=by_source)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-answer-test", action="store_true")
    args = parser.parse_args()
    result = (short_answer_test if args.short_answer_test else compare)(Path.cwd())
    print(json.dumps(result, indent=2, allow_nan=False))
