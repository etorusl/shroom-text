"""Paired dev diagnostics. References are valid only for the original documents."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shroom.evaluation import context_control, predictions
from shroom.rag_data import load_rag
from shroom.rag_metrics import rag_scores
from shroom.scoring import score
from shroom.train import load
from scripts.report_ragtruth import paired, mask, describe_ranking


def read_condition(path, mode, items, ck):
    folder = path / mode
    expected = context_control(items, mode, ck["recipe"]["seed"])
    metrics = json.loads((folder/"metrics.json").read_text())
    rows = paired(items, folder/"predictions.jsonl")
    raws = paired(items, folder/"raw.jsonl")
    examples = paired(items, folder/"examples.jsonl")
    if (metrics["condition"] != mode or metrics["thresholds"] != ck["thresholds"]
            or metrics["postprocessing"] != {"min_len": 3, "merge_gap": 2}
            or metrics["types"] != "mlp" or metrics["rag"] != rag_scores(items, rows)):
        raise ValueError(f"{mode}: wrong evaluation or mismatched scores")
    actual = score(items, rows)
    for k,v in actual.items():
        np.testing.assert_allclose(v, metrics["final"][k], atol=1e-10, rtol=0)
    replayed = predictions(items, raws, **ck["thresholds"])
    def intervals(spans):
        return [(s["start"],s["end"]) for s in spans]

    for item, ex, raw, row, replay in zip(expected, examples, raws, rows, replayed, strict=True):
        if any(ex[k] != item[k] for k in ("id", "prompt", "response", "context")):
            raise ValueError(f"Incorrect inputs for {item['id']}")
        if ex["g"] != raw["g"] or ex["gold"] != item["labels"]:
            raise ValueError(f"Incorrect score or original labels for {item['id']}")
        if not intervals(row["labels"]) == intervals(replay["labels"]) == intervals(ex["predicted"]):
            raise ValueError(f"Incorrect decoded spans for {item['id']}")
    return examples, dict(iou=actual["iou"], dirty_iou=actual["dirty_iou"],
                          response_f1=metrics["rag"]["response"]["f1"],
                          char_f1=metrics["rag"]["char"]["f1"],
                          typed_char_f1=metrics["rag"]["typed_char"]["micro"]["f1"],
                          ranking=describe_ranking(items, raws)["gate"])


def compare(items, before, after):
    sources = {i["context"]: i["meta"]["source_id"] for i in items}
    pairs = []
    assignment = {}
    for item, a, b in zip(items, before, after, strict=True):
        source = sources[a["context"]]
        other = sources[b["context"]]
        if source == other or assignment.setdefault(source, other) != other:
            raise ValueError("Expected a different, consistent context for each source")
        left, right = a["predicted"], b["predicted"]
        n = len(item["response"])
        x, y = mask(left, n), mask(right, n)
        pairs.append(dict(id=item["id"], source_id=source, swapped_source_id=other,
                          originally_positive=bool(item["labels"]), gate=a["g"], swapped_gate=b["g"],
                          flagged=bool(left), swapped_flagged=bool(right),
                          changed_mask=bool(np.any(x != y)), coverage=float(x.mean()),
                          swapped_coverage=float(y.mean())))
    if len(set(assignment.values())) != len(assignment):
        raise ValueError("Not a permutation of the sources")
    return pairs


def summarize(rows, threshold):
    def col(k):
        return np.array([r[k] for r in rows])
    g, h = col("gate"), col("swapped_gate")
    x, y = col("flagged"), col("swapped_flagged")
    c, d = col("coverage"), col("swapped_coverage")
    sources, groups = np.unique(col("source_id"), return_inverse=True)
    by_source = np.column_stack([np.bincount(groups, weights=w) for w in
                                  (np.ones(len(rows)), h-g, y.astype(int)-x, d-c)])
    # Resample original questions together. The swapped assignment is fixed.
    rng = np.random.default_rng(13)
    draws = rng.integers(len(sources), size=(5000, len(sources)))
    totals = by_source[draws].sum(1)
    intervals = np.quantile(totals[:,1:]/totals[:,:1], [.025, .975], axis=0).T.tolist()
    return dict(n=len(rows), sources=len(sources),
                gate_mean=[float(g.mean()),float(h.mean())],
                gate_median=[float(np.median(g)),float(np.median(h))],
                gate_increased=int(sum(h>g)), gate_decreased=int(sum(h<g)),
                mean_gate_shift=float((h-g).mean()), mean_abs_gate_shift=float(abs(h-g).mean()),
                sources_with_mean_gate_increase=int(sum(by_source[:,1]>0)),
                gate_pass=[int(sum(g>=threshold)),int(sum(h>=threshold))],
                flagged=[int(x.sum()),int(y.sum())],
                flips_0_to_1=int(sum(~x & y)), flips_1_to_0=int(sum(x & ~y)),
                changed_mask=int(col("changed_mask").sum()),
                mean_char_coverage=[float(c.mean()),float(d.mean())],
                paired_delta_interval95=dict(zip(("gate","flagged_rate","coverage"),intervals)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data/ragtruth-qa"))
    parser.add_argument("--run",type=Path,default=Path("runs/ragtruth-echo"))
    args = parser.parse_args()
    items = load_rag(args.data,"dev")
    ck = load(args.run/"best.pt")
    seed = ck["recipe"]["seed"]
    path = args.run/f"dev-context-{seed}"
    a, correct = read_condition(path,"correct",items,ck)
    b, shuffled = read_condition(path,"shuffled",items,ck)
    pairs = compare(items,a,b)
    original = paired(items,args.run/"best_tune.raw.jsonl")
    gap = max(abs(x["g"]-y["g"]) for x,y in zip(original,a,strict=True))
    report = dict(split="dev", seed=seed, epoch=ck["epoch"], thresholds=ck["thresholds"],
                  original_gate_max_abs_diff_vs_training=gap,
                  note="All metrics against original labels. After shuffling they measure agreement with the old labels, not accuracy on the new inputs.",
                  bootstrap="Paired by source_id; 5000 draws conditional on the fixed permutation; seed 13.",
                  original_labels={"correct":correct,"shuffled":shuffled})
    for key, subset in (("all",pairs),("originally_clean",[r for r in pairs if not r["originally_positive"]]),
                        ("originally_positive",[r for r in pairs if r["originally_positive"]])):
        report[key] = summarize(subset,ck["thresholds"]["g_thr"])
    (path/"pairs.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in pairs))
    (path/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
