"""Reproduce the dev decision, replay token outputs and audit paired QA results offline."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_token_qa import compare
from scripts.report_ragtruth import describe_ranking, paired, rank_metrics, read_rows
from scripts.report_token_qa import render
from shroom.rag_data import ensure_disjoint, load_rag
from shroom.token_locator import decode
from shroom.untyped_metrics import untyped_scores


def selection(run):
    result = json.loads((run/"selection.json").read_text())
    history = json.loads((run/"history.json").read_text())
    if history != result["history"] or [h["epoch"] for h in history] != list(range(1,6)):
        raise ValueError("Missing or inconsistent training history")
    for record in history:
        points = json.loads((run/f"dev-{record['epoch']}.json").read_text())
        if [p["threshold"] for p in points] != [i/100 for i in range(1,100)]:
            raise ValueError("Wrong dev grid")
        best = max(points, key=lambda x:x["dev_iou"])
        if any(record[k]!=v for k,v in best.items()):
            raise ValueError("Incorrect threshold for epoch")
    if result != dict(**max(history, key=lambda x:x["dev_iou"]), history=history):
        raise ValueError("Wrong epoch")
    return result


def replay(items, rows, threshold):
    pred, maxima = [], []
    for item, row in zip(items, rows, strict=True):
        if item["id"] != row["id"]:
            raise ValueError("ID mismatch")
        offsets, scores = row["offsets"], row["scores"]
        text = item["response"]
        spans = decode(text, offsets, scores, threshold)
        score = max(p for (a,b),p in zip(offsets,scores,strict=True) if text[a:b].strip())
        if bool(spans) != (score >= threshold):
            raise ValueError("Max score inconsistent with decoded spans")
        pred.append(dict(id=item["id"], labels=spans))
        maxima.append(score)
    return pred, rank_metrics([bool(x["labels"]) for x in items], maxima)


def false_alarm_sizes(items, old, new, tokens, threshold):
    """Measure highlighted characters on clean responses, including overlap only once."""
    counts = {"baseline": [], "token": [], "new_only": []}
    singles = {"token": 0, "new_only": 0}
    for r, a, b, raw in zip(items, old, new, tokens, strict=True):
        if len({v["id"] for v in (r, a, b, raw)}) != 1:
            raise ValueError("ID mismatch")
        if r["labels"]:
            continue
        def length(row):
            return len({k for x in row["labels"] for k in range(x["start"], x["end"])})
        if a["labels"]:
            counts["baseline"].append(length(a))
        if b["labels"]:
            n = sum(p >= threshold and bool(r["response"][i:j].strip())
                    for (i,j), p in zip(raw["offsets"], raw["scores"], strict=True))
            counts["token"].append(length(b))
            singles["token"] += n == 1
            if not a["labels"]:
                counts["new_only"].append(length(b))
                singles["new_only"] += n == 1
    return {k:dict(n=len(v), total_chars=sum(v), median_chars=median(v) if v else None,
                   single_token=singles.get(k)) for k,v in counts.items()}


def audit(run):
    data = Path("data/ragtruth-qa")
    baseline = Path("runs/ragtruth-echo/test")
    manifest = json.loads((run/"manifest.json").read_text())
    files = {Path(p):sha for p,sha in manifest["data"].items()}
    for name,sha in manifest["code"].items():
        folder = "shroom" if name in ("backbone.py","token_locator.py") else "scripts"
        files[Path(folder)/name] = sha
    for path,sha in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Digest mismatch for {path}")
    pick = selection(run)
    test = load_rag(data,"test")
    ensure_disjoint(load_rag(data,"train")+load_rag(data,"dev"),test)
    old = paired(test, baseline/"predictions.jsonl")
    tokens = paired(test,run/"test/tokens.jsonl")
    new, rank = replay(test,tokens,pick["threshold"])
    if new != read_rows(run/"test/predictions.jsonl"):
        raise ValueError("Saved predictions do not match token probabilities")
    report = json.loads((run/"comparison.json").read_text())
    check = compare(test,old,new)
    check["sha256"] = {name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
                       [("test",data/"test.jsonl"), ("baseline",baseline/"predictions.jsonl"),
                        ("token",run/"test/predictions.jsonl")]}
    if report != check or render(check,pick) != (run/"RESULTS.md").read_text():
        raise ValueError("Paired results differ from the saved report")
    for name,pred in (("baseline",old),("token",new)):
        m = untyped_scores(test,pred)
        for k in ("response","char","dirty_hits","n_dirty","n_clean"):
            if m[k] != report[name][k]:
                raise ValueError(f"{name} mismatch in {k}")
        for k in ("iou","dirty_iou"):
            if abs(m[k]-report[name][k]) > 1e-12:
                raise ValueError(f"{name} mismatch in {k}")
    ranks = describe_ranking(test,paired(test,baseline/"raw.jsonl"))
    if ranks != json.loads((baseline/"audit.json").read_text())["ranking"]:
        raise ValueError("Changed baseline ranking")
    sizes = false_alarm_sizes(test, old, new, tokens, pick["threshold"])
    return dict(**ranks, token_max=rank), sizes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    arg = parser.parse_args()
    ranking, sizes = audit(arg.run)
    (arg.run/"ranking.json").write_text(json.dumps(ranking,indent=2)+"\n")
    (arg.run/"false_alarm_sizes.json").write_text(json.dumps(sizes,indent=2)+"\n")
    print("Verified", ranking, sizes)
