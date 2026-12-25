"""Rebuild the published RAGTruth QA examples and offline viewer on CPU.

First run scripts/prepare_ragtruth_qa.py. This script uses the frozen run's
published predictions and per-character outputs. It never replaces existing files.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_ragtruth import paired
from shroom.evaluation import context_control, examples
from shroom.rag_data import load_rag

# SHA-256 of the original UTF-8 / LF exports. Context shuffling used seed 13.
EXPORTS = {
    "test": "cfaa83d469a8542de1edf3e53d84dde651133894fe0d212ca6cb7636e7fd07dc",
    "dev-context-13/correct": "2ecc305bd93c793265d115d6f8547931974f8bd57c488f42fd05ec4c22e15034",
    "dev-context-13/shuffled": "778082d404315681a64e8f014ce9ff3db0a33a401ce4448e4f8a897321f1eaf8",
}


def viewer(items, records):
    template = (ROOT / "scripts/templates/ragtruth-qa.html").read_text(encoding="utf-8")
    if template.count("__DATA__") != 1:
        raise ValueError("Expected one JSON placeholder in the viewer template")

    def intervals(spans):
        classes = {"contradiction": 1, "unsupported": 2}
        return sorted({(s["start"], s["end"], classes[s["label"]]) for s in spans})

    contexts, models, samples = [], [], []
    for item, row in zip(items, records, strict=True):
        ctx = (row["prompt"], row["context"])
        model = item["meta"]["model"]
        if ctx not in contexts:
            contexts.append(ctx)
        if model not in models:
            models.append(model)
        gold, pred = intervals(row["gold"]), intervals(row["predicted"])
        if gold and pred:
            group = 0 if row["iou"] > 0 else 3
        else:
            group = 1 if gold else 2 if pred else 4
        samples.append([row["id"], contexts.index(ctx), models.index(model), row["response"],
                        gold, pred, round(row["iou"], 5), group])
    samples.sort(key=lambda s: (s[-1], s[0] != "15929", len(s[3]) > 450, int(s[0])))
    payload = dict(samples=samples, contexts=contexts, models=models,
                   groups=Counter(s[-1] for s in samples))
    # Prevent any document text from closing the script element.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__DATA__", data.replace("<", r"\u003c")).encode("utf-8")


def rebuild(data, run):
    files = {}
    for folder, digest in EXPORTS.items():
        path = run / folder
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        split = "test" if folder == "test" else "dev"
        items = context_control(load_rag(data, split), metrics["condition"], 13)
        raw = paired(items, path / "raw.jsonl")
        predictions = paired(items, path / "predictions.jsonl")
        records = list(examples(items, raw, predictions, metrics["thresholds"], no_image=False))
        content = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                          for r in records).encode("utf-8")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"{folder}: rebuilt examples differ from the original experiment")
        files[path / "examples.jsonl"] = content
        if split == "test":
            files[path / "viewer.html"] = viewer(items, records)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/ragtruth-qa")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/ragtruth-echo")
    args = parser.parse_args()
    files = rebuild(args.data, args.run)
    # Check all inputs and destinations before creating any of the four files.
    for path, content in files.items():
        if path.is_symlink() or (path.exists() and path.read_bytes() != content):
            raise FileExistsError(f"Refusing to overwrite {path}")
    for path, content in files.items():
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(content)
        print(hashlib.sha256(content).hexdigest(), path)


if __name__ == "__main__":
    main()
