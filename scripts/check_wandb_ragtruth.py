"""Cross-check W&B RAGTruth-processed against the pinned source used by prepare_ragtruth_qa."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import pyarrow.parquet as pq

from prepare_ragtruth_qa import TYPES, read_unique

REVISION = "eb4f4b9d1b68eb7092d3e1a61c0cd82d9808737b"
HASHES = {
    "train": "c14ae31ff459c829edc860bda034ee2dbc0a11107b7511195a32bb4ab1ee8000",
    "test": "2fc4fb703ea47ee0d4ab6110b86312f94fdf0bda157bc6ee67c7e61fb90d3bbd",
}


def main():
    root = Path("data/ragtruth-wandb")
    root.mkdir(exist_ok=True, parents=True)
    raw = Path("data/ragtruth-qa/raw")
    answers = read_unique(raw / "response.jsonl", "id")
    sources = read_unique(raw / "source_info.jsonl", "source_id")
    report = {"revision": REVISION, "splits": {}}
    seen = set()
    for split, expected in HASHES.items():
        name = f"{split}-00000-of-00001.parquet"
        file = root / name
        if not file.exists():
            url = f"https://huggingface.co/datasets/wandb/RAGTruth-processed/resolve/{REVISION}/data/{name}"
            tmp = file.with_suffix(".part")
            with urlopen(url, timeout=180) as src, tmp.open("wb") as out:
                copyfileobj(src, out)
            tmp.replace(file)
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Incorrect SHA-256 for {file}")
        total, qa = Counter(), Counter()
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                key = row["id"]
                original = answers[key]
                text = row["output"]
                spans = json.loads(row["hallucination_labels"])
                if (key in seen or original["response"] != text or original["labels"] != spans
                        or original["quality"] != row["quality"] or original["split"] != split):
                    raise ValueError(f"Source mismatch for {key}")
                seen.add(key)
                types = Counter(TYPES[s["label_type"]] for s in spans)
                if any(not 0 <= s["start"] < s["end"] <= len(text) or
                       text[s["start"]:s["end"]] != s["text"] for s in spans):
                    raise ValueError(f"Offset mismatch for {key}")
                flags = dict(evident_conflict=int(types["contradiction"] > 0),
                             baseless_info=int(types["unsupported"] > 0))
                if flags != row["hallucination_labels_processed"]:
                    raise ValueError(f"Flag mismatch for {key}")
                values = dict(answers=1, with_spans=int(bool(spans)), both_types=int(len(types)==2),
                              spans=len(spans), **types)
                total.update(values)
                if row["task_type"] == "QA" and row["quality"] == "good":
                    src = sources[original["source_id"]]["source_info"]
                    passages = re.sub(r"(?m)^passage [0-9]+:", "", src["passages"])
                    if src["question"] != row["query"] or passages.split() != row["context"].split():
                        raise ValueError(f"Context mismatch for {key}")
                    qa.update(values)
        report["splits"][split] = {"all": total, "qa_good": qa}
    if seen != set(answers):
        raise ValueError("Incomplete coverage")
    result = json.dumps(report, indent=2)
    (root / "audit.json").write_text(result+"\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
