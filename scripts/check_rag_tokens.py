"""Check the QA review offsets and count input tokens with and without Echo."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shroom.backbone import MODEL, REVISION, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processor", type=Path, help="Local copy of pinned Gemma processor")
    parser.add_argument("--data", type=Path, default=ROOT / "data/ragtruth-qa")
    args = parser.parse_args()
    processor = (AutoProcessor.from_pretrained(args.processor) if args.processor
                 else AutoProcessor.from_pretrained(MODEL, revision=REVISION))
    for split in ("train", "dev", "test"):
        with (args.data / f"{split}.jsonl").open(encoding="utf-8") as file:
            rows = list(map(json.loads, file))
        for single in (False, True):
            lengths, ids = [], []
            for item in rows:
                prepared = prepare(processor, item, None, single, False)
                size = prepared.inputs["input_ids"].size(-1)
                if "pixel_values" in prepared.inputs or prepared.review.stop != size - 2:
                    raise ValueError(f"Unexpected prompt layout for {item['id']}")
                covered = {j for a, b in prepared.offsets for j in range(a, b)}
                if any(i not in covered and not c.isspace() for i,c in enumerate(item["response"])):
                    raise ValueError(f"Missing characters in {item['id']}")
                if any(covered.isdisjoint(range(s["start"],s["end"])) for s in item["labels"]):
                    raise ValueError(f"Uncovered span in {item['id']}")
                lengths.append(size)
                ids.append(item["id"])
            print(split, single, len(rows), np.percentile(lengths, [0, 50, 95, 99, 100]),
                  [ids[i] for i in np.argsort(lengths)[-5:]], flush=True)


if __name__ == "__main__":
    main()
