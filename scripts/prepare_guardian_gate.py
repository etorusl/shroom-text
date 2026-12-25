"""Reproduce the 512-example Guardian Gate pilot on Everest with a cached processor."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import sys


EXCLUDED = {
    "review_pending", "possible_id_disagreement", "quarantined", "label_disagreement",
    "train_eval_overlap", "serving_artifact", "no_context", "no_response",
}


def short_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def sample(rows):
    """Keep the original 1,024-row reservoir and RNG state before taking its prefix."""
    rng = random.Random(13)
    pool = []
    n = 0
    for line, x in enumerate(rows, 1):
        if (x["label_status"] != "labeled" or x["label"] not in (0, 1)
                or not x["in_historical_eval"] or x["in_historical_train"]
                or not x["prompt"].strip() or not x["response"].strip()
                or not EXCLUDED.isdisjoint(x["flags"])):
            continue
        n += 1
        i = n - 1 if n <= 1024 else rng.randrange(n)
        if i >= 1024:
            continue
        uid = short_hash(x["sample_id"])
        group = (next(iter(x["task_families"]), None) or next(iter(x["trajectories"]), None)
                 or x["input_sha256"])
        item = dict(id=uid, context=x["prompt"], prompt="", response=x["response"])
        gold = dict(id=uid, label=x["label"], kind=x["kind"], domain=x["domain"],
                    origin="+".join(x["origins"]) or "none", cluster=short_hash(group),
                    line=line, flags=x["flags"])
        if i == len(pool):
            pool.append((item, gold))
        else:
            pool[i] = item, gold
    rng.shuffle(pool)
    pilot = pool[:512]
    if len({item["id"] for item, _ in pilot}) != 512:
        raise ValueError("Expected 512 distinct Guardian examples")
    return pilot


def write(pilot, out, encode):
    lengths = []
    for i, (item, _) in enumerate(pilot):
        a = encode(item)
        lengths.append(dict(id=item["id"], n=a.inputs["input_ids"].shape[1], i=i,
                            review=[a.review.start, a.review.stop]))
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, rows in zip(("inputs", "labels"), zip(*pilot), strict=True):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=file)
    (out / "lengths.json").write_text(json.dumps(lengths, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import pyarrow as pa
    from transformers import AutoProcessor
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shroom.backbone import MODEL, REVISION, prepare

    with pa.input_stream(str(args.archive), compression="zstd") as z:
        pilot = sample(map(json.loads, io.BufferedReader(z, buffer_size=1 << 20)))
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    write(pilot, args.out, lambda item: prepare(processor, item, None, False, False))


if __name__ == "__main__":
    main()
