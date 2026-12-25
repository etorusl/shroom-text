"""Recompute English SHROOM-Visions IoU from published outputs. Python 3.10+.

Use --download to read the public data ZIP and four model dumps into memory.
For offline use pass --data shroom-visions-data.zip --ablation results/ablation.
No trained weights, inference, or third-party packages are needed.
"""
import argparse
import io
import json
import random
import unicodedata
import zipfile
from collections import defaultdict
from math import floor
from pathlib import Path
from statistics import fmean
from urllib.request import urlopen

REVISION = "3ac76c33326f42c298cd40137c295bc2c4f5acc7"
BASE = ("https://raw.githubusercontent.com/sckwokyboom/"
        f"Vision-Hallucination-Detector/{REVISION}/results/ablation/")
DATA = "https://a3s.fi/mickusti-2007780-pub/shroom-visions-data.zip"


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def indexed(lines):
    result = {}
    for line in lines:
        if line.strip():
            d = json.loads(line)
            if d["id"] in result:
                raise ValueError(f"Duplicate ID {d['id']}")
            result[d["id"]] = d
    return result


def trimmed(c):
    return c.isspace() or unicodedata.category(c)[0] in "PZ"


def predicted(raw, text, single, apply_filters, postprocess):
    """Match ablation_sweeps.py, including its reconstruction of provisional types."""
    p, tags, types = raw["p"], raw["bio"], raw["targ"]
    assert len(p) == len(tags) == len(types)
    if not p:
        return set()
    k = max(3, len(p) // 20)
    top = fmean(sorted(p)[-k:])
    tau, g_thr = (0.4, 0.4) if single else (0.0, 0.5)
    if apply_filters and (raw["g"] < g_thr or top < tau):
        return set()
    blocks = []
    i = 0
    while i < len(tags):
        if tags[i] == 0:
            i += 1
            continue
        a = i
        i += 1
        while i < len(tags) and tags[i] == 2:
            i += 1
        b = min(i, len(text))
        # The offline sweeps use one-hot votes and break ties by the lowest ID.
        label = max(range(5), key=types[a:i].count)
        if postprocess:
            while a < b and trimmed(text[a]):
                a += 1
            while b > a and trimmed(text[b - 1]):
                b -= 1
            if b - a < 3:
                continue
            if blocks and blocks[-1][2] == label and a - blocks[-1][1] <= 2:
                blocks[-1][1] = max(b, blocks[-1][1])
                continue
        blocks.append([a, b, label])
    return {j for a, b, _ in blocks for j in range(a, b)}


def iou(gold, pred):
    return len(gold & pred) / len(gold | pred) if gold or pred else 1.0


def paired_interval(ids, diff, gold):
    """Percentile CI on paired IoU differences, resampling whole images."""
    groups = defaultdict(list)
    for i in ids:
        groups[gold[i]["image_name"]].append(diff[i])
    names = sorted(groups)
    rng = random.Random(0)
    draws = sorted(fmean(x for _ in names for x in groups[rng.choice(names)])
                   for _ in range(2000))

    def percentile(p):
        t = p * (len(draws) - 1)
        j = floor(t)
        return draws[j] + (t - j) * (draws[j + 1] - draws[j])

    return percentile(0.025), percentile(0.975)


def compare(split, gold, models):
    assert set(models[0]) == set(models[1])
    ids = list(models[0])
    images = {gold[i]["image_name"] for i in ids}
    truth = {i: {j for a in gold[i]["labels"] for j in range(a["start"], a["end"])}
             for i in ids}
    dirty = [i for i in ids if truth[i]]
    clean = [i for i in ids if not truth[i]]
    print(f"\n{split}: {len(ids)} answers, {len(images)} images, "
          f"{len(dirty)} positive, {len(clean)} clean")
    for pp in (False, True):
        for gate in (True, False):
            masks = [{i: predicted(model[i], gold[i]["response"], j == 0, gate, pp)
                      for i in ids} for j, model in enumerate(models)]
            scores = [{i: iou(truth[i], m[i]) for i in ids} for m in masks]
            delta = {i: scores[1][i] - scores[0][i] for i in ids}
            both = [i for i in dirty if masks[0][i] and masks[1][i]]
            print(f"postprocess={pp}, answer filters={gate}, single -> echo")
            for name, sub in [("all", ids), ("positive", dirty), ("both positive outputs", both)]:
                x, y = [fmean(s[i] for i in sub) for s in scores]
                low, high = paired_interval(sub, delta, gold)
                print(f"  {name} (n={len(sub)}): {x:.6f} -> {y:.6f} "
                      f"delta={y-x:+.6f} CI=[{low:+.6f}, {high:+.6f}]")
            for name, m in zip(("single", "echo"), masks):
                emitted = sum(bool(m[i]) for i in dirty)
                hit = sum(bool(m[i] & truth[i]) for i in dirty)
                fp = sum(bool(m[i]) for i in clean)
                print(f"  {name}: positive nonempty={emitted}, overlaps={hit}, clean alarms={fp}")
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Local ZIP from the organizers")
    parser.add_argument("--ablation", type=Path, help="Local results/ablation from camera-ready")
    parser.add_argument("--download", action="store_true", help="Read public inputs into memory")
    args = parser.parse_args()
    if args.download and (args.data or args.ablation):
        parser.error("Choose either --download or both local paths")
    if not args.download and not (args.data and args.ablation):
        parser.error("Pass --download or both --data and --ablation")
    with zipfile.ZipFile(io.BytesIO(fetch(DATA)) if args.download else args.data) as data:
        with data.open("distrib/shroom-vision.train.en.labeled.jsonl") as stream:
            gold = indexed(stream)
    split_images = []
    for split, expected in (("en_tune_dev", 202), ("en_heldout", 157)):
        models = []
        for prefix in ("single_", ""):
            name = prefix + split + "/correct.raw.jsonl"
            buf = fetch(BASE + name) if args.download else (args.ablation / name).read_bytes()
            model = indexed(buf.splitlines())
            assert len(model) == expected
            models.append(model)
        split_images.append(compare(split, gold, models))
    assert split_images[0].isdisjoint(split_images[1])


if __name__ == "__main__":
    main()
