"""Score a fixed checkpoint or export official JSONL with optional image controls."""
import json
from pathlib import Path

import numpy as np
import torch

from .scoring import CATS, RAG_CATS, decode, score, topk_confidence
from .rag_metrics import rag_scores, type_scores
from .span_types import span_features


def write_jsonl(path: Path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in rows:
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=f)
    tmp.replace(path)


def image_control(items, condition, seed=13):
    if condition != "shuffled":
        return items
    names = sorted({item["image_name"] for item in items})
    if len(names) < 2:
        raise ValueError("Need at least two images to shuffle")
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(len(names))
        if np.all(perm != np.arange(len(names))):
            break
    mapping = {name: names[j] for name, j in zip(names, perm)}
    return [dict(item, image_name=mapping[item["image_name"]]) for item in items]


def context_control(items, condition, seed):
    if condition == "correct":
        return items
    if condition == "no_context":
        return [dict(item, context="") for item in items]
    if condition != "shuffled":
        raise ValueError(f"Unknown text condition {condition}")
    contexts = sorted({item["context"] for item in items})
    if len(contexts) < 2:
        raise ValueError("Need at least two distinct contexts to shuffle")
    np.random.default_rng(seed).shuffle(contexts)
    mapping = dict(zip(contexts, contexts[1:] + contexts[:1]))
    return [dict(item, context=mapping[item["context"]]) for item in items]


def categories_for(item):
    return RAG_CATS if "context" in item and "image_name" not in item else CATS


@torch.no_grad()
def locate(backbone, locator, items, images, *, single=False, no_image=False):
    backbone.mode(training=False)
    locator.eval()
    rows = []
    for item in items:
        if item["response"].strip():
            h, offsets = backbone.encode(item, images, single, no_image)
            z = locator(h, offsets, len(item["response"]))
            row = dict(p=z["p"].sigmoid().tolist(), g=z["g"].sigmoid().item(),
                       bio=z["bio"].argmax(-1).tolist(), types=z["types"].sigmoid().tolist())
        else:
            row = dict(p=[], g=0.0, bio=[], types=[])
        rows.append({"id": item["id"], **row})
    return rows


def predictions(items, raws, **options):
    return [{"id": item["id"], "labels": decode(raw, item["response"],
                                                 categories=categories_for(item), **options)}
            for item, raw in zip(items, raws, strict=True)]


@torch.no_grad()
def relabel(backbone, classifier, items, images, rows, *, single, no_image):
    """Second pass only for nonempty predictions. Preserve probabilities and offsets."""
    truth, estimated = [], []
    backbone.mode(training=False, enabled=False)
    try:
        for item, row in zip(items, rows, strict=True):
            spans = row["labels"]
            cats = categories_for(item)
            if classifier is None:
                for span in spans:
                    span["label"] = "unsupported" if images is None else "invention"
                continue
            # Gold span boundaries are used only for the separate type diagnostic.
            gold = item.get("labels", []) if images is None else []
            if not spans and not gold:
                continue
            features, offsets = backbone.encode(item, images, single, no_image)
            if spans:
                x = span_features(features, offsets, len(item["response"]), spans)
                for span, idx in zip(spans, classifier(x).argmax(-1).tolist(), strict=True):
                    span["label"] = cats[idx]
            if gold:
                x = span_features(features, offsets, len(item["response"]), gold)
                truth.extend(s["label"] for s in gold)
                estimated.extend(cats[i] for i in classifier(x).argmax(-1).tolist())
    finally:
        backbone.mode(training=False)
    return type_scores(truth, estimated) if truth else None


def location_scores(items, rows):
    result = score(items, rows)
    # The provisional head isn't trained. Never report its Cor+Lbl as a final metric.
    result.pop("cor_lbl")
    return result


def examples(items, raws, rows, thresholds, no_image):
    """Keep enough evidence to tell a gate rejection from a postprocessing miss."""
    for item, raw, row in zip(items, raws, rows, strict=True):
        answer = item["response"]

        def annotate(spans):
            return [dict(s, text=answer[s["start"]:s["end"]]) for s in spans]

        candidates = decode(raw, answer, tau=0, g_thr=0, postprocess=False,
                            categories=categories_for(item))
        local = topk_confidence(raw["p"])
        example = {
            "id": item["id"],
            "prompt": item["prompt"], "response": answer,
            "g": raw["g"], "topk": local,
            "passed_gates": raw["g"] >= thresholds["g_thr"] and local >= thresholds["tau"],
            "bio_candidates": annotate([{k: v for k, v in s.items() if k != "label"}
                                        for s in candidates]),
            "predicted": annotate(row["labels"]),
        }
        if "image_name" in item:
            example["image_name"] = None if no_image else item["image_name"]
        else:
            example["context"] = item["context"]
        if "labels" in item:
            example["gold"] = annotate(item["labels"])
            example["iou"] = score([item], [row])["iou"]
        yield example


def evaluate(backbone, locator, classifier, items, images, thresholds, out, *, single=False,
             condition="correct", seed=13, min_len=3, merge_gap=2):
    out.mkdir(parents=True, exist_ok=True)
    items = (context_control if images is None else image_control)(items, condition, seed)
    inputs = dict(single=single, no_image=condition == "no_image")
    raws = locate(backbone, locator, items, images, **inputs)
    options = dict(min_len=min_len, merge_gap=merge_gap)
    rows = predictions(items, raws, **thresholds, **options)
    gold_types = relabel(backbone, classifier, items, images, rows, **inputs)
    write_jsonl(out / "predictions.jsonl", rows)
    write_jsonl(out / "raw.jsonl", raws)
    write_jsonl(out / "examples.jsonl", examples(items, raws, rows, thresholds, inputs["no_image"]))
    report = {"condition": condition, "n": len(rows), "thresholds": thresholds,
              "postprocessing": options, "types": "mlp" if classifier is not None else "constant"}
    if condition == "shuffled" and images is not None:
        write_jsonl(out / "image_map.jsonl", ({"id": r["id"], "image_name": r["image_name"]}
                                              for r in items))
    if all("labels" in item for item in items):
        report["final"] = score(items, rows)
        if images is None:
            report["rag"] = rag_scores(items, rows)
            if gold_types:
                report["types_on_gold_spans"] = gold_types
        report["before_cleanup"] = location_scores(
            items, predictions(items, raws, **thresholds, postprocess=False))
        report["without_gates"] = location_scores(
            items, predictions(items, raws, g_thr=0, tau=0, **options))
        report["without_gates_or_cleanup"] = location_scores(
            items, predictions(items, raws, g_thr=0, tau=0, postprocess=False))
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
