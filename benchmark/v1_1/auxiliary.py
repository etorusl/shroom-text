"""Rebuild the two span-annotated training sources from verified local inputs."""
from collections import defaultdict
from itertools import chain
import json
import random

import pyarrow.parquet as pq


_TRUTH = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
_BASE = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{_TRUTH}/dataset"
_RG = "aab54518c2a7c0d25fff8bffbf5337d0321de142"
_SHARD = "train-00000-of-00001.parquet"
SOURCES = {
    "ragtruth_source": dict(
        filename="source_info.jsonl", url=f"{_BASE}/source_info.jsonl", revision=_TRUTH,
        sha256="0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b"),
    "ragtruth_response": dict(
        filename="response.jsonl", url=f"{_BASE}/response.jsonl", revision=_TRUTH,
        sha256="e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073"),
    "ragognize": dict(
        filename="RAGognize_train.parquet", revision=_RG,
        url=f"https://huggingface.co/datasets/F4biian/RAGognize/resolve/{_RG}/data/{_SHARD}",
        sha256="6ad56f84a06863b4dea28e86014cc16e37a64fefe8965c53902b370f51839a44"),
}
_TYPES = {"Evident Conflict": "contradiction", "Subtle Conflict": "contradiction",
          "Evident Baseless Info": "unsupported", "Subtle Baseless Info": "unsupported"}


def _row(dataset, key, validation, context, prompt, answer, annotations):
    uid = f"{dataset}:{key}"
    if not all(isinstance(s, str) and s.strip() for s in (key, context, prompt, answer)):
        raise ValueError(f"Empty field in {uid}")
    labels = []
    for item in annotations:
        a, b = item["start"], item["end"]
        if not (type(a) is int and type(b) is int and 0 <= a < b <= len(answer)
                and answer[a:b] == item["text"] and item["text"].strip()):
            raise ValueError(f"Invalid annotation in {uid}")
        if dataset == "ragognize":
            if not item["valid"]:
                raise ValueError(f"Rejected annotation in {uid}")
            label = None
        else:
            label = _TYPES[item["label_type"]]
        # Preserve the order and multiplicity of the source spans.
        labels.append(dict(start=a, end=b, label=label))
    meta = dict(dataset=dataset)
    if validation:
        meta["units"] = []
    return ("validation" if validation else "train",
            dict(id=uid, context=context, prompt=prompt, response=answer, labels=labels, meta=meta))


def _unique(path, key):
    seen = set()
    with path.open(encoding="utf-8") as file:
        for r in map(json.loads, file):
            value = r[key]
            if not isinstance(value, str) or not value.strip() or value in seen:
                raise ValueError(f"Invalid or duplicate {key} in {path.name}")
            seen.add(value)
            yield r


def _ragtruth(paths):
    sources = {r["source_id"]: r for r in _unique(paths["ragtruth_source"], "source_id")}
    train, test_ids = [], set()
    for r in _unique(paths["ragtruth_response"], "id"):
        sid = r["source_id"]
        if sources[sid]["task_type"] != "QA" or r["quality"] != "good":
            continue
        if r["split"] == "train":
            train.append(r)
        elif r["split"] == "test":
            test_ids.add(sid)
        else:
            raise ValueError("Unexpected RAGTruth split")
    # Sample source IDs in their original order, before expanding to responses.
    ids = list(dict.fromkeys(r["source_id"] for r in train))
    if test_ids.intersection(ids):
        raise ValueError("RAGTruth source overlap with test")
    dev = set(random.Random(2024).sample(ids, 50))
    for r in train:
        sid = r["source_id"]
        source = sources[sid]["source_info"]
        yield _row("ragtruth", r["id"], sid in dev, source["passages"], source["question"],
                   r["response"], r["labels"])


def _records(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
        yield from batch.to_pylist()


def _validation_ids(path):
    # Group connected questions so shared prompts, contexts and articles stay together.
    parent, seen = {}, {}

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k

    for r in _records(path, ["user_prompt_index", "user_prompt", "documents_str", "details"]):
        q = r["user_prompt_index"]
        parent.setdefault(q, q)
        for key in (("prompt", r["user_prompt"]), ("context", r["documents_str"]),
                    ("article", r["details"]["user_prompt"]["article_title"])):
            parent[find(q)] = find(seen.setdefault(key, q))
    components = defaultdict(set)
    for q in sorted(parent):
        components[find(q)].add(q)
    pool = list(components.values())
    random.Random(13).shuffle(pool)
    dev = set()
    for group in pool:
        if len(dev) >= round(len(parent) * 0.1):
            break
        dev.update(group)
    return dev


def _ragognize(path):
    dev = _validation_ids(path)
    cols = ["user_prompt_index", "answerable", "user_prompt", "documents_str", "responses"]
    for r in _records(path, cols):
        q = r["user_prompt_index"]
        for model, result in r["responses"].items():
            if model == "golden_answer":
                continue
            key = f"rg-{q}-{int(r['answerable'])}-{model}"
            yield _row("ragognize", key, q in dev, r["documents_str"], r["user_prompt"],
                       result["text"], result["hallucinations"])


def iter_rows(paths):
    """Yield (split, compact row) in the order used by the Mixed training run."""
    seen = set()
    for split, row in chain(_ragtruth(paths), _ragognize(paths["ragognize"])):
        if row["id"] in seen:
            raise ValueError(f"Duplicate answer ID {row['id']}")
        seen.add(row["id"])
        yield split, row
