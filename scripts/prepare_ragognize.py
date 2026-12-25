"""Convert the pinned RAGognize release to character-level, untyped RAG examples."""
import argparse
import hashlib
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfileobj

import pyarrow.parquet as pq

MAIN = "RAGognize"
EXTRA = "RAGognize-with-samples-test"
SOURCES = {
    MAIN: ("aab54518c2a7c0d25fff8bffbf5337d0321de142", {
        "train": "6ad56f84a06863b4dea28e86014cc16e37a64fefe8965c53902b370f51839a44",
        "test": "8fbfe21df70a07926e0983fd03b77ae53ce0543471b92386a5d7156b71bf3a8c"}),
    EXTRA: ("e206aa54e4b02b23a760a3f3d2ec93c1f9686fe6", {
        "train": "5a9ead44e6f621efa9a533a1eb562e87e001360e102de4eefe4c2b263b4c8766",
        "test": "d47b64b7dd2918ccc4397f55eba895060bbdb15a57af8a3189bc98f38a486fd7"}),
}


def source(root, name, split):
    revision, digests = SOURCES[name]
    path = root / "raw" / f"{name}_{split}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path if path.exists() else path.with_suffix(".part")
    if file != path:
        url = (f"https://huggingface.co/datasets/F4biian/{name}/resolve/"
               f"{revision}/data/{split}-00000-of-00001.parquet")
        with urllib.request.urlopen(url, timeout=180) as src, file.open("wb") as dst:
            copyfileobj(src, dst)
    with file.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != digests[split]:
            raise ValueError(f"Incorrect SHA-256 for {file}")
    if file != path:
        file.replace(path)
    return path


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        yield from batch.to_pylist()


def validation_ids(path):
    # Keep both contexts, all four generators, shared source articles and exact
    # context duplicates together. Never pass the hidden source article to the model.
    groups, seen = {}, {}

    def find(k):
        while groups[k] != k:
            k = groups[k]
        return k

    for r in rows(path):
        q = r["user_prompt_index"]
        groups.setdefault(q, q)
        for key in [("prompt", r["user_prompt"]), ("context", r["documents_str"]),
                    ("article", r["details"]["user_prompt"]["article_title"])]:
            old = seen.setdefault(key, q)
            groups[find(q)] = find(old)
    components = defaultdict(set)
    for q in sorted(groups):
        components[find(q)].add(q)
    pool = list(components.values())
    random.Random(13).shuffle(pool)
    dev = set()
    for group in pool:
        if len(dev) >= round(len(groups) * 0.1):
            break
        dev.update(group)
    return dev


def convert(row, model):
    q, flag = row["user_prompt_index"], row["answerable"]
    item = row["responses"][model]
    s = item["text"]
    spans = []
    for x in item["hallucinations"]:
        i, j = x["start"], x["end"]
        if not (x["valid"] and 0 <= i < j <= len(s) and s[i:j] == x["text"]):
            raise ValueError(f"Invalid annotation {q}/{model} [{i}, {j})")
        # Hard binary targets. Unknown type must never be treated as a class.
        spans.append(dict(start=i, end=j, text=x["text"], prob=1.0, label=None))
    return dict(id=f"rg-{q}-{int(flag)}-{model}", prompt=row["user_prompt"],
                context=row["documents_str"], response=s, labels=spans,
                meta=dict(user_prompt_index=q, model=model, answerable=flag))


def fingerprint(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(raw).digest()


def audit_extra(root, test):
    checks = {}
    for split in ("test", "train"):
        sample_counts = Counter()
        base = []
        for r in rows(source(root, EXTRA, split)):
            for name, response in r["responses"].items():
                if name == "golden_answer":
                    continue
                samples = response.pop("samples")
                sample_counts.update([len(samples)])
                if any("hallucinations" in sample or "labels" in sample for sample in samples):
                    raise ValueError("Unexpected sample labels")
            base.append(fingerprint(r))
        if sorted(base) != sorted(test):
            raise ValueError("Extra file no longer matches the original test set")
        checks[split] = dict(test_rows=len(base), extra_outputs=sum(k*v for k,v in sample_counts.items()),
                             samples_per_response=dict(sample_counts))
    return checks


def prepare(root, check_extra=False):
    paths = {s: source(root, MAIN, s) for s in ("train", "test")}
    dev_ids = validation_ids(paths["train"])
    stats, groups, by_model = defaultdict(Counter), defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(Counter))
    seen = set()
    pairs = defaultdict(list)
    test = []
    splits = ("train", "dev", "test")
    out = {s: (root / f"{s}.jsonl.tmp").open("w", encoding="utf-8") for s in splits}
    try:
        for original, path in paths.items():
            for r in rows(path):
                q = r["user_prompt_index"]
                if original == "test":
                    test.append(fingerprint(r))
                split = "dev" if original == "train" and q in dev_ids else original
                g = groups[split]
                g["questions"].add(q)
                g["prompts"].add(r["user_prompt"])
                g["sources"].add(r["details"]["user_prompt"]["article_title"])
                g["contexts"].add(r["documents_str"])
                g["passages"].update(d["text"] for d in r["documents"])
                g["titles"].update(d["title"] for d in r["documents"])
                for model in r["responses"]:
                    if model == "golden_answer":
                        continue
                    item = convert(r, model)
                    if item["id"] in seen:
                        raise ValueError(item["id"])
                    seen.add(item["id"])
                    labels = item["labels"]
                    ans = item["response"]
                    pairs[split, q, model, ans].append((r["answerable"], bool(labels), item["id"]))
                    st = stats[split]
                    st.update(responses=1, dirty=int(bool(labels)), clean=int(not labels), spans=len(labels),
                              full_mask=int(any(x["start"]==0 and x["end"]==len(ans) for x in labels)),
                              unanswerable_clean=int(not r["answerable"] and not labels),
                              answerable_dirty=int(r["answerable"] and bool(labels)))
                    by_model[split][model].update(responses=1, dirty=int(bool(labels)))
                    end = 0
                    for x in sorted(labels, key=lambda x: x["start"]):
                        st["overlapping_intervals"] += int(x["start"] < end)
                        st["shorter_than_3"] += int(x["end"]-x["start"] < 3)
                        end = max(end, x["end"])
                    print(json.dumps(item, ensure_ascii=False), file=out[split])
    finally:
        for stream in out.values():
            stream.close()
    report = {"splits": stats, "by_model": by_model, "shared": {}, "seed": 13,
              "source": f"https://huggingface.co/datasets/F4biian/{MAIN}/tree/{SOURCES[MAIN][0]}",
              "license": "CC-BY-SA-4.0", "types_available": False}
    for i, a in enumerate(splits):
        stats[a]["questions"] = len(groups[a]["questions"])
        for b in splits[i+1:]:
            shared = {k: len(v & groups[b][k]) for k, v in groups[a].items()}
            if any(shared[k] for k in ("questions", "sources", "contexts", "prompts")):
                raise ValueError(f"Leakage between {a} and {b}: {shared}")
            report["shared"][a+"-"+b] = shared
    contrast = []
    for (split, q, model, _), vals in pairs.items():
        if len(vals) == 2 and len({a for a, _, _ in vals}) == 2 and vals[0][1] != vals[1][1]:
            contrast.append(dict(split=split, user_prompt_index=q, model=model,
                                 clean=next(v for _,d,v in vals if not d), dirty=next(v for _,d,v in vals if d)))
    report["same_answer_opposite_gate"] = Counter(x["split"] for x in contrast)
    if check_extra:
        report["with_samples_test"] = audit_extra(root, test)
    for split in splits:
        (root / f"{split}.jsonl.tmp").replace(root / f"{split}.jsonl")
    for filename, obj in (("stats.json", report), ("contrast_pairs.json", contrast)):
        (root / filename).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("data/ragognize"))
    cli.add_argument("--audit-extra", action="store_true", help="Check both extra Parquet files against test")
    args = cli.parse_args()
    prepare(args.root, args.audit_extra)
