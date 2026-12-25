"""Reproduce the dataset audit from the project root. Only public test data are fetched with --fetch."""
import argparse
import ast
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import urllib.request

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
BENCH = "https://huggingface.co/datasets/galileo-ai/ragbench/resolve/main/"
RU = "https://raw.githubusercontent.com/feudor2/RusHallu-RAG/main/results/annotation/human/merged/"
SETS = ("techqa", "cuad", "expertqa", "finqa", "tatqa", "hagrid", "emanual", "delucionqa", "hotpotqa")
FILES = {f"{s}.parquet": BENCH+s+"/test-00000-of-00001.parquet" for s in SETS}
FILES.update({s+".csv": RU+s+".csv" for s in ("sberquad-rag", "ruscibench-rag")})
FILES["triviaplus_dataset.parquet"] = "https://raw.githubusercontent.com/amazon-science/hallucination-benchmark-trivialplus/main/triviaplus_dataset.parquet"


def norm(text):
    return " ".join(text.casefold().split())


def contexts(tokenizer, strings):
    unique = list(dict.fromkeys(strings))
    counts = {}
    for i in range(0, len(unique), 64):
        block = unique[i:i+64]
        tokens = tokenizer.encode_batch(block, add_special_tokens=False)
        counts.update({s: len(t.ids) for s,t in zip(block,tokens,strict=True)})
    return np.array([counts[s] for s in strings])


def summarize(rows, tokenizer, reference):
    train_questions, train_contexts, train_passages = reference
    counts = contexts(tokenizer, [r[1] for r in rows])
    errors = np.array([r[3] for r in rows], dtype=bool)
    stats = dict(responses=len(rows), errors=int(errors.sum()),
                 question_context_pairs=len(set((q,c) for q,c,*_ in rows)),
                 median_response_words=statistics.median(len(r[2].split()) for r in rows),
                 length_percentiles=dict(zip(("min","p50","p95","max"),
                                             np.percentile(counts,[0,50,95,100]).round(2).tolist())),
                 equal_train_questions=sum(norm(q) in train_questions for q, *_ in rows),
                 equal_train_contexts=sum(norm(r[1]) in train_contexts for r in rows),
                 any_equal_train_passage=sum(any(norm(x) in train_passages for x in r[4]) for r in rows))
    for k in (4096,8192,16384):
        stats[f"at_least_{k}"] = dict(n=int((counts>=k).sum()), errors=int((errors & (counts>=k)).sum()))
    return stats


def bench(path, tokenizer, reference):
    cols = ("question documents response generation_model_name annotating_model_name adherence_score "
            "response_sentences unsupported_response_sentence_keys").split()
    data = pq.read_table(path,columns=cols).to_pylist()
    rows, pairs = [], defaultdict(list)
    checks = Counter()
    for r in data:
        docs = r["documents"]
        q, c, a = r["question"], "\n\n".join(docs), r["response"]
        y = not r["adherence_score"]
        keys = r["unsupported_response_sentence_keys"]
        assert y == bool(keys)
        rows.append((q,c,a,y,docs))
        pairs[q,c].append(y)
        items = r["response_sentences"]
        labels = dict(items)
        fixed = {k.rstrip(".") for k in keys}
        compact = lambda s: "".join(s.split())
        aligned = compact(a) == "".join(compact(t) for k,t in items)
        checks["sentence_boundaries_recoverable"] += int(aligned and len(items)==len(labels))
        checks["positive_sentence_count"] += len(keys)
        checks["rows_requiring_key_cleanup"] += int(not set(keys) <= labels.keys())
        checks["bad_keys_after_cleanup"] += int(not fixed <= labels.keys())
        checks["partially_flagged_answers"] += int(0<len(fixed)<len(items))
        checks["one_flagged_among_several"] += int(len(fixed)==1 and len(items)>1)
        if path.stem == "techqa":
            assert aligned and len(items)==len(labels) and fixed <= labels.keys()
            assert len(fixed)==len(keys) and all(labels[k].strip() for k in fixed)
    return dict(**summarize(rows,tokenizer,reference),**checks,
                document_count=dict(Counter(len(r["documents"]) for r in data)),
                generators=dict(Counter(r["generation_model_name"] for r in data)),
                annotators=dict(Counter(r["annotating_model_name"] for r in data)),
                doublets_with_different_labels=sum(len(x)==2 and len(set(x))==2 for x in pairs.values()))


def russian(paths, tokenizer, reference):
    targets = {"Contradiction","Unconfirmed"}
    rows, focus, checks = [], [], Counter()
    for p in paths:
        with p.open(encoding="utf-8-sig") as file:
            for r in csv.DictReader(file):
                docs = [x["doc_text"] for x in ast.literal_eval(r["docs"])]
                assert len(docs)==5
                ann = json.loads(r["answer"])
                tags = {x["type"] for x in ann if x["type"]}
                y = bool(tags & targets)
                row = (r["query_text"],"\n\n".join(docs),r["model_output"],y,docs)
                rows.append(row)
                if y or not tags:
                    focus.append(row)
                checks["clean"] += int(not tags)
                checks["other_errors_only"] += int(bool(tags) and not y)
                checks["mixed_target_and_other"] += int(y and bool(tags-targets))
                for x in ann:
                    if x["type"] in targets:
                        checks["target_spans"] += 1
                        checks["unique_quotes"] += int(row[2].count(x["span"])==1)
    return dict(all_rows_target_label=summarize(rows,tokenizer,reference),
                target_vs_clean=summarize(focus,tokenizer,reference),**checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--input",type=Path,default=Path(".scratch/rag_candidates"))
    parser.add_argument("--tokenizer",type=Path,default=Path(".scratch/gemma/tokenizer.json"))
    args = parser.parse_args()
    args.input.mkdir(exist_ok=True,parents=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    files = {}
    for name,url in FILES.items():
        path=args.input/name
        if not path.exists() and args.fetch:
            with urllib.request.urlopen(url,timeout=60) as stream:
                raw = stream.read(40_000_001)
            if len(raw)>40_000_000:
                raise ValueError(f"Oversize response for {name}")
            path.write_bytes(raw)
        files[name]=dict(url=url,sha256=sha256(path.read_bytes()).hexdigest())
    train = [json.loads(s) for s in Path("data/ragtruth-qa/train.jsonl").read_text().splitlines()]
    reference = ({norm(r["prompt"]) for r in train},{norm(r["context"]) for r in train},
                 {norm(p) for r in train for p in re.split(r"(?im)^passage [0-9]+:", r["context"]) if p.strip()})
    result = dict(files=files,tokenizer_sha256=sha256(args.tokenizer.read_bytes()).hexdigest())
    for name in SETS:
        result[name]=bench(args.input/(name+".parquet"),tokenizer,reference)
    result["rushallu"]=russian([args.input/name for name in FILES if name.endswith(".csv")],tokenizer,reference)
    trivia=pq.read_table(args.input/"triviaplus_dataset.parquet",filters=[("split","=","test")]).to_pylist()
    result["trivia_test"]=summarize([(r["question"],r["article"],r["answer"],
        r["response_level_label_binary"],[r["article"]]) for r in trivia],tokenizer,reference)
    result["trivia_test"]["single_sentence"]=sum(len(r["answer_sentence_list"])==1 for r in trivia)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
