"""Reproduce the frozen zero-shot results without running Gemma or its type MLP."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ragognize_eval import (WEIGHTS, INPUTS, GATES, CLEANUP, N, for_inference,
                                    load_raw, sha, untyped)
from scripts.report_ragtruth import paired, rank_metrics, read_rows
from shroom.rag_metrics import _prf
from shroom.scoring import _trim
from shroom.untyped_metrics import untyped_scores, _coverage

TEST_SHA = "5e712c848df2e08dea6e26a0a38ee4d5eeb899abaa214196eeeeced81c75e190"
TOKENIZER_SHA = "9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb"
BANDS = ("0-255","256-511","512-767","768+")


def context_band(n):
    return BANDS[min(n//256,3)]


def token_lengths(items, path, info):
    if path is None:
        from huggingface_hub import hf_hub_download
        from shroom.backbone import MODEL, REVISION
        if (info["model"],info["revision"]) != (MODEL,REVISION):
            raise ValueError("Unexpected tokenizer repository or revision")
        path = Path(hf_hub_download(MODEL,"tokenizer.json",revision=REVISION))
    if sha(path) != TOKENIZER_SHA:
        raise ValueError("Use the pinned Gemma tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    texts = sorted({r["context"] for r in items})
    lengths = dict(zip(texts,map(len,tokenizer.encode_batch(texts,add_special_tokens=False)),strict=True))
    return [lengths[r["context"]] for r in items]


def verify(test, folder):
    info = json.loads((folder/"complete.json").read_text())
    protocol = json.loads((folder/"protocol.json").read_text())
    required = dict(n=N,checkpoint=WEIGHTS,inputs=INPUTS,thresholds=GATES,postprocessing=CLEANUP,
                    mlp=False,epoch=4)
    if any(info[k]!=v or protocol[k]!=v for k,v in required.items()):
        raise ValueError("Unexpected evaluation protocol")
    predfile, rawfile = folder/"predictions.jsonl",folder/"raw.npz"
    if (sha(test),sha(predfile),sha(rawfile)) != (TEST_SHA,info["predictions_sha256"],info["raw_sha256"]):
        raise ValueError("Unexpected file hash")
    items = read_rows(test)
    if len(items)!=N or hashlib.sha256(for_inference(items)).hexdigest()!=INPUTS:
        raise ValueError("Supervised and blind inputs differ")
    for item in items:
        for s in item["labels"]:
            if s["label"] is not None or item["response"][s["start"]:s["end"]]!=s["text"]:
                raise ValueError(f"{item['id']}: incorrect gold text or type")
    rows = paired(items, predfile)
    before, ungated = [], []
    for item,raw,row in zip(items,load_raw(rawfile,items),rows,strict=True):
        check = untyped(item,raw)
        if (check["g"]!=row["g"] or abs(check["topk"]-row["topk"])>1e-10
                or len(check["labels"])!=len(row["labels"])):
            raise ValueError(f"{item['id']}: replay mismatch")
        for a,b in zip(check["labels"],row["labels"],strict=True):
            if (set(a)!=set(b) or (a["start"],a["end"])!=(b["start"],b["end"])
                    or abs(a["prob"]-b["prob"])>1e-6):
                raise ValueError(f"{item['id']}: span mismatch")
        before.append(untyped(item,raw,clean=False))
        ungated.append(untyped(item,raw,gated=False))
    return items,rows,before,ungated,info


def scores(items,rows):
    result = untyped_scores(items,rows)
    y = [bool(r["labels"]) for r in items]
    result["gate"] = rank_metrics(y,[r["g"] for r in rows]) if 0<sum(y)<len(y) else None
    result["positive_rate"] = sum(y)/len(y)
    result["predicted_rate"] = sum(bool(r["labels"]) for r in rows)/len(y)
    gate = [r["g"]>=GATES["g_thr"] for r in rows]
    tp = sum(a and b for a,b in zip(y,gate,strict=True))
    result["gate_only"] = dict(**_prf(tp,sum(gate)-tp,sum(y)-tp),
                               tn=len(y)-sum(y)-sum(gate)+tp)
    return result


def splits(items,rows,keys):
    groups=defaultdict(list)
    for i,k in enumerate(keys):
        groups[k].append(i)
    return {k:scores([items[i] for i in groups[k]],[rows[i] for i in groups[k]])
            for k in sorted(groups)}


def overlap_stats(item,row):
    n=len(item["response"])
    g,_=_coverage(item,n)
    p,_=_coverage(row,n)
    tp=int(np.count_nonzero(g & p))
    union=int(np.count_nonzero(g | p))
    return tp,int(g.sum()),int(p.sum()),tp/union if union else 1.


def cluster_intervals(items, rows, draws=2000, seed=13):
    """Resample whole question IDs with both context conditions and all generators."""
    qs,idx=np.unique([r["meta"]["user_prompt_index"] for r in items],return_inverse=True)
    stats=np.zeros((len(qs),10))
    for j,item,row in zip(idx,items,rows,strict=True):
        tp,n_gold,n_pred,iou=overlap_stats(item,row)
        x,y=bool(n_gold),bool(n_pred)
        stats[j]+=(1,not x,x,y,x and y,iou,iou if x else 0,tp,n_gold,n_pred)
    y=np.array([bool(r["labels"]) for r in items])
    # Compute tie-aware weighted AUROC without re-sorting the fixed scores at each draw.
    _,bins=np.unique([r["g"] for r in rows],return_inverse=True)
    def compute(weights):
        n,clean,dirty,flagged,correct,iou,diou,hits,gold,pred=weights@stats
        w=weights[idx]
        pos=np.bincount(bins,w*y)
        neg=np.bincount(bins,w*(~y))
        auc=(pos*(neg.cumsum()-.5*neg)).sum()/(clean*dirty) if clean*dirty else np.nan
        return [auc,2*correct/max(1,dirty+flagged),2*hits/max(1,gold+pred),iou/n,
                diou/max(1,dirty),(iou-clean)/n]
    keys=["gate_auroc","response_f1","char_f1","iou","dirty_iou","delta_iou_vs_empty"]
    point=compute(np.ones(len(qs)))
    rng=np.random.default_rng(seed)
    trials=np.array([compute(np.bincount(rng.integers(len(qs),size=len(qs)),minlength=len(qs)))
                     for _ in range(draws)])
    ci=np.nanquantile(trials,[.025,.975],axis=0).T.tolist()
    return dict(group="user_prompt_index",n_groups=len(qs),draws=draws,seed=seed,
                estimates={k:dict(value=float(v),interval95=interval)
                           for k,v,interval in zip(keys,point,ci,strict=True)})


def contrasts(items,rows):
    """Same question, generator and answer, different context, opposite span-presence labels."""
    groups=defaultdict(list)
    for item,row in zip(items,rows,strict=True):
        m=item["meta"]
        groups[(m["user_prompt_index"],m["model"],item["response"])].append((item,row))
    pairs=[]
    for group in groups.values():
        if len(group)!=2:
            continue
        (a,p),(b,q)=sorted(group,key=lambda x:bool(x[0]["labels"]))
        if (a["labels"] or not b["labels"] or a["context"]==b["context"]
                or a["prompt"]!=b["prompt"] or a["meta"]["answerable"]==b["meta"]["answerable"]):
            continue
        pairs.append(dict(clean=a["id"],dirty=b["id"],qid=a["meta"]["user_prompt_index"],
                          dirty_answerable=b["meta"]["answerable"],
                          g_clean=p["g"],g_dirty=q["g"],flag_clean=bool(p["labels"]),
                          flag_dirty=bool(q["labels"]),overlap=bool(overlap_stats(b,q)[0])))
    groups = {name: pair_summary([p for p in pairs if p["dirty_answerable"] == answerable])
              for name,answerable in (("answerable", True), ("unanswerable", False))}
    return dict(**pair_summary(pairs), by_dirty_answerability=groups, pairs=pairs)


def pair_summary(pairs):
    flipped=[p for p in pairs if not p["flag_clean"] and p["flag_dirty"]]
    return dict(n=len(pairs),questions=len({p["qid"] for p in pairs}),
                gate_higher_on_dirty=sum(p["g_clean"]<p["g_dirty"] for p in pairs),
                gate_switch=sum(p["g_clean"]<GATES["g_thr"]<=p["g_dirty"] for p in pairs),
                correct_switch=len(flipped),switch_with_overlap=sum(p["overlap"] for p in flipped),
                reversed=sum(p["flag_clean"] and not p["flag_dirty"] for p in pairs),
                both_clean=sum(not p["flag_clean"] and not p["flag_dirty"] for p in pairs),
                both_flagged=sum(p["flag_clean"] and p["flag_dirty"] for p in pairs))


def localization(items,rows):
    """Positive answers only. Size is the union of all their gold intervals."""
    measurements=[]
    for i,p in zip(items,rows,strict=True):
        if i["labels"]:
            overlap,n,flagged,iou=overlap_stats(i,p)
            measurements.append((n,bool(flagged),bool(overlap),iou))
    result={}
    for name,low,high in (("1-20",1,20),("21-50",21,50),("51-100",51,100),("101+",101,float("inf"))):
        group=[r for r in measurements if low<=r[0]<=high]
        if group:
            result[name]=dict(n=len(group),detected=sum(r[1] for r in group),
                              overlapping=sum(r[2] for r in group),iou=float(np.mean([r[3] for r in group])))
    return dict(by_gold_chars=result,
                gold_start_zero=sum(s["start"]==0 for r in items for s in r["labels"]),
                pred_start_zero=sum(s["start"]==0 for r in rows for s in r["labels"]))


def stages(items,rows,before,ungated):
    misses=Counter()
    trimmed=short=total=0
    for i,p,b,u in zip(items,rows,before,ungated,strict=True):
        if not i["labels"]:
            continue
        for a,z in {(s["start"],s["end"]) for s in i["labels"]}:
            total+=1
            if _trim(i["response"][a]) or _trim(i["response"][z-1]):
                trimmed+=1
            elif z-a<CLEANUP["min_len"]:
                short+=1
        if p["labels"]:
            key="overlap" if overlap_stats(i,p)[0] else "disjoint"
        elif u["labels"]:
            key="filtered_by_thresholds"
        elif b["labels"]:
            key="removed_by_cleanup"
        else:
            key="no_surviving_candidate"
        misses[key]+=1
    return dict(before_cleanup=untyped_scores(items,before),without_gates=untyped_scores(items,ungated),
                positive_outcomes=dict(misses),edges=dict(unique=total,trim_blocked=trimmed,too_short=short),
                localization=localization(items,rows))


def save_cases(out,items,rows,lengths):
    fields="id question_id model answerable context_tokens gold_count pred_count gate topk status iou".split()
    with (out/"cases.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for item,p,n in zip(items,rows,lengths,strict=True):
            tp,g,y,iou=overlap_stats(item,p)
            status=("overlap" if tp else "disjoint" if g and y else "miss" if g else
                    "false_positive" if y else "true_negative")
            m=item["meta"]
            writer.writerow(dict(id=item["id"],question_id=m["user_prompt_index"],model=m["model"],
                                 answerable=m["answerable"],context_tokens=n,gold_count=len(item["labels"]),
                                 pred_count=len(p["labels"]),gate=p["g"],topk=p["topk"],status=status,iou=iou))


def save_groups(out,report):
    fields = ("group","value","n","n_dirty","positive_rate","predicted_rate","gate_auroc",
              "gate_ap","gate_f1","precision","recall","response_f1","char_precision",
              "char_recall","char_f1","exact_span_f1","iou","floor","dirty_iou",
              "tp","fp","fn","tn","dirty_hits")
    groups = {"test":{"all":report["overall"]}}
    groups.update((k,v) for k,v in report.items() if k.startswith("by_"))
    with (out/"summary.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for key,subsets in groups.items():
            for name,m in subsets.items():
                r,c,g = m["response"],m["char"],m["gate"] or {}
                writer.writerow(dict(group=key,value=name,n=m["n"],n_dirty=m["n_dirty"],
                    positive_rate=m["positive_rate"],predicted_rate=m["predicted_rate"],
                    gate_auroc=g.get("auroc"),gate_ap=g.get("average_precision"),gate_f1=m["gate_only"]["f1"],
                    precision=r["precision"],recall=r["recall"],response_f1=r["f1"],
                    char_precision=c["precision"],char_recall=c["recall"],char_f1=c["f1"],
                    exact_span_f1=m["exact_span"]["f1"],iou=m["iou"],floor=m["floor"],
                    dirty_iou=m["dirty_iou"],tp=r["tp"],fp=r["fp"],fn=r["fn"],tn=r["tn"],
                    dirty_hits=m["dirty_hits"]))


def save_examples(out,items,rows,lengths):
    """Local review file. Keep original answer whitespace and context, with no typed labels."""
    with (out/"examples.jsonl").open("w",encoding="utf-8") as f:
        for item,p,n in zip(items,rows,lengths,strict=True):
            answer=item["response"]
            rec=dict(id=item["id"],**item["meta"],context_tokens=n,prompt=item["prompt"],
                     context=item["context"],response=answer,g=p["g"],topk=p["topk"],
                     iou=overlap_stats(item,p)[3],
                     gold=[{k:s[k] for k in ("start","end","text")} for s in item["labels"]],
                     predicted=[dict(s,text=answer[s["start"]:s["end"]]) for s in p["labels"]])
            print(json.dumps(rec,ensure_ascii=False,allow_nan=False),file=f)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data"/"ragognize"/"test.jsonl")
    parser.add_argument("--folder",type=Path,default=ROOT/"runs"/"ragtruth-echo"/"ragognize-test")
    parser.add_argument("--out",type=Path,default=ROOT/"output"/"ragognize")
    parser.add_argument("--tokenizer",type=Path,help="Local tokenizer.json for pinned Gemma revision")
    args=parser.parse_args()
    items,rows,before,ungated,info=verify(args.data,args.folder)
    lengths=token_lengths(items,args.tokenizer,info)
    overall=scores(items,rows)
    intervals=cluster_intervals(items,rows)
    for k,value in (("gate_auroc",overall["gate"]["auroc"]),("iou",overall["iou"]),
                    ("dirty_iou",overall["dirty_iou"]),("response_f1",overall["response"]["f1"]),
                    ("char_f1",overall["char"]["f1"])):
        np.testing.assert_allclose(value,intervals["estimates"][k]["value"],atol=1e-10,rtol=0)
    answers=["answerable" if i["meta"]["answerable"] else "unanswerable" for i in items]
    models=[i["meta"]["model"] for i in items]
    bands=[context_band(n) for n in lengths]
    report=dict(protocol=info,overall=overall,bootstrap=intervals,
                context_token_quantiles=dict(zip(["min","p50","p95","max"],
                                                  np.percentile(lengths,[0,50,95,100]).tolist())),
                by_answerability=splits(items,rows,answers),by_model=splits(items,rows,models),
                by_context_tokens=splits(items,rows,bands),
                by_model_answerability=splits(items,rows,[m+"/"+a for m,a in zip(models,answers)]),
                by_length_answerability=splits(items,rows,[m+"/"+a for m,a in zip(bands,answers)]),
                contrasts=contrasts(items,rows),diagnostics=stages(items,rows,before,ungated))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save_cases(args.out,items,rows,lengths)
    save_groups(args.out,report)
    save_examples(args.out,items,rows,lengths)
    print(json.dumps(overall,indent=2))


if __name__=="__main__":
    main()
