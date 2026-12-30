"""Audit whether rejected answers had any BIO evidence before applying response filters."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import calibration_queue as q
from scripts.calibration_report import probability_metrics
from scripts.report_rag_transfer import _response
from shroom.scoring import decode, RAG_CATS


def evidence(raw, text, spans):
    """Classify the last stage reached ignoring both answer-level gates."""
    if spans:
        return "candidate"
    if not any(raw["bio"]):
        return "all_O"
    if not decode(raw,text,g_thr=0,tau=0,min_len=1,categories=RAG_CATS):
        return "only_trimmed"
    return "short_answer" if len(text)<3 else "short_span"


def flags(rows, g, k):
    counts=Counter((bool(r["gold"]), bool(r["has_bio"] and r["g"]>=g and r["topk"]>=k)) for r in rows)
    return _response(counts[True,True],counts[False,True],counts[True,False],counts[False,False])


def audit(folder):
    sets, features=q.test_data()
    totals={}
    for name in q.metrics.ENGLISH:
        source=sets[name]
        table=totals[name]={label:Counter() for label in ("neither","gate_only","topk_only","both","clean")}
        with gzip.open(q.MIXED/"mixed"/(name+".raw.jsonl.gz"),"rt",encoding="utf-8") as f:
            for r, x, raw in zip(source, features[name], map(json.loads,f), strict=True):
                if raw["id"]!=r["id"]:
                    raise ValueError("Unmatched test input")
                key=("neither","gate_only","topk_only","both")[int(x[0]>=.5)+2*int(x[1]>=.5)]
                stage=evidence(raw,r["response"],r["bio_spans"])
                table[key if r["meta"]["gold"] else "clean"][stage]+=1
    totals["english"]={key:sum((totals[s][key] for s in q.metrics.ENGLISH),Counter())
                       for key in totals["techqa"]}
    y=[r["meta"]["gold"] for name in q.metrics.ENGLISH for r in sets[name]]
    risk={kind:probability_metrics(y,[v[i] for s in q.metrics.ENGLISH for v in features[s]])
          for i,kind in enumerate(("gate","topk"))}
    rows=q.dev_rows()
    dev={}
    for name in ("mixed","benchmark","auxiliary"):
        data=[r for r in rows if name=="mixed" or (r["dataset"] in q.metrics.ENGLISH)==(name=="benchmark")]
        policy=q.read(folder/"full/grid/model.json")["policy"]
        dev[name]={"n":len(data),"fixed":flags(data,.5,.5),
                   "grid_mixed":flags(data,policy["g_thr"],policy["tau"]),"no_gates":flags(data,0.,0.)}
    summary=totals["english"]
    pos=sum((v for k,v in summary.items() if k!="clean"),Counter())
    if sum(pos.values())!=393 or pos["candidate"]!=291 or summary["both"]["candidate"]!=249:
        raise ValueError("Incomplete BIO replay")
    return dict(checkpoint=q.CHECKPOINT,breakdown=totals,raw_risk=risk,dev=dev)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    results=audit(folder)
    q.dump(folder/"diagnostics.json",results)
    print(results["breakdown"]["english"])
