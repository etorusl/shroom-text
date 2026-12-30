"""Generate a readable gallery of actual spans and secondary coverage checks."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts import prepare_move as design
from scripts import report_move as stats


def marked(answer, labels):
    chunks, last = [],0
    for s in labels:
        a,b = s["start"],s["end"]
        chunks.extend([escape(answer[last:a]),"<strong>",escape(answer[a:b]),"</strong>"])
        last = b
    chunks.append(escape(answer[last:]))
    return "".join(chunks).replace("|","&#124;")


def indices(case):
    sentences, targets = [],[]
    offset = 0
    for claim,(_,value) in zip(case["claims"],case["links"][::2]):
        if claim.count(value)!=1:
            raise ValueError(f"{case['id']}: ambiguous value")
        full = {i+offset for i,ch in enumerate(claim) if not ch.isspace()}
        start = offset+claim.index(value)
        sentences.append(full)
        targets.append(full.intersection(range(start,start+len(value))))
        offset += len(claim)+1
    return sentences,targets


def coverage(cases,preds):
    """Post hoc diagnostics. Keep the primary overlap criterion unchanged."""
    summaries = {}
    for model,lookup in preds.items():
        hits,extras,whole_pairs,delta = 0,0,0,0
        correct_fraction,wrong_fraction,details = [],[],[]
        for c in cases:
            sentences,values = indices(c)
            pair,risks = [],[]
            for j in (0,1):
                key=f"{c['id']}:{j+1}"
                p=lookup[key]
                risks.append([mean(p["p"][i] for i in sorted(ids)) for ids in sentences])
                spans={i for s in p["labels"] for i in range(s["start"],s["end"])}
                missed = not bool(spans & values[j])
                extra = bool(spans & values[1-j])
                hits += int(not missed)
                extras += int(extra)
                pair.append(not (missed or extra))
                frac = len(spans & sentences[1-j])/len(sentences[1-j])
                wrong_fraction.append(len(spans & sentences[j])/len(sentences[j]))
                correct_fraction.append(frac)
                if frac>0 or missed:
                    details.append(dict(id=key,missing_value=missed,extra_value=extra,
                                        correct_claim_fraction=frac))
            whole_pairs+=int(all(pair))
            delta+=int(risks[0][0]>risks[1][0] and risks[1][1]>risks[0][1])
        summaries[model]=dict(n=len(cases),wrong_value_hits=hits,correct_value_hits=extras,
            both_directions_values=whole_pairs,same_claim_risk_rise_both=delta,
            wrong_claim_fraction=mean(wrong_fraction),correct_claim_fraction=mean(correct_fraction),
            more_than_half_correct=sum(v>.5 for v in correct_fraction),details=details)
    return summaries


def gallery(cases,preds):
    lines=["# Подсветка на всех 50 сюжетах", "",
           "[Выводы и методика](MOVE.md) · [Сводные таблицы](MOVE_TABLES.md)", "",
           "В каждом блоке вопрос и ответ неизменны. Для компактности из двух документов "
           "показаны только связи, которые определяют правильный ответ. Полужирным выделены реальные "
           "фрагменты модели с сохранением границ. У каждой модели сначала указан Gate. "
           "В столбце «Ошибка» приведено ожидаемое положение ошибки, а не прогноз.", ""]
    for c in cases:
        key = c["id"]
        answer = " ".join(c["claims"])
        lines += [f"## {key}", "", c["prompt"], "",
                  "| Ошибка | Данные документов | RAGTruth | Mixed |",
                  "| --- | --- | --- | --- |"]
        for v,desc in enumerate(("Нет","Первое","Второе","Оба")):
            links=[]
            for j in (0,1):
                code,value=c["links"][2*j+int(bool(v & (1<<j)))]
                links.append(f"{c['subjects'][2*j]} → {code} → {value}")
            cells=[desc,"<br>".join(links)]
            for m in stats.MODELS:
                p=preds[m][f"{key}:{v}"]
                cells.append(f"{p['g']:.3f}".replace(".",",")+"<br>"+marked(answer,p["labels"]))
            lines.append("| "+" | ".join(cells)+" |")
        lines.append("")
    return "\n".join(lines)


def run(cases,run,out):
    inputs=design.validate(stats.read(cases))
    status=stats.read(run/"status.json")
    if status["status"]!="complete" or status["spec"]["cases_sha256"]!=stats.sha(cases):
        raise ValueError("Inconsistent experiment")
    preds={m:stats.load_predictions(run,m,inputs,status["completed"][m])[0] for m in stats.MODELS}
    out.mkdir(exist_ok=True,parents=True)
    (out/"examples.md").write_text(gallery(inputs,preds),encoding="utf-8")
    (out/"coverage.json").write_text(json.dumps(coverage(inputs,preds),indent=2,allow_nan=False)+"\n",
                                     encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cases","run","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(**vars(parser.parse_args()))
