"""Measure movement of highlights on unedited English benchmark responses."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_natural import FILES, validate
from scripts.report_move import MODELS, THRESHOLD, load_predictions, read, sha

SLICES = {
    "all": "Все ответы", "ragtruth": "RAGTruth QA", "ragognize": "RAGognize",
    "cuad": "CUAD", "techqa": "TechQA", "long": "Длинные документы CUAD и TechQA",
    "same_words": "Частоты слов и знаков сохранены во всех версиях",
    "common_clean": "Обе модели оставили исходный ответ без подсветки",
}
STORY = {
    "move": "Верно перенесена подсветка без лишних блоков",
    "target_move": "Верный перенос среди двух целевых блоков",
    "hit_both": "В обеих версиях задет нужный блок",
    "risk_move": "Больший средний p переместился между целевыми блоками",
    "own_rise": "У каждого целевого блока свой p выше при ошибке",
    "risk_top": "Ошибочный блок лидирует по p среди всех блоков в обеих версиях",
    "gate_both": "Gate открыт в обеих версиях",
    "thresholds_both": "Gate и top-k пройдены в обеих версиях",
    "clean": "Исходный ответ без подсветки",
    "dual": "При двух ошибках подсвечены ровно оба нужных блока",
    "all_four": "Все четыре версии верны",
}
SINGLE = {
    "exact": "Задет только ошибочный блок",
    "empty": "Ничего не подсвечено",
    "wrong": "Задеты только посторонние блоки",
    "both": "Задет ошибочный блок и хотя бы один посторонний",
    "hit": "Задет ошибочный блок",
    "miss": "Пропущен ошибочный блок",
    "extra": "Задет хотя бы один посторонний блок",
    "other_target": "Задет второй целевой блок, сейчас верный",
    "unrelated": "Задет блок вне двух целевых",
    "higher": "Средний p выше у ошибочного из двух целевых блоков",
    "highest": "Средний p у ошибочного блока выше, чем у всех остальных",
    "bad": "Средний p ошибочного блока",
    "good": "Средний p второго целевого блока",
    "gap": "Разность двух средних p",
    "coverage": "Доля подсвеченных символов ошибочного блока",
    "spill": "Доля подсвеченных символов остального ответа",
}


def blocks(case,p):
    """Only non-whitespace characters determine block hits, risk and coverage."""
    hit = set()
    for span in p["labels"]:
        hit.update(range(span["start"],span["end"]))
    scores,marked,sizes = [],[],[]
    for start,end in case["units"]:
        ix = [i for i in range(start,end) if not case["response"][i].isspace()]
        scores.append(mean(p["p"][i] for i in ix))
        marked.append(len(hit.intersection(ix)))
        sizes.append(len(ix))
    return {i for i,n in enumerate(marked) if n},scores,marked,sizes


def score(case,model,lookup):
    first,second = case["target"]
    target = {first,second}
    row = dict(id=case["id"],model=model,dataset=case["dataset"],units=len(case["units"]),
               words=len(case["response"].split()),first=first,second=second,
               same_words=int(all(case["same_words"])))
    outputs = []
    for v in range(4):
        pred = lookup[f"{case['id']}:{v}"]
        result = blocks(case,pred)
        outputs.append(result)
        hits,risks,_,_ = result
        row.update({f"{k}_{v}":pred[k] for k in ("g","topk","context_tokens")})
        row[f"blocks_{v}"] = " ".join(map(str,sorted(hits)))
        row[f"p1_{v}"],row[f"p2_{v}"] = risks[first],risks[second]
        row[f"max_other_{v}"] = max(x for i,x in enumerate(risks) if i not in target)
    single = {k:[] for k in SINGLE}
    for v,(j,k) in enumerate(((first,second),(second,first)),1):
        hits,p,marked,size = outputs[v]
        hit,extra = j in hits,bool(hits-{j})
        entry = dict(exact=hits=={j},empty=not hits,wrong=not hit and extra,both=hit and extra,
                     hit=hit,miss=not hit,extra=extra,other_target=k in hits,unrelated=bool(hits-target),
                     higher=p[j]>p[k],highest=p[j]>max(x for i,x in enumerate(p) if i!=j),
                     bad=p[j],good=p[k],gap=p[j]-p[k],coverage=marked[j]/size[j],
                     spill=(sum(marked)-marked[j])/(sum(size)-size[j]))
        for metric,value in entry.items():
            single[metric].append(value)
    story = dict(move=all(single["exact"]),hit_both=all(single["hit"]),
                 target_move=all(single["hit"]) and not any(single["other_target"]),
                 risk_move=all(single["higher"]),risk_top=all(single["highest"]),
                 own_rise=row["p1_1"]>row["p1_2"] and row["p2_2"]>row["p2_1"],
                 gate_both=min(row["g_1"],row["g_2"])>=THRESHOLD,
                 clean=not outputs[0][0],dual=outputs[3][0]==target)
    story["thresholds_both"] = story["gate_both"] and min(row["topk_1"],row["topk_2"])>=THRESHOLD
    story["all_four"] = story["move"] and story["clean"] and story["dual"]
    row.update({key:int(story[key]) for key in STORY})
    for key,vals in single.items():
        row[key]=sum(vals) if type(vals[0]) is bool else mean(vals)
    return row,{**{k:[v] for k,v in story.items()},**single}


def weights(datasets,draws,seed):
    """Keep the original dataset mix, resampling whole stories inside each dataset."""
    if not len(datasets) or draws<1:
        raise ValueError("Empty slice or nonpositive bootstrap draw count")
    rng = np.random.default_rng(seed)
    w = np.zeros((draws,len(datasets)),dtype=float)
    for name in sorted(set(datasets)):
        ids = np.flatnonzero(np.asarray(datasets)==name)
        n = len(ids)
        w[:,ids] = rng.multinomial(n,np.full(n,1/n),size=draws)
    return w


def summarize(metrics,datasets,draws,seed):
    w = weights(datasets,draws,seed)
    n = len(datasets)
    # Equal weight per story. Single-error metrics have two observations per story.
    means = np.stack([x.mean(axis=2) for x in metrics.values()],axis=-1)
    boot = (w @ means.reshape(n,-1)).reshape(draws,2,-1)/n
    out = dict(n=n,datasets=dict(Counter(datasets)),base={},mixed={},delta={},overlap={})
    for j,(key,x) in enumerate(metrics.items()):
        for m,model in enumerate((*MODELS,"delta")):
            if model=="delta":
                val = (means[:,1,j]-means[:,0,j]).mean()
                sample = boot[:,1,j]-boot[:,0,j]
            else:
                val = means[:,m,j].mean()
                sample = boot[:,m,j]
            info = dict(value=float(val),interval95=np.quantile(sample,[.025,.975]).tolist())
            if model!="delta" and x.dtype.kind=="b":
                info.update(count=int(x[:,m].sum()),total=int(x[:,m].size))
            out[model][key] = info
        if key in STORY:
            a,b = x[:,0,0],x[:,1,0]
            out["overlap"][key] = dict(both=int((a & b).sum()),base_only=int((a & ~b).sum()),
                                        mixed_only=int((~a & b).sum()),neither=int((~a & ~b).sum()))
    return out


def evaluate(cases,predictions,draws=10000,seed=13):
    rows,scores = [],[]
    for c in cases:
        pair = []
        for model in MODELS:
            row,out = score(c,model,predictions[model])
            rows.append(row)
            pair.append(out)
        scores.append(pair)
    metrics = {k:np.asarray([[x[k] for x in pair] for pair in scores]) for k in (*STORY,*SINGLE)}
    report = dict(draws=draws,seed=seed,threshold=THRESHOLD,slices={})
    data = [c["dataset"] for c in cases]
    include = {name:[k==name for k in data] for name in FILES}
    include.update(all=[True]*len(cases),long=[k in ("cuad","techqa") for k in data],
                   same_words=[all(c["same_words"]) for c in cases],
                   common_clean=metrics["clean"][:,:,0].all(axis=1))
    for key in SLICES:
        ids = np.flatnonzero(include[key])
        if len(ids):
            report["slices"][key] = summarize({k:x[ids] for k,x in metrics.items()},
                                              [data[i] for i in ids],draws,seed)
    return report,rows


def markdown(report):
    def fmt(x,signed=False):
        return (f"{x*100:+.2f}" if signed else f"{x*100:.2f}").replace(".",",")
    def stat(r):
        return (f"{r['count']}/{r['total']} · " if "count" in r else "")+fmt(r["value"])
    def ci(r,signed=False):
        return " … ".join(fmt(v,signed) for v in r["interval95"])
    lines = ["# Перенос подсветки в исходных ответах английских бенчмарков", "",
             "В каждом сюжете вопрос и ответ одинаковы во всех четырёх версиях. "
             "В исходном контексте ответ считается верным. Правки 1 и 2 создают ошибку в одном из двух "
             "целевых блоков ответа. Версия 3 объединяет обе правки. Подсветка засчитывается при любом "
             "пересечении по непробельному символу. Пороги Gate и top-k равны 0,5.", "",
             "Строгий перенос требует подсветить только ошибочный блок в обеих версиях с одной ошибкой. "
             "Перенос среди двух целевых блоков допускает подсветку других частей ответа. "
             "Простое попадание в обоих случаях допускает любые лишние выделения. "
             "Контроль с двумя ошибками требует подсветки обоих целевых блоков без остальных.", "",
             "Средний символьный риск p и покрытие считаем по непробельным символам до и после "
             "декодирования соответственно. Для переноса риска ошибочный блок должен каждый раз "
             "строго опережать второй целевой блок. Для роста собственного риска сравниваем оценки "
             "одного и того же блока в версиях 1 и 2. Покрытие сначала вычисляем отдельно для "
             "каждого ответа с одной ошибкой, затем усредняем.", "",
             "Срезы пересекаются. Длинные документы объединяют CUAD и TechQA по названию набора. "
             "Для сохранения слов проверяем одинаковые частоты слов, чисел и знаков во всех версиях. "
             "Последний срез отобран по прогнозам на исходной версии и служит только для диагностики.", "",
             "Доли и средние умножены на 100. Δ — Mixed минус RAGTruth, для долей в процентных пунктах. "
             f"95%-е интервалы получены парным бутстрепом ({report['draws']} повторов, seed {report['seed']}). "
             "Внутри каждого набора повторно выбирались целые сюжеты с возвращением. "
             "Модели и все версии одного сюжета оставались вместе. Нулевой разброс на малой выборке "
             "не гарантирует такого же результата на новых данных.", ""]
    def table(headers,rows):
        lines.extend(["","| "+" | ".join(headers)+" |", "| --- |"+" ---: |"*(len(headers)-1)])
        lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
        lines.append("")
    for name,s in report["slices"].items():
        lines.append(f"## {SLICES[name]} · N = {s['n']}")
        for title,metrics in (("Итог по сюжетам",STORY),("По версиям с одной ошибкой",SINGLE)):
            lines.extend(["","### "+title])
            if metrics is SINGLE:
                lines += ["","Первые четыре строки разделяют 2N ответов на взаимоисключающие исходы. "
                          "Остальные показатели могут пересекаться."]
            rows = []
            for key,caption in metrics.items():
                a,b,d = (s[m][key] for m in (*MODELS,"delta"))
                rows.append([caption,stat(a),ci(a),stat(b),ci(b),fmt(d["value"],True),ci(d,True)])
            table(["Показатель","RAGTruth","95% ДИ","Mixed","95% ДИ","Δ","95% ДИ для Δ"],rows)
        lines.append("### Совпадения по сюжетам")
        rows = []
        for key,v in s["overlap"].items():
            rows.append([STORY[key],v["both"],v["base_only"],v["mixed_only"],v["neither"]])
        table(["Успех","Обе","Только RAGTruth","Только Mixed","Ни одна"],rows)
    return "\n".join(lines)


def run(cases,run,out,draws=10000,seed=13,full=True):
    design = validate(read(cases),full)
    plan_hash = sha(cases)
    status = read(run/"status.json")
    if status["status"]!="complete" or status["spec"]["cases_sha256"]!=plan_hash:
        raise ValueError("Incomplete run or different set of cases")
    spec = status["spec"]
    if "thresholds" in spec and spec["thresholds"]!={"g_thr":THRESHOLD,"tau":THRESHOLD}:
        raise ValueError("Unexpected decoder thresholds")
    if "rows" in spec and spec["rows"]!=4*len(design):
        raise ValueError("Unexpected number of inputs")
    preds,hashes = {},{}
    # The shared loader only needs each ID and the length of the unmodified answer.
    expected = [dict(id=c["id"],claims=[c["response"]]) for c in design]
    for model in MODELS:
        info = status["completed"][model]
        for field,value in (("model",model),("plan_sha256",plan_hash),("smoke",False),("name","move")):
            if field in info and info[field]!=value:
                raise ValueError(f"{model}: wrong manifest field {field}")
        if (run/model/"complete.json").exists() and read(run/model/"complete.json")!=info:
            raise ValueError(f"{model}: mismatched completion records")
        preds[model],hashes[model] = load_predictions(run,model,expected,info)
    if (run/"lengths.json").exists():
        path = run/"lengths.json"
        lengths = read(path)
        if (lengths.keys()!=preds["base"].keys()
                or "lengths_sha256" in status and sha(path)!=status["lengths_sha256"]):
            raise ValueError("Inputs differ from preflight")
        for key,p in preds["base"].items():
            r = lengths[key]
            if (len(r)!=5 or r[:3]!=[key,p["tokens"],p["context_tokens"]]
                    or not 0<=r[3]<r[4]<=p["tokens"]):
                raise ValueError(f"{key}: lengths differ from preflight")
    for key,p in preds["base"].items():
        if any(p[k]!=preds["mixed"][key][k] for k in ("tokens","context_tokens")):
            raise ValueError(f"Different token counts for {key}")
    result,rows = evaluate(design,preds,draws,seed)
    result.update(cases_sha256=plan_hash,predictions_sha256=hashes)
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (out/"report.md").write_text(markdown(result),encoding="utf-8")
    with (out/"cases.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cases","run","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(**vars(parser.parse_args()))
