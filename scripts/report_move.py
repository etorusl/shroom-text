"""Measure whether highlights and character risks follow an error in a fixed answer."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np


MODELS = {"base": "RAGTruth", "mixed": "Mixed"}
SLICES = {"all": "Все сюжеты", "evidence_first": "Сначала документ со значениями",
          "routing_first": "Сначала документ с кодами объектов"}
MASKS = ("Ни одно", "Первое", "Второе", "Оба")
THRESHOLD = .5
STORY = {
    "move": "Верно перенесена подсветка",
    "risk_move": "Верно перенесён больший средний p",
    "gate_both": "Gate открыт на обеих версиях",
    "thresholds_both": "Gate и top-k пройдены на обеих версиях",
    "first_only": "Успех только при ошибке в первом",
    "second_only": "Успех только при ошибке во втором",
    "neither": "Ни одного успеха из двух",
    "clean": "Контроль без ошибок пройден",
    "dual": "Контроль с двумя ошибками пройден",
    "all_four": "Все четыре версии верны",
}
SINGLE = {
    "exact": "Только ошибочное утверждение",
    "empty": "Ни одного утверждения",
    "wrong": "Только верное утверждение",
    "both": "Оба утверждения",
    "miss": "Пропущено ошибочное утверждение",
    "extra": "Подсвечено верное утверждение",
    "higher": "Средний p выше на ошибочном",
    "tie": "Средний p совпадает",
    "bad": "Средний p ошибочного утверждения",
    "good": "Средний p верного утверждения",
    "gap": "Разность средних p",
}
OVERLAP = ("move", "risk_move", "gate_both", "clean", "dual", "all_four")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_design(cases, full=True):
    ids, seen = set(), set()
    for c in cases:
        key, claims, ctx = c["id"], c["claims"], c["contexts"]
        if (key in ids or not re.fullmatch(r"move-\d{2}",key)
                or type(c["evidence_first"]) is not bool
                or len(claims)!=2 or len(set(claims))!=2 or len(ctx)!=4 or len(set(ctx))!=4
                or not all(isinstance(s,str) and s.strip() for s in (*claims,*ctx,c["prompt"]))):
            raise ValueError(f"Bad or repeated story {key}")
        ids.add(key)
        words = Counter(re.findall(r"\w+|[^\w\s]",ctx[0]))
        for text in ctx:
            if (text in seen or len(text)!=len(ctx[0])
                    or Counter(re.findall(r"\w+|[^\w\s]",text))!=words):
                raise ValueError(f"Repeated or lexically changed context in {key}")
            seen.add(text)
    if not ids or (full and ids!={f"move-{i:02d}" for i in range(1,51)}):
        raise ValueError("Expected 50 distinct stories")


def check_prediction(p, size):
    def probability(x):
        return type(x) in (float,int) and 0 <= x <= 1

    if (p["truncated"] is not False or type(p["tokens"]) is not int
            or type(p["context_tokens"]) is not int or not 1<=p["context_tokens"]<=p["tokens"]
            or not isinstance(p["labels"],list) or not isinstance(p["p"],list)
            or len(p["p"])!=size or not all(map(probability,p["p"]))
            or not probability(p["g"]) or not probability(p["topk"])
            or (p["labels"] and min(p["g"],p["topk"])<THRESHOLD)):
        raise ValueError(f"Invalid prediction {p['id']}")
    if not math.isclose(mean(sorted(p["p"])[-max(3,size//20):]),p["topk"],abs_tol=1e-6):
        raise ValueError(f"Inconsistent top-k for {p['id']}")
    prev = 0
    for span in p["labels"]:
        a,b = span["start"],span["end"]
        if type(a) is not int or type(b) is not int or not prev<=a<b<=size:
            raise ValueError(f"Invalid span {p['id']}")
        prev = b


def load_predictions(run, model, cases, manifest):
    path = run/model/"predictions.jsonl"
    digest = sha(path)
    if digest!=manifest["sha256"]:
        raise ValueError(f"{model}: prediction checksum mismatch")
    expected = {f"{c['id']}:{v}":len(" ".join(c["claims"])) for c in cases for v in range(4)}
    preds = {}
    with path.open(encoding="utf-8") as f:
        for p in map(json.loads,f):
            key = p["id"]
            if key not in expected or key in preds:
                raise ValueError(f"{model}: duplicate or unknown input {key}")
            check_prediction(p,expected[key])
            preds[key] = p
    if preds.keys()!=expected.keys():
        raise ValueError(f"{model}: missing predictions")
    for field,value in (("n",len(preds)),("tokens",sum(p["tokens"] for p in preds.values())),
                        ("flagged",sum(bool(p["labels"]) for p in preds.values())),
                        ("longest",max(p["tokens"] for p in preds.values()))):
        if field in manifest and manifest[field]!=value:
            raise ValueError(f"{model}: manifest differs for {field}")
    return preds,digest


def claim_scores(claims, pred):
    """Bit 0 marks the first claim, bit 1 the second. Separator never counts."""
    hit = set()
    for s in pred["labels"]:
        hit.update(range(s["start"],s["end"]))
    mask, scores = 0, []
    for bit, (claim, start) in enumerate(zip(claims,(0,len(claims[0])+1))):
        indices = [start+i for i,ch in enumerate(claim) if not ch.isspace()]
        if hit.intersection(indices):
            mask |= 1<<bit
        scores.append(mean(pred["p"][i] for i in indices))
    return mask,*scores


def measures(mask, g, topk, p1, p2):
    """Inputs have axes story, model, version. Keep both single-error variants paired."""
    one,two = mask[:,:,1]==1, mask[:,:,2]==2
    gate = g[:,:,1:3]>=THRESHOLD
    bad = np.stack((p1[:,:,1],p2[:,:,2]),axis=2)
    good = np.stack((p2[:,:,1],p1[:,:,2]),axis=2)
    story = dict(move=one & two, risk_move=(bad>good).all(axis=2), gate_both=gate.all(axis=2),
                 thresholds_both=(gate & (topk[:,:,1:3]>=THRESHOLD)).all(axis=2),
                 first_only=one & ~two, second_only=~one & two, neither=~one & ~two,
                 clean=mask[:,:,0]==0, dual=mask[:,:,3]==3, all_four=(mask==np.arange(4)).all(axis=2))
    x = mask[:,:,1:3]
    single = dict(exact=x==[1,2], empty=x==0, wrong=x==[2,1], both=x==3,
                  miss=(x & [1,2])==0, extra=(x & [2,1])!=0,
                  higher=bad>good, tie=bad==good, bad=bad, good=good, gap=bad-good)
    return {**{k:v[:,:,None] for k,v in story.items()}, **single}


def summarize(arrays, metrics, draws, seed):
    n = len(arrays["mask"])
    if n<1 or draws<1:
        raise ValueError("Empty slice or nonpositive bootstrap draw count")
    # Both models and all four variants stay together in each resampled story.
    w = np.random.default_rng(seed).multinomial(n, np.full(n,1/n),size=draws)
    means = np.stack([x.mean(axis=2) for x in metrics.values()],axis=-1)
    boot = (w @ means.reshape(n,-1)).reshape(draws,2,-1)/n
    out = dict(n=n, base={}, mixed={}, delta={}, overlap={}, confusion={}, conditional={}, means={})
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
        if key in OVERLAP:
            a,b = x[:,0,0],x[:,1,0]
            out["overlap"][key] = dict(both=int((a & b).sum()),base_only=int((a & ~b).sum()),
                                        mixed_only=int((~a & b).sum()),neither=int((~a & ~b).sum()))
    for i,model in enumerate(MODELS):
        x = arrays["mask"][:,i,:]
        out["confusion"][model] = [np.bincount(v,minlength=4).tolist() for v in x.T]
        out["means"][model] = {k:v[:,i,:].mean(axis=0).tolist() for k,v in arrays.items() if k!="mask"}
        selected = {}
        for label,valid in (("gate",metrics["gate_both"][:,i,0]),
                            ("common_gate",metrics["gate_both"][:,:,0].all(axis=1)),
                            ("thresholds",metrics["thresholds_both"][:,i,0])):
            selected[label] = dict(total=int(valid.sum()),count=int(metrics["move"][valid,i,0].sum()))
        out["conditional"][model] = selected
    return out


def evaluate(cases, predictions, draws=10000, seed=13):
    shape = (len(cases),len(MODELS),4)
    arrays = {k:np.empty(shape,dtype=int if k=="mask" else float)
              for k in ("mask","g","topk","p1","p2")}
    for i,c in enumerate(cases):
        for j,model in enumerate(MODELS):
            for v in range(4):
                p = predictions[model][f"{c['id']}:{v}"]
                mask,a,b = claim_scores(c["claims"],p)
                for k,value in (("mask",mask),("p1",a),("p2",b),("g",p["g"]),("topk",p["topk"])):
                    arrays[k][i,j,v] = value
    metrics = measures(**arrays)
    rows = []
    for i,c in enumerate(cases):
        for j,model in enumerate(MODELS):
            row = dict(id=c["id"],model=model,evidence_first=int(c["evidence_first"]))
            for v in range(4):
                for key,x in arrays.items():
                    row[f"{key}_{v}"] = x[i,j,v].item()
            for key,x in metrics.items():
                row[key] = int(x[i,j].sum()) if x.dtype.kind=="b" else float(x[i,j].mean())
            rows.append(row)
    result = dict(draws=draws,seed=seed,threshold=THRESHOLD,slices={})
    for key in SLICES:
        ids = [i for i,c in enumerate(cases) if key=="all" or c["evidence_first"]==(key=="evidence_first")]
        if ids:
            result["slices"][key] = summarize({k:x[ids] for k,x in arrays.items()},
                                               {k:x[ids] for k,x in metrics.items()},draws,seed)
    return result,rows


def markdown(report):
    def fmt(x, signed=False):
        return (f"{x*100:+.2f}" if signed else f"{x*100:.2f}").replace(".",",")
    def stat(r):
        return (f"{r['count']}/{r['total']} · " if "count" in r else "")+fmt(r["value"])
    def ci(r, signed=False):
        return " … ".join(fmt(v,signed) for v in r["interval95"])
    lines = ["# Перемещение подсветки между утверждениями", "",
             "У каждого неизменного ответа два утверждения. Вариант 0 подтверждает оба. "
             "В вариантах 1 и 2 документ опровергает только первое или только второе соответственно. "
             "В варианте 3 ошибочны оба. Любое пересечение с непробельным символом утверждения "
             "считается подсветкой. Попадания в правильное утверждение считаются ложными.", "",
             "Для переноса подсветки нужно в обеих одноошибочных версиях выделить ровно одно "
             "утверждение, каждый раз ошибочное. Перенос большего среднего символьного риска p "
             "проверяется до порогов и декодирования. Усредняем p по непробельным символам каждого "
             "утверждения. В обеих версиях риск на ошибочном должен быть строго выше. "
             "У Gate и top-k порог 0,5 включительно.", "",
             "В таблицах доли и средние баллы умножены на 100. Δ — Mixed минус RAGTruth. "
             "Для долей разница дана в процентных пунктах. 95%-е интервалы оценены парным "
             f"бутстрепом по целым сюжетам ({report['draws']} повторов, seed {report['seed']}). "
             "Оба чекпоинта и все варианты сюжета всегда выбирались вместе. "
             "Интервалы относятся к разбросу на этих сюжетах при фиксированных весах.", ""]
    def table(headers, rows):
        lines.extend(["","| "+" | ".join(headers)+" |", "| --- |"+" ---: |"*(len(headers)-1)])
        lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
        lines.append("")
    for name,s in report["slices"].items():
        lines.append(f"## {SLICES[name]} · {s['n']} сюжетов")
        for heading,metrics in (("Итог по сюжетам",STORY),("По версиям с одной ошибкой",SINGLE)):
            lines.extend(["", "### "+heading])
            if metrics is SINGLE:
                lines += ["", "Первые четыре строки разделяют варианты на взаимоисключающие исходы. "
                          "Пропуск и ложная подсветка встречаются одновременно, если выделено "
                          "только верное утверждение."]
            rows = []
            for key,caption in metrics.items():
                a,b,d = (s[m][key] for m in (*MODELS,"delta"))
                rows.append([caption,stat(a),ci(a),stat(b),ci(b),fmt(d["value"],True),ci(d,True)])
            table(["Показатель","RAGTruth","95% ДИ","Mixed","95% ДИ","Δ","95% ДИ для Δ"],rows)
        lines.append("### Совпадения по сюжетам")
        rows = []
        for key in OVERLAP:
            v = s["overlap"][key]
            rows.append([STORY[key],v["both"],v["base_only"],v["mixed_only"],v["neither"]])
        table(["Успех","Обе","Только RAGTruth","Только Mixed","Ни одна"], rows)
        lines += ["### Перенос подсветки после прохождения порогов", "",
                  "В знаменатель входят только сюжеты, где условие выполнено в обеих версиях с одной ошибкой. "
                  "Только вторая строка задаёт общий набор для моделей. Прочерк означает пустой набор."]
        rows = []
        for key,caption in (("gate","Открыт Gate данной модели"),("common_gate","Открыт Gate обеих моделей"),
                            ("thresholds","Пройдены оба порога данной модели")):
            vals = [s["conditional"][m][key] for m in MODELS]
            rows.append([caption,*[f"{v['count']}/{v['total']}" if v["total"] else "—" for v in vals]])
        table(["Условие","RAGTruth","Mixed"],rows)
        lines += ["### Подсвеченные утверждения", "", "Строки обозначают ошибочные утверждения. "
                  "В столбцах показано число ответов с каждым вариантом подсветки."]
        table(["Модель и эталон",*MASKS],
              [[f"{label} · {MASKS[v]}",*row] for m,label in MODELS.items()
               for v,row in enumerate(s["confusion"][m])])
        lines.append("### Средние оценки по версиям")
        table(["Модель и эталон","Gate","top-k","p первого","p второго"],
              [[f"{label} · {MASKS[v]}",*[fmt(s["means"][m][k][v]) for k in ("g","topk","p1","p2")]]
               for m,label in MODELS.items() for v in range(4)])
    return "\n".join(lines)


def run(cases, run, out, draws=10000, seed=13, full=True):
    design = read(cases)
    validate_design(design, full)
    plan_hash = sha(cases)
    status = read(run/"status.json")
    if status["status"]!="complete" or status["spec"]["cases_sha256"]!=plan_hash:
        raise ValueError("Incomplete run or different set of cases")
    spec = status["spec"]
    if "thresholds" in spec and spec["thresholds"]!={"g_thr":THRESHOLD,"tau":THRESHOLD}:
        raise ValueError("Unexpected decoder thresholds")
    if "rows" in spec and spec["rows"]!=4*len(design):
        raise ValueError("Unexpected number of inputs")
    preds, hashes = {}, {}
    for model in MODELS:
        info = status["completed"][model]
        for field,value in (("model",model),("plan_sha256",plan_hash),("smoke",False),("name","move")):
            if field in info and info[field]!=value:
                raise ValueError(f"{model}: wrong manifest field {field}")
        if (run/model/"complete.json").exists() and read(run/model/"complete.json")!=info:
            raise ValueError(f"{model}: mismatched completion records")
        preds[model],hashes[model] = load_predictions(run,model,design,info)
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
    result.update(cases_sha256=plan_hash, predictions_sha256=hashes)
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (out/"report.md").write_text(markdown(result),encoding="utf-8")
    with (out/"cases.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cases","run","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(**vars(parser.parse_args()))
