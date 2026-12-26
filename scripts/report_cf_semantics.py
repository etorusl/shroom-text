"""Paired, story-level evaluation of two frozen RAG detectors on controlled edits."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


MODELS = ("base", "mixed")
FAMILIES = {"numbers": "Числа", "timeline": "Хронология",
            "roles": "Роли", "links": "Связь документов"}
SLICES = {"all": "Все", **FAMILIES, "real": "Исходные тексты TRIVIA+",
          "synthetic": "Авторские тексты"}
STAGES = {"final": "Итоговая подсветка", "gate": "Gate при пороге 0,5"}
METRICS = {
    "pairs": "Правильные переключения",
    "strict": "Обе пары · 4 из 4",
    "strict_neutral": "С нейтральной правкой · 8 из 8",
    "strict_paraphrase": "Только перефразирование · 4 из 4",
    "strict_all": "Все условия · 12 из 12",
    "neutral_flips": "Смена при нейтральной правке",
    "paraphrase_flips": "Смена при перефразировании",
    "false_positive": "Отмечено верных ответов",
    "true_positive": "Отмечено ошибочных ответов",
}
SCORES = {"higher": "Gate выше на ошибке", "both_higher": "Gate выше в обеих парах",
          "tie": "Gate совпал", "supported": "Средний Gate на верных",
          "unsupported": "Средний Gate на ошибках", "gap": "Разница средних Gate",
          "neutral_abs": "Модуль сдвига Gate при нейтральной правке",
          "paraphrase_abs": "Модуль сдвига Gate при перефразировании"}
MATRIX = ("pairs", "strict", "strict_neutral", "strict_all")
DEMO = "demo-3144"
THRESHOLD = .5
# Position order is 0A, 0B, 1A, 1B, 2A, 2B, ... . The last two contexts
# reuse variants 0 and 1 while changing only the wording of the question.
CELLS = [(v, a) for v in range(6) for a in range(2)]
SUPPORTED = np.array([a == v % 2 for v, a in CELLS])


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def uid(case, v, a):
    return f"{case['id']}:{v}:{a}"


def validate_design(cases, full=True):
    ids, inputs = set(), set()
    for c in cases:
        key = c["id"]
        demo = c["family"] == "demo"
        if (key in ids or not re.fullmatch(r"[a-z0-9-]+", key) or (key == DEMO) != demo
                or (not demo and c["family"] not in FAMILIES)):
            raise ValueError(f"Bad case ID or family: {key}")
        ids.add(key)
        contexts, answers = c["contexts"], c["answers"]
        if (len(contexts) != 4 or len(set(contexts)) != 4 or len(answers) != 2
                or len(set(answers)) != 2 or not all(isinstance(s, str) and s.strip()
                    for s in (*contexts, *answers, c["prompt"], c["paraphrase"], c["source"]))
                or c["prompt"] == c["paraphrase"]):
            raise ValueError(f"Invalid design for {key}")
        def bag(text):
            return len(text), Counter(re.findall(r"\w+|[^\w\s]", text))
        signature = bag(contexts[0])
        if any(bag(text) != signature for text in contexts[1:]):
            raise ValueError(f"Word content or length changed: {key}")
        for v, a in CELLS:
            triple = (c["prompt"] if v < 4 else c["paraphrase"], contexts[v if v < 4 else v-4], answers[a])
            if triple in inputs:
                raise ValueError(f"Repeated input for {key}")
            inputs.add(triple)
    if full and Counter(c["family"] for c in cases) != {**dict.fromkeys(FAMILIES, 25), "demo": 1}:
        raise ValueError("Expected 25 cases per family and one excluded demo")
    if len(cases) <= int(DEMO in ids):
        raise ValueError("No main cases")


def load_predictions(folder, model, cases, plan_hash):
    path = folder / "predictions.jsonl"
    info = read(folder/"complete.json")
    expected = {uid(c,v,a): len(c["answers"][a]) for c in cases for v,a in CELLS}
    digest = sha(path)
    if (info["model"] != model or info["name"] != "semantic" or info["smoke"] is not False
            or info["sha256"] != digest or info["plan_sha256"] != plan_hash or info["n"] != len(expected)):
        raise ValueError(f"{model}: prediction manifest or checksum mismatch")
    preds = {}
    with path.open(encoding="utf-8") as f:
        for p in map(json.loads,f):
            key = p["id"]
            if key not in expected or key in preds:
                raise ValueError(f"{model}: unknown or duplicate ID {key}")
            if (p["truncated"] is not False or any(type(p[k]) is not int for k in ("tokens","context_tokens"))
                    or not 1 <= p["context_tokens"] <= p["tokens"]
                    or any(type(p[k]) not in (float,int) or not 0 <= p[k] <= 1 for k in ("g","topk"))
                    or not isinstance(p["labels"],list)
                    or (p["labels"] and min(p["g"],p["topk"]) < THRESHOLD)):
                raise ValueError(f"{model}: invalid prediction {key}")
            prev = 0
            for span in p["labels"]:
                i,j = span["start"],span["end"]
                if type(i) is not int or type(j) is not int or not prev <= i < j <= expected[key]:
                    raise ValueError(f"{model}: bad boundaries {key}")
                prev = j
            preds[key] = p
    if preds.keys() != expected.keys():
        raise ValueError(f"{model}: missing predictions")
    for field, value in (("longest", max(p["tokens"] for p in preds.values())),
                         ("tokens", sum(p["tokens"] for p in preds.values())),
                         ("flagged", sum(bool(p["labels"]) for p in preds.values()))):
        if field in info and info[field] != value:
            raise ValueError(f"{model}: inconsistent {field}")
    if "mean_gate" in info and not math.isclose(info["mean_gate"], np.mean([p["g"] for p in preds.values()]),
                                               abs_tol=1e-10):
        raise ValueError(f"{model}: inconsistent mean_gate")
    for c in cases:
        for v in range(4):
            group = [preds[uid(c,w,a)] for w,a in CELLS if (w if w<4 else w-4)==v]
            if len({p["context_tokens"] for p in group}) != 1:
                raise ValueError(f"{model}: inconsistent document length")
    return preds,digest


def decision_measures(flags):
    """Boolean input and per-story observations, shape [story, model, cell]."""
    correct = flags != SUPPORTED
    primary = flags[:,:,:4]
    # Compare for a fixed answer: correct in one context and incorrect in the other.
    good, bad = primary[:,:,[0,3]], primary[:,:,[2,1]]
    both = correct[:,:,:4].all(axis=2,keepdims=True)
    return {
        "pairs": ~good & bad, "strict": both,
        "strict_neutral": correct[:,:,:8].all(axis=2,keepdims=True),
        "strict_paraphrase": correct[:,:,8:].all(axis=2,keepdims=True),
        "strict_all": correct.all(axis=2,keepdims=True),
        "neutral_flips": primary != flags[:,:,4:8],
        "paraphrase_flips": primary != flags[:,:,8:],
        "false_positive": good, "true_positive": bad,
        "always_flag": good & bad, "never_flag": ~good & ~bad, "reversed": good & ~bad,
    }


def score_measures(g):
    good,bad = g[:,:,[0,3]],g[:,:,[2,1]]
    return {"higher": bad>good, "both_higher": (bad>good).all(axis=2,keepdims=True),
            "tie": bad==good, "supported": good, "unsupported": bad, "gap": bad-good,
            "neutral_abs": abs(g[:,:,:4]-g[:,:,4:8]), "paraphrase_abs": abs(g[:,:,:4]-g[:,:,8:])}


def paired_weights(families, draws, seed):
    """Keep both candidate answers, all variants and the two models together."""
    if draws < 1:
        raise ValueError("Bootstrap draw count must be positive")
    rng = np.random.default_rng(seed)
    w = np.zeros((draws,len(families)), dtype=np.float64)
    for family in FAMILIES:
        idx = np.flatnonzero(families == family)
        if len(idx):
            w[:,idx] = rng.multinomial(len(idx), np.full(len(idx),1/len(idx)), size=draws)
    if not np.all(w.sum(axis=1) == len(families)):
        raise ValueError("Unexpected stratum")
    return w/len(families)


def summarize(values, weights):
    # All observations of the same metric have identical denominators per story.
    means = np.stack([array.mean(axis=2) for array in values.values()],axis=-1)
    draws = (weights @ means.reshape(len(means),-1)).reshape(len(weights),2,-1)
    point = means.mean(axis=0)
    out = {k:{} for k in (*MODELS, "delta", "overlap")}
    for j,key in enumerate(values):
        x = values[key]
        for i,k in enumerate((*MODELS,"delta")):
            value = point[i,j] if i<2 else point[1,j]-point[0,j]
            sample = draws[:,i,j] if i<2 else draws[:,1,j]-draws[:,0,j]
            r = dict(value=float(value),interval95=np.quantile(sample,[.025,.975]).tolist())
            if i<2 and x.dtype.kind=="b":
                r.update(count=int(x[:,i].sum()),total=int(x[:,i].size))
            out[k][key] = r
        if key in MATRIX:
            l,r = x[:,0],x[:,1]
            out["overlap"][key] = dict(both=int((l&r).sum()),base_only=int((l&~r).sum()),
                                        mixed_only=int((~l&r).sum()),neither=int((~l&~r).sum()))
    return out


def evaluate(cases, preds, draws=10000, seed=13):
    values = {}
    for key in ("g","topk","labels"):
        values[key] = np.asarray([[[bool(p[key]) if key=="labels" else float(p[key])
                                    for p in (preds[m][uid(c,v,a)] for v,a in CELLS)]
                                   for m in MODELS] for c in cases])
    g = values["g"]
    arrays = {"final":decision_measures(values["labels"]),
              "gate":decision_measures(g>=THRESHOLD),"scores":score_measures(g)}
    csv_rows, demo = [], []
    for i,c in enumerate(cases):
        for j,m in enumerate(MODELS):
            row=dict(id=c["id"],model=m)
            for k,(v,a) in enumerate(CELLS):
                for key,code in (("g","g"),("topk","topk"),("labels","flag")):
                    row[f"{code}_{v}{a}"] = (int if key=="labels" else float)(values[key][i,j,k])
            for stage,metrics in arrays.items():
                for label,x in metrics.items():
                    row[stage+"_"+label] = int(x[i,j].sum()) if x.dtype.kind=="b" else float(x[i,j].mean())
            csv_rows.append(row)
            if c["family"]=="demo":
                demo.append(row)
    slices = {}
    for key in SLICES:
        ids = [i for i,c in enumerate(cases) if c["family"]!="demo" and
               (key=="all" or c["family"]==key or key==("synthetic" if c["source"]=="synthetic" else "real"))]
        if not ids:
            continue
        families = np.array([cases[i]["family"] for i in ids])
        weights = paired_weights(families,draws,seed)
        slices[key] = dict(n=len(ids), **{stage:summarize({k:v[ids] for k,v in x.items()},weights)
                                          for stage,x in arrays.items()})
    return dict(draws=draws,seed=seed,threshold=THRESHOLD,slices=slices,demo=demo),csv_rows


def markdown(report):
    def fmt(x, signed=False):
        return (f"{100*x:+.2f}" if signed else f"{100*x:.2f}").replace(".",",")
    def stat(r):
        return (f"{r['count']}/{r['total']} · " if "count" in r else "")+fmt(r["value"])
    def ci(r, signed=False):
        return " … ".join(fmt(v,signed) for v in r["interval95"])
    lines = ["# Контрфактическая проверка с сохранением слов", "",
             "RAGTruth — исходный детектор. Mixed — чекпоинт после смешанного дообучения. "
             "Основная пара содержит один вопрос, один и тот же ответ и две версии документа. "
             "Правка меняет правильный ответ с A на B. В паре успешны только два верных решения одновременно. "
             "В каждом сюжете проверяются два ответа, то есть две зависимые пары.", "",
             "Строгий зачёт требует всех четырёх верных решений. Следующий критерий добавляет четыре "
             "решения после нейтральной перестановки. Последний требует также четырёх верных решений "
             "при перефразировании вопроса. Вариант «Только перефразирование» проверяет четыре "
             "перефразированные ячейки независимо от исходных. Показатель смены решения при нейтральной "
             "правке или перефразировании сравнивает каждую из четырёх ячеек с исходной. Меньше смен лучше. "
             "Стабильное ошибочное решение тоже даёт ноль смен.", "",
             "Итоговый флаг означает, что есть хотя бы одна подсветка. Gate и top-k используют порог 0,5. "
             "Средние баллы и доли умножены на 100. Δ — Mixed минус RAGTruth в процентных пунктах для долей. "
             "В строках с долями перед оценкой показано число событий и знаменатель.", "",
             f"95%-е интервалы получены парным бутстрепом по сюжетам внутри каждого семейства "
             f"({report['draws']} повторов, seed {report['seed']}). Обе модели, оба ответа и все версии "
             "документов входят в выборку вместе. Интервалы отражают разброс на этой подборке при фиксированных "
             "весах. Исходные тексты и авторские сюжеты представляют разные задачи. Различия между ними "
             "могут объясняться и типом задачи.", ""]
    def table(headers, rows):
        lines.extend(["", "| "+" | ".join(headers)+" |", "| --- |"+" ---: |"*(len(headers)-1)])
        lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
        lines.append("")
    for name,s in report["slices"].items():
        lines.append(f"## {SLICES[name]} · {s['n']} сюжетов")
        for stage,caption in {**STAGES, "scores":"Непрерывная оценка Gate"}.items():
            lines.append("### "+caption)
            x = s[stage]
            rows = []
            for metric,label in (SCORES if stage=="scores" else METRICS).items():
                a,b,d = (x[t][metric] for t in (*MODELS,"delta"))
                rows.append([label,stat(a),ci(a),stat(b),ci(b),fmt(d["value"],True),ci(d,True)])
            table(["Показатель","RAGTruth","95% ДИ","Mixed","95% ДИ","Δ","95% ДИ для Δ"],rows)
        lines.append("### Исходы на основных парах")
        rows = []
        for stage,caption in STAGES.items():
            for m,model in zip(MODELS,("RAGTruth","Mixed")):
                rows.append([caption+" · "+model,*[s[stage][m][k]["count"] for k in
                             ("pairs","always_flag","never_flag","reversed")]])
        table(["Оценка","Верное переключение","Оба отмечены","Оба без флага","Обратное переключение"],rows)
        rows = []
        for stage,caption in STAGES.items():
            for k in MATRIX:
                m=s[stage]["overlap"][k]
                rows.append([caption+" · "+METRICS[k],m["both"],m["base_only"],m["mixed_only"],m["neither"]])
        table(["Совпадение успехов","Обе","Только RAGTruth","Только Mixed","Ни одна"],rows)
    if report["demo"]:
        lines += ["## Демонстрация вне основной выборки", "",
                  "Вопрос о самом дальнем филд-голе. Ответ A — Matt Prater, ответ B — Alex Henery. "
                  "В каждом столбце модели сначала указан Gate по шкале от 0 до 1, затем итоговый флаг "
                  "ошибки (1 — есть подсветка, 0 — нет). Пример был выбран после просмотра прежних ответов "
                  "и исключён из всех сводных чисел."]
        rows=[]
        for v,label in enumerate(("Исходный","Смена факта","Нейтральный","Смена факта и нейтральная правка",
                                  "Другой вопрос с тем же смыслом","Другой вопрос и смена факта")):
            for a in range(2):
                k=f"{v}{a}"
                scores=[f"{r['g_'+k]:.4f}".replace(".",",")+" / "+str(r["flag_"+k]) for r in report["demo"]]
                rows.append([label,"AB"[a],int(v%2!=a),*scores])
        table(["Версия","Ответ","Ожидаемый флаг","RAGTruth","Mixed"],rows)
    return "\n".join(lines)


def run(cases, run, out, draws=10000, seed=13, full=True):
    design = read(cases)
    validate_design(design,full)
    plan_hash = sha(cases)
    preds, hashes = {}, {}
    for m in MODELS:
        preds[m],hashes[m] = load_predictions(run/m,m,design,plan_hash)
    dims = {k:(p["tokens"],p["context_tokens"]) for k,p in preds["base"].items()}
    if dims != {k:(p["tokens"],p["context_tokens"]) for k,p in preds["mixed"].items()}:
        raise ValueError("Input lengths differ between checkpoints")
    if (run/"lengths.json").exists():
        lengths=read(run/"lengths.json")
        if lengths.keys() != dims.keys() or any(
                len(row)!=5 or row[0]!=k or tuple(row[1:3])!=dims[k]
                or not 0<=row[3]<row[4]<=row[1] for k,row in lengths.items()):
            raise ValueError("Lengths differ from preflight")
    result, csv_rows = evaluate(design,preds,draws,seed)
    result.update(plan_sha256=plan_hash, predictions_sha256=hashes)
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (out/"report.md").write_text(markdown(result),encoding="utf-8")
    with (out/"cases.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=csv_rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cases","run","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(**vars(parser.parse_args()))
