"""Threshold-free lexical controls, Gate discrimination and decision stability."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import report_cf_semantics as cf
from scripts.prepare_cf_semantics import validate

RULES = {
    "bag": "Слова вопроса и ответа во всём контексте",
    "phrase": "Точная фраза ответа во всём контексте",
    "words": "Слова вопроса и ответа",
    "a2": "Биграммы слов ответа",
    "a3": "Триграммы символов ответа",
    "qa2": "Биграммы слов вопроса и ответа",
    "qa3": "Триграммы символов вопроса и ответа",
    "base": "Gate RAGTruth",
    "mixed": "Gate Mixed",
}


def features(text, kind):
    text = " ".join(text.casefold().split())
    seq = text if kind == "3" else re.findall(r"\w+", text)
    width = int(kind)
    return Counter(tuple(seq[i:i+width]) for i in range(len(seq)-width+1))


def dice(left, right):
    den = sum(left.values()) + sum(right.values())
    return 2 * sum((left & right).values()) / den if den else 0.


def risks(document, question, answer):
    """Higher score indicates less support. No fitted parameters or thresholds."""
    qa = question + " " + answer
    parts = [s for s in re.split(r"(?<=[.!?])\s+|\n+", document) if s.strip()]
    scores = {"bag": 1-dice(features(qa,"1"), features(document,"1")),
              "phrase": float(answer.casefold() not in document.casefold())}
    for size, names in (("1", ("words",)), ("2", ("a2","qa2")), ("3", ("a3","qa3"))):
        sentences = [features(s,size) for s in parts]
        for name in names:
            query = features(answer if name.startswith("a") else qa, size)
            scores[name] = 1-max(dice(query, s) for s in sentences)
    return scores


def rank_counts(x):
    # x: story x (00,01,10,11). The same answer appears in each good/bad pair.
    diff = x[:,[2,1]] - x[:,[0,3]]
    return dict(wins=int((diff>0).sum()), ties=int((diff==0).sum()),
                losses=int((diff<0).sum()), both=int((diff>0).all(axis=1).sum()),
                score=float(((diff>0)+.5*(diff==0)).mean()))


def indistinguishable(scores, models):
    """Same answer, identical score under every lexical control, both documents."""
    tied = np.logical_and.reduce([x[:,[2,1]] == x[:,[0,3]]
                                  for k,x in scores.items() if k not in models])
    out = {"pairs":int(tied.sum())}
    for m,(g,f) in models.items():
        wins = g[:,[2,1]] > g[:,[0,3]]
        flips = f[:,[2,1]] & ~f[:,[0,3]]
        out[m] = dict(wins=int(wins[tied].sum()), flips=int(flips[tied].sum()))
    return out


def auc_matrix(x):
    # Each entry averages 2 x 2 bad-vs-good comparisons across a pair of stories.
    bad = x[:,[2,1]][:,None,:,None]
    good = x[:,[0,3]][None,:,None,:]
    return ((bad>good)+.5*(bad==good)).mean(axis=(2,3))


def extra(models, families, draws, seed):
    w = cf.paired_weights(np.asarray(families), draws, seed)
    out, auc = {}, {}
    for model,(g,f) in models.items():
        correct = f != cf.SUPPORTED
        row = out[model] = {"retention":{}}
        for name, start in (("neutral",4),("paraphrase",8)):
            orig = correct[:,:4]
            row["retention"][name] = dict(total=int(orig.sum()),
                retained=int((orig & correct[:,start:start+4]).sum()))
        auc[model] = auc_matrix(g)
    auc["delta"] = auc["mixed"]-auc["base"]
    for key, block in auc.items():
        boot = ((w @ block) * w).sum(axis=1)
        out.setdefault(key,{})["auc"] = dict(value=float(block.mean()),
            interval95=np.quantile(boot,[.025,.975]).tolist())
    return out


def evaluate(cases, data, draws=10000, seed=13):
    report = dict(slices={}, draws=draws, seed=seed)
    lex = []
    for c in cases:
        cells = [risks(c["contexts"][v],c["prompt"],c["answers"][a])
                 for v,a in cf.CELLS[:4]]
        lex.append(cells)
    for name in cf.SLICES:
        ids = [i for i,c in enumerate(cases) if name in
               ("all", c["family"], "synthetic" if c["source"]=="synthetic" else "real")]
        if not ids:
            continue
        scores = {key:np.array([[cell[key] for cell in lex[i]] for i in ids]) for key in lex[0][0]}
        models = {}
        for m in cf.MODELS:
            selected = [data[cases[i]["id"],m] for i in ids]
            g = np.array([[float(r[f"g_{v}{a}"]) for v,a in cf.CELLS] for r in selected])
            f = np.array([[int(r[f"flag_{v}{a}"]) for v,a in cf.CELLS] for r in selected],dtype=bool)
            models[m] = g,f
            scores[m] = g[:,:4]
        report["slices"][name] = dict(n=len(ids), ranks={k:rank_counts(v) for k,v in scores.items()},
            tied=indistinguishable(scores, models),
            diagnostics=extra(models,[cases[i]["family"] for i in ids],draws,seed))
    return report


def run(cases, csv_path, out):
    design = validate(cf.read(cases))
    cf.validate_design(design)
    with csv_path.open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    data = {(r["id"],r["model"]):r for r in rows}
    if len(rows)!=len(data) or data.keys()!={(c["id"],m) for c in design for m in cf.MODELS}:
        raise ValueError("Prediction table and experiment design differ")
    info = cf.read(csv_path.parent/"metrics.json")
    if cf.sha(cases)!=info["plan_sha256"]:
        raise ValueError("Wrong set of contexts")
    result = evaluate([c for c in design if c["family"]!="demo"], data)
    result.update(plan_sha256=cf.sha(cases), csv_sha256=cf.sha(csv_path))
    for k,s in result["slices"].items():
        for m in cf.MODELS:
            if info["slices"][k]["scores"][m]["higher"]["count"]!=s["ranks"][m]["wins"]:
                raise ValueError("Gate ordering does not match verified report")
    out.mkdir(exist_ok=True,parents=True)
    (out/"lexical.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (out/"lexical.md").write_text(markdown(result),encoding="utf-8")


def markdown(result):
    def fmt(x):
        return f"{x:.4f}".replace(".",",")

    lines = ["# Лексические проверки и ранжирование Gate", "",
        "[Основной отчёт](SEMANTICS.md) · [Решения при фиксированных порогах](SEMANTICS_TABLES.md)", "",
        "На каждый сюжет приходится две пары. Сравниваем риск у одного и того же ответа "
        "в двух документах. Победа означает больший риск в документе, который опровергает ответ. "
        "За ничью даём половину балла. В столбце «Оба» нужны две победы без ничьих в одном сюжете. "
        "Порогов здесь нет. Результат 0,5 возможен, даже если все оценки одинаковы.", "",
        "В первой строке сравниваем частоты слов со всем документом. Во второй ищем в нём "
        "дословную подстроку без учёта регистра. Остальные пять правил сравнивают ответ "
        "либо вопрос с добавленным через пробел ответом с каждым предложением и выбирают максимум. "
        "Сходство Дайса равно удвоенной сумме минимальных частот общих элементов, делённой "
        "на сумму размеров двух наборов с повторами. Риск равен единице минус сходство. "
        "Для точной фразы риск равен единице при её отсутствии. Предложения разделяются по "
        "переносам строк или пробельным символам после точки, вопросительного либо восклицательного знака. "
        "Для n-грамм приводим текст к нижнему регистру и схлопываем пробелы. Слова выделяем "
        "по границам буквенно-цифровых последовательностей с подчёркиванием. "
        "Биграммы требуют двух слов, у однословного ответа их нет.", "",
        "Отдельная диагностика после инференса — общий ROC-AUC Gate по основным четырём входам "
        "на сюжет. Он сопоставляет каждый ошибочный ответ со всеми верными, в том числе из других сюжетов. "
        f"Для 95%-х интервалов повторно выбирались целые сюжеты внутри каждого семейства "
        f"({result['draws']} повторов, seed {result['seed']}). "
        "Δ — Mixed минус RAGTruth. Две последние колонки показывают, сколько исходно верных "
        "итоговых решений сохранились при нейтральной перестановке или перефразировании вопроса. "
        "Знаменатели зависят от модели.", ""]
    for k,s in result["slices"].items():
        lines += [f"## {cf.SLICES[k]} · {s['n']} сюжетов · {2*s['n']} пар", "",
                  "| Метод | Победы | Ничьи | Поражения | Балл | Оба |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for key,label in RULES.items():
            r=s["ranks"][key]
            lines.append(f"| {label} | {r['wins']} | {r['ties']} | {r['losses']} | "
                         f"{fmt(r['score'])} | {r['both']}/{s['n']} |")
        lines += ["", "| Модель | ROC-AUC | 95% ДИ | Нейтральная правка | Перефразирование |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for m,label in (("base","RAGTruth"), ("mixed","Mixed"), ("delta","Δ")):
            d=s["diagnostics"][m]
            low,high=d["auc"]["interval95"]
            cols = [f"{v['retained']}/{v['total']}" for v in d.get("retention",{}).values()] or ["—","—"]
            lines.append(f"| {label} | {fmt(d['auc']['value'])} | {fmt(low)} … {fmt(high)} | "
                         f"{cols[0]} | {cols[1]} |")
        t=s["tied"]
        lines += ["", f"Число пар с ничьей по всем семи лексическим правилам — {t['pairs']}. "
                  f"В этой группе RAGTruth дал больший Gate на ошибке в {t['base']['wins']} из {t['pairs']} случаев, "
                  f"Mixed — в {t['mixed']['wins']} из {t['pairs']}. Число правильных переключений подсветки "
                  f"составило {t['base']['flips']} и {t['mixed']['flips']} соответственно.", ""]
    return "\n".join(lines)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cases","csv-path","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(**vars(parser.parse_args()))
