"""Post hoc localization control with identical final response flags."""
import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import report_mix_comparison as cmp
    from . import report_rag_transfer as rt
else:
    import report_mix_comparison as cmp
    import report_rag_transfer as rt


def whole(row, measured, lengths):
    # The scorer requires a valid placeholder label. No type metrics are retained.
    labels = [dict(start=0, end=len(row["response"]), label=rt.TYPES[0])] if measured["flagged"] else []
    return rt._measure(row, dict(g=measured["g"], labels=labels, tokens=lengths[0], context_tokens=lengths[1]))


def summarize(actual, full):
    a, f = rt._summarize(actual), rt._summarize(full)
    if a["response"] != f["response"] or any(x["flagged"] != y["flagged"]
                                            for x, y in zip(actual, full, strict=True)):
        raise ValueError("Final flags changed")
    loc, ctrl = a["localization"], f["localization"]
    saved = None
    if loc["mode"] == "sentence":
        saved = (ctrl["predicted"] - ctrl["hit_predicted"]) - (loc["predicted"] - loc["hit_predicted"])
    return dict(n=a["n"], flagged=a["response"]["tp"] + a["response"]["fp"],
                positive=a["response"]["tp"] + a["response"]["fn"], false_positives=a["response"]["fp"],
                localized=dict(localization=loc, char=a["char"]),
                whole=dict(localization=ctrl, char=f["char"]),
                clean_sentences_saved=saved, gold_hits_lost=ctrl["hit_gold"] - loc["hit_gold"],
                answer_hits_lost=ctrl["answer_hits"] - loc["answer_hits"],
                delta_localization_f1=loc["f1"] - ctrl["f1"], delta_char_f1=a["char"]["f1"] - f["char"]["f1"])


def filters(gold, preds):
    """Count both independent tests, their intersection and final response decisions."""
    groups = {}
    for label, key in ((0, "clean"), (1, "positive")):
        keys = [k for k, item in gold.items() if item["meta"]["gold"] == label]
        rows = [preds[k] for k in keys]
        if not rows:
            continue
        groups[key] = dict(n=len(rows), gate_median=median(p["g"] for p in rows),
                           topk_median=median(p["topk"] for p in rows),
                           gate=sum(p["g"] >= rt.THRESHOLD for p in rows),
                           topk=sum(p["topk"] >= rt.THRESHOLD for p in rows),
                           both=sum(min(p["g"], p["topk"]) >= rt.THRESHOLD for p in rows),
                           short_both=sum(len(gold[k]["response"]) < 3 and
                                          min(preds[k]["g"], preds[k]["topk"]) >= rt.THRESHOLD for k in keys),
                           final=sum(bool(p["labels"]) for p in rows))
    return groups


def compare(data, baseline, mixed, name):
    path = data/(name+".jsonl")
    if (data/"manifest.json").exists():
        manifest = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
        if cmp._sha(path) != manifest["datasets"][name]["sha256"]:
            raise ValueError(f"{name}: mismatched data checksum")
    gold = rt.read_unique(path)
    result, reference = {"all": {}}, None
    for model, folder in (("baseline", baseline), ("mixed", mixed)):
        rows, lengths, _, _ = cmp._load(folder, name, gold)
        if reference is not None and reference != lengths:
            raise ValueError(f"{name}: mismatched input lengths")
        reference = lengths
        controls = [whole(gold[uid], m, lengths[uid]) for uid, m in zip(gold, rows, strict=True)]
        result["all"][model] = summarize(rows, controls)
        result["all"][model]["filters"] = filters(gold, rt.read_unique(folder/name/"predictions.jsonl"))
        ids = [i for i, r in enumerate(rows) if r["counts"]["partial"]]
        if ids:
            result.setdefault("partial", {})[model] = summarize([rows[i] for i in ids], [controls[i] for i in ids])
    return result


def markdown(result):
    lines = ["# Что даёт локализация при тех же итоговых флагах", "",
             "Дополнительную проверку провели после запуска основных тестов. В контроле подсвечиваем весь ответ, если модель "
             "выдала хотя бы один фрагмент. Остальные ответы остаются без подсветки. Для каждой "
             "модели сохранены собственные флаги и пороги. В расчёт входят и ответы без подсветки.", "",
             "В английских тестах попадание требует непробельного символа в ошибочном предложении. "
             "В частичном срезе у ответа есть и ошибочные, и чистые предложения. Метрики даны в процентах. "
             "Доля текста считается по символам всех ответов среза, включая пробелы. "
             "Экономия и потери считаются при переходе от всего ответа к локализации. "
             "Типы ошибок не оцениваются.", "",
             "В таблицах фильтров медианы приведены по шкале от 0 до 1. Для Gate и top-k раздельно "
             "посчитано, сколько ответов достигли порога 0,5 по каждому из двух баллов. "
             "Затем показано, сколько прошли оба порога и сколько получили итоговую подсветку после декодирования. "
             "Среди прошедших оба порога отдельно указаны ответы длиной до двух символов включительно. "
             "Декодер отбрасывает любой фрагмент короче трёх символов.", ""]
    for name, subsets in result["datasets"].items():
        lines.extend(["## " + cmp.DATASETS[name], ""])
        lines.append("### Фильтры")
        decisions = []
        for model, label in (("baseline", "База"), ("mixed", "Смесь")):
            for key, counts in subsets["all"][model]["filters"].items():
                decisions.append([label, "чистые" if key == "clean" else "с ошибкой", counts["n"],
                                  *(f"{counts[k]:.4f}".replace(".", ",") for k in ("gate_median", "topk_median")),
                                  *(counts[k] for k in ("gate", "topk", "both", "short_both", "final"))])
        cmp._table(lines, ["Модель", "Ответы", "N", "Медиана Gate", "Медиана top-k", "Gate",
                          "Top-k", "Оба", "Из них до 2 символов", "С подсветкой"], decisions)
        if name == "rushallu":
            lines.extend(["На RusHallu-RAG при подсветке всего ответа спановая метрика вырождается. "
                          "Один фрагмент накрывает все эталонные спаны отмеченного ответа. "
                          "Здесь важнее символьный F1 и доля подсвеченного текста.", ""])
        for key, models in subsets.items():
            lines.append("### " + ("Все ответы" if key == "all" else "Частично ошибочные ответы"))
            rows, cost = [], []
            for model, label in (("baseline", "База"), ("mixed", "Смесь")):
                s = models[model]
                for kind, title in (("whole", "весь ответ"), ("localized", "фрагменты")):
                    loc, char = s[kind]["localization"], s[kind]["char"]
                    rows.append([label+" · "+title, s["n"], s["flagged"], loc["predicted"],
                                 f"{loc['hit_gold']}/{loc['gold']}", *(cmp._pct(loc[k]) for k in ("precision","recall","f1")),
                                 cmp._pct(char["f1"]), cmp._pct(char["highlighted_fraction"])])
                saved = s["clean_sentences_saved"]
                cost.append([label, saved if saved is not None else "—", s["gold_hits_lost"], s["answer_hits_lost"],
                             cmp._pct(s["delta_localization_f1"], True), cmp._pct(s["delta_char_f1"], True)])
            cmp._table(lines, ["Модель и правило", "N", "С флагом", "Выделено единиц", "Найдено / эталон",
                               "P", "R", "F1", "Симв. F1", "Доля текста"], rows)
            cmp._table(lines, ["Модель", "Сэкономлено чистых предложений", "Потеряно попаданий",
                               "Ответов без прежнего попадания", "Δ F1, п. п.", "Δ симв. F1, п. п."], cost)
    return "\n".join(lines)


def run(data, baseline, mixed, out, datasets=tuple(cmp.DATASETS)):
    result = dict(post_hoc=True, delta="localized - whole",
                  datasets={name: compare(data, baseline, mixed, name) for name in datasets})
    out.mkdir(parents=True, exist_ok=True)
    (out/"control.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (out/"control.md").write_text(markdown(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "baseline", "mixed", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=cmp.DATASETS, default=tuple(cmp.DATASETS))
    run(**vars(parser.parse_args()))
