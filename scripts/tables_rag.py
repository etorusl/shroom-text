"""Render the published RAGTruth, RAGognize, overlap and mixed training tables."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def load(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf-8"))


def read_csv(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def cell(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return (f"{x:.4f}" if abs(x) <= 1 else f"{x:g}").replace(".", ",")
    return str(x).replace("|", r"\|").replace("<", "&lt;")


def table(headers, rows, left=1):
    def line(values):
        return "| " + " | ".join(cell(v) for v in values) + " |"
    headers = headers.split("|")
    lines = [line(headers), line(["---"]*left + ["---:"]*(len(headers)-left))]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"{headers} vs {row}")
        lines.append(line(row))
    if len(lines) < 3:
        raise ValueError(f"No records for {headers}")
    return "\n".join(lines)


def vals(d, keys):
    return [d[k] for k in keys.split()]


def prf(d):
    return vals(d, "tp fp fn support precision recall f1")


def intervals(estimates):
    return table("Метрика|Оценка|Нижняя граница|Верхняя граница",
                 ([k, v["value"], *v["interval95"]] for k, v in estimates.items()))


def truth():
    a, m = load("ragtruth/audit"), load("ragtruth/metrics")
    hist = [json.loads(x) for x in (OUT/"ragtruth/history.jsonl").read_text().splitlines()]
    result = [
        "# RAGTruth QA · полные таблицы",
        "[Отчёт](RESULTS.md) · [Подбор порогов и аблейшены](TUNING.md) · "
        "[История](../../output/ragtruth/history.jsonl) · [Аудит](../../output/ragtruth/audit.json) · "
        "[Метрики](../../output/ragtruth/metrics.json)",
        "Все доли указаны от 0 до 1. P — точность, R — полнота. В столбце «Эталон» указано число положительных единиц.",
        "## Обучение локализатора",
        "Компоненты потерь приведены до умножения на коэффициенты. Общее значение учитывает коэффициенты.",
        table("Эпоха|Всего|BCE|Tversky|Ranking|Gate|BIO|Consistency|Секунды|Пик, ГиБ",
              ([x["epoch"], *vals(x["train_loss"], "total bce tversky ranking gate bio consistency"),
                round(x["seconds"], 2), round(x["peak_allocated_gib"], 2)] for x in hist)),
    ]
    for key, title in [("tune","До очистки"), ("tune_post","После очистки")]:
        result += ["### " + title + " на dev",
                   table("Эпоха|Gate|τ|IoU|Cor|IoU с ошибкой|Чистые без тревоги|Ложных тревог|Попаданий|Доля пустых",
                         ([r["epoch"], *vals(r["thresholds"],"g_thr tau"),
                           *vals(r[key],"iou cor dirty_iou clean_ok false_alarms dirty_hits empty_rate")] for r in hist))]
    grid = read_csv("ragtruth/dev-grid")
    keys = [(float(r["g_thr"]),float(r["tau"])) for r in grid]
    if len(set(keys)) != 80 or len(grid) != 80 or sum(int(r["selected"]) for r in grid) != 1:
        raise ValueError("Incomplete RAGTruth grid")
    result += [
        "## Все 80 комбинаций порогов на dev четвёртой эпохи",
        "IoU до очистки. В первой таблице указано среднее по 295 ответам. В следующих двух — "
        "попадания хотя бы в одну ошибку на 99 ответах и ложные тревоги на 196 чистых ответах. "
        "[CSV с полной точностью и IoU на ошибочных ответах](../../output/ragtruth/dev-grid.csv).",
    ]
    lookup = dict(zip(keys, grid, strict=True))
    for title, field in [("Средний IoU","mean_iou"),("IoU на ошибочных ответах","dirty_iou"),
                         ("Ответы с попаданием","dirty_hits"),("Ложные тревоги","false_alarms"),
                         ("Ответы с подсветкой","flagged")]:
        taus = sorted({t for _,t in keys})
        rows = []
        for g in sorted({g for g,_ in keys}):
            row = [str(g).replace(".",",")]
            for t in taus:
                entry = lookup[g,t]
                num = entry[field]
                if "iou" in field:
                    num = f"{float(num):.5f}".replace(".",",")
                row.append(f"**{num}**" if int(entry["selected"]) else num)
            rows.append(row)
        result += ["### " + title,
                   table("Gate ↓ / τ →|" + "|".join(str(t).replace(".",",") for t in taus), rows)]
    scored = {"Все":dict(location=m["final"],detection=m["rag"]), **a["by_generator"]}
    if sum(s["location"]["n"] for s in a["by_generator"].values()) != a["test_rows"]:
        raise ValueError("Incomplete RAGTruth models")
    result += ["## Тест по генераторам",
               "Число ошибок в этом разделе считается по ответам. Попадание требует пересечения хотя бы с одной ошибкой.",
               table("Модель|Всего|С ошибкой|Попадания|Ложные тревоги|IoU|IoU с ошибкой|Cor|Cor + Lbl|Пустая маска",
                     ([k,*vals(s["location"],"n n_dirty dirty_hits false_alarms iou dirty_iou cor cor_lbl floor")]
                      for k,s in scored.items()))]
    for title, field in [("Ошибочные ответы","response"), ("Символы","char"),
                         ("Символы с верным типом, micro","typed_char.micro"),
                         ("Символы contradiction","typed_char.per_class.contradiction"),
                         ("Символы unsupported","typed_char.per_class.unsupported"),
                         ("Точные границы, диагностика","exact_span"),
                         ("Точные границы и тип, диагностика","exact_typed_span")]:
        rows = []
        for name,s in scored.items():
            obj = s["detection"]
            for part in field.split("."):
                obj = obj[part]
            rows.append([name,*prf(obj)])
        result += ["### "+title, table("Генератор|TP|FP|FN|Эталон|P|R|F1",rows)]
    result += [
        "## Ранжирование по сигналам уверенности",
        table("Выборка|Сигнал|ROC-AUC|AP|Доля с ошибкой",
              ([name,k,*vals(v,"auroc average_precision positive_rate")]
               for name,data in [("dev",a["checkpoint"]["dev_ranking"]),("test",a["ranking"])]
               for k,v in data.items()),2),
        "## Классификатор на эталонных спанах",
        "В диагностике классификатор получает все 235 размеченных фрагментов, включая повторные координаты.",
        table("Истинный тип|Прогноз contradiction|Прогноз unsupported|P|R|F1",
              ([k,*vals(v,"contradiction unsupported"),*vals(m["types_on_gold_spans"]["per_class"][k],"precision recall f1")]
               for k,v in m["types_on_gold_spans"]["confusion"].items())),
        "## 95%-е интервалы на test",
        "5 000 повторных выборок по 150 источникам, seed 13. Разность IoU считается относительно пустой маски.",
        intervals(a["metrics"])]
    return result


def ragognize():
    src = load("ragognize/metrics")
    summary = read_csv("ragognize/summary")
    groups = {"test": {"all":src["overall"]}, **{k:v for k,v in src.items() if k.startswith("by_")}}
    data = [(r["value"], groups[r["group"]][r["value"]]) for r in summary]
    if (len(data) != sum(map(len,groups.values())) or len(set(k for k,_ in data)) != len(data)
            or any(sum(row["n"] for row in g.values()) != src["overall"]["n"] for g in groups.values())):
        raise ValueError("Missing or repeated RAGognize slice")
    for row, (_, s) in zip(summary, data, strict=True):
        if int(row["n"]) != s["n"] or int(row["dirty_hits"]) != s["dirty_hits"]:
            raise ValueError("CSV and metrics disagree")
    res = ["# RAGognize · все 27 срезов и 32 пары",
           "[Основной отчёт](RESULTS.md) · [Исходная сводка](../../output/ragognize/summary.csv) · "
           "[Все метрики](../../output/ragognize/metrics.json) · [11 124 примера по ID](../../output/ragognize/cases.csv)",
           "Каждая таблица содержит весь тест, два среза по достаточности документов, четыре модели, четыре диапазона "
           "длины контекста и пересечения двух последних групп с достаточностью. Срезы пересекаются. "
           "Answerable означает, что контекста достаточно, Unanswerable — что его недостаточно. "
           "Доли даны от 0 до 1. P — точность, R — полнота. Тире означает неопределённую метрику.",
           "## Ранжирование Gate и частота срабатываний",
           table("Срез|Всего|С ошибкой|Доля ошибок|Доля с подсветкой|ROC-AUC|AP|F1 Gate",
                 ([k,*vals(v,"n n_dirty positive_rate predicted_rate"),*vals(v["gate"],"auroc average_precision"),
                   v["gate_only"]["f1"]] for k,v in data))]
    for title, field in [("Gate при пороге 0,5","gate_only"), ("Ответ с итоговой подсветкой","response"),
                         ("Символьная маска","char"), ("Точные границы, диагностика","exact_span")]:
        answer = field in ("gate_only","response")
        res += ["## "+title,
                table("Срез|TP|FP|FN|" + ("TN|" if answer else "") + "Эталон|P|R|F1",
                      ([k,*vals(v[field],"tp fp fn"), *([v[field]["tn"]] if answer else []),
                        *vals(v[field],"support precision recall f1")] for k,v in data))]
    res += ["## Попадания и IoU",
            table("Срез|С ошибкой|Попадания|IoU|Пустая маска|IoU с ошибкой",
                  ([k,*vals(v,"n_dirty dirty_hits iou floor dirty_iou")] for k,v in data)),
            "## 95%-е интервалы",
            "2 000 повторных выборок по 1 416 вопросам, seed 13.",intervals(src["bootstrap"]["estimates"]),
            "## Естественные пары с противоположными метками",
            "Сопоставлены одинаковые вопросы, ответы и генераторы. Отличаются документы. "
            "Приведён ID чистого варианта и указано, хватало ли документов для ответа в ошибочном варианте. "
            "Оба ID и исходные оценки сохранены в разделе contrasts файла метрик. "
            "Флаг — наличие финальной подсветки, попадание — пересечение с эталоном в ошибочном варианте.",
            table("Чистый ID|Достаточно|Gate чистый|Gate с ошибкой|Флаг чистый|Флаг с ошибкой|Попадание",
                  ([r["clean"], "да" if r["dirty_answerable"] else "нет", r["g_clean"], r["g_dirty"],
                    *map(int, vals(r,"flag_clean flag_dirty overlap"))] for r in src["contrasts"]["pairs"]))]
    return res


def overlap():
    records = load("overlap/metrics")
    key = "dataset group value rule"
    if [vals(r,key) for r in records] != [vals(r,key) for r in read_csv("overlap/summary")]:
        raise ValueError("Missing overlap groups")
    out = ["# Попадание в область ошибки · все 44 строки",
           "[Основной отчёт](RESULTS.md) · [CSV](../../output/overlap/summary.csv) · [JSON](../../output/overlap/metrics.json)",
           "Для каждого набора и правила первая таблица считает ответы, вторая — отдельные фрагменты. "
           "«Оба» — ответы, где есть и эталонная ошибка, и подсветка. P — точность, R — полнота. "
           "Условная доля рассчитывается только в ответах с подсветкой. Доли от 0 до 1. Тире означает нулевой знаменатель."]
    for name in dict.fromkeys(r["dataset"] for r in records):
        for rule,title in [("overlap","пересечение"),("gap_10","зазор до 10 символов")]:
            sub = [r for r in records if r["dataset"]==name and r["rule"]==rule]
            out += [f"## {name} · {title}",
                    table("Срез|Всего|С ошибкой|С подсветкой|Оба|Попадания|P|R|Попадания среди обоих",
                          (vals(r,"value n gold_answers predicted_answers both_positive hit_answers answer_precision answer_recall hit_given_both")
                           for r in sub)),
                    table("Срез|Эталон|Подсветки|Найдено эталонных|Верных подсветок|P|R|Эталон в отмеченных ответах|Условная R",
                          (vals(r,"value gold_spans pred_spans hit_gold_spans hit_pred_spans span_precision span_recall gold_spans_in_flagged span_recall_in_flagged")
                           for r in sub))]
    return out


def mixed():
    base = "analysis/rag-datasets/mix/"
    data = load(base+"data")["splits"]
    tokens = load(base+"tokens")["splits"]
    train = data["train"]
    names = dict(ragtruth="RAGTruth QA", ragognize="RAGognize", techqa="TechQA",
                 cuad="CUAD", trivia="TRIVIA+")
    kind = dict(ragtruth="Фрагменты и типы",ragognize="Фрагменты",techqa="Предложения",
                cuad="Предложения",trivia="Предложения и типы")
    before = [[names[k], r["raw"], r["raw_positive"], kind[k]] for k,r in train.items()]
    before.append(["Всего",sum(row[1] for row in before),sum(row[2] for row in before),"—"])
    out = ["# Смешанное дообучение · данные и технические проверки",
           "[Протокол и статус](README.md) · [Разбиение](../../output/analysis/rag-datasets/mix/data.json) · "
           "[Токенизация](../../output/analysis/rag-datasets/mix/tokens.json)",
           "## Исходный план до исключения пересечений",
           table("Набор|Ответы train|С ошибкой|Разметка",before),
           "Тип фрагмента не входит в функцию потерь. Отсутствие типа сохраняет положительную метку спана."]
    for split in ("train", "dev"):
        records, sizes = data[split], tokens[split]["datasets"]
        for k,r in records.items():
            excluded = sum(v for key,v in r.items() if key.startswith("excluded_"))
            if (r["raw"]-excluded != r["n"] or vals(r,"n positive spans") != vals(sizes[k],"n positive spans")):
                raise ValueError(f"Inconsistent row counts in {split}/{k}")
        out += ["## Исключения и разметка на "+split,
                "Столбцы test и dev показывают исключения из-за совпадения с соответствующей выборкой. "
                "Конфликт означает несовместимые маски при одном входе. Столбец без типа считает спаны.",
                table("Набор|Было|С ошибкой до|Test|Dev|Конфликт|Осталось|С ошибкой|Спаны|Без типа",
                      ([names[k],*vals(r,"raw raw_positive"),r.get("excluded_test",0),r.get("excluded_dev",0),
                        r.get("excluded_conflicting",0),*vals(r,"n positive spans untyped")] for k,r in records.items())),
                "### Полный вход Echo на "+split,
                table("Набор|Ответов|Всего токенов|Медиана|p95|Максимум|Отброшено",
                      ([names[k],*vals(r,"n tokens p50 p95 longest"),sum(r["dropped"].values())] for k,r in sizes.items()))]
    probe, full = [load(base+n+"-gradients")["norms"] for n in ("smoke","train")]
    out += ["## Первый шаг оптимизатора",
            "Нормы до ограничения градиента. Смоук начался с двух ответов и четырёх спанов без типа. "
            "В первом шаге основного прогона участвовали 16 ответов из пяти наборов. Эти значения проверяют прохождение градиента.",
            table("Параметры|Смоук|Основное обучение",
                  ([k,format(v,".7g"),format(full[k],".7g")] for k,v in probe.items())),
            "## Ресурсы и ход запуска",
            "В таблице приведены смоук, [промежуточный снимок обучения](../../output/analysis/rag-datasets/mix/progress-snapshot.json) "
            "и [результат полной эпохи](../../output/analysis/rag-datasets/mix/complete.json). Пик относится к зарезервированной памяти PyTorch. "
            "Метрики всех четырёх проверок приведены в [таблицах dev](DEV.md)."]
    tiny, progress, done = load(base+"smoke"), load(base+"progress-snapshot"), load(base+"complete")
    out += [table("Режим|Шаг|Ответов пройдено|Токенов train|Пик, ГиБ|Повторы OOM",
                  [["Смоук",tiny["steps"],tiny["n"],tiny["train_tokens"],tiny["peak_reserved_gib"],tiny["retries"]],
                   ["Train, снимок",*vals(progress,"step count tokens peak_reserved_gib retries")],
                   ["Train, полная эпоха",*vals(done,"steps n train_tokens peak_reserved_gib retries")]])]
    return out


def datasets():
    root = "analysis/rag-datasets/"
    audit = load(root+"metrics")
    sets = {k:v for k,v in audit.items() if isinstance(v,dict) and "responses" in v}
    sets["RusHallu, два типа против чистых"] = audit["rushallu"]["target_vs_clean"]
    bench = {k:v for k,v in sets.items() if "generators" in v}
    out = ["# Внешние наборы · аудит и ресурсы",
           "[Выбор данных](DATASETS.md) · [Аудит](../../output/analysis/rag-datasets/metrics.json) · "
           "[Результаты переноса](RESULTS.md) · [Подробные метрики](TABLES.md)",
           "## Длина документов",
           "Длины измерены в токенах Gemma без чата, вопроса и повторенного ответа. Медиана длины ответа приведена в словах.",
           table("Набор|Ответов|С ошибкой|Уникальных пар вопрос и контекст|Слов в ответе|Мин.|p50|p95|Макс.",
                 ([k,*vals(v,"responses errors question_context_pairs median_response_words"),
                   *vals(v["length_percentiles"],"min p50 p95 max")] for k,v in sets.items())),
           "## Объём на длинных контекстах",
           "В каждой ячейке даны число ответов с ошибкой и общее число ответов. Диапазоны вложены.",
           table("Набор|От 4 096|От 8 192|От 16 384",
                 ([k,*[f"{a['errors']} / {a['n']}" for a in (v[f"at_least_{n}"] for n in (4096,8192,16384))]]
                  for k,v in sets.items())),
           "## Совпадения с обучающей частью RAGTruth",
           table("Набор|Вопрос|Полный контекст|Хотя бы один пассаж",
                 ([k,*vals(v,"equal_train_questions equal_train_contexts any_equal_train_passage")] for k,v in sets.items())),
           "## Разметка RAGBench",
           "Единица учёта — ответ, кроме столбца с количеством ошибочных предложений.",
           table("Набор|Восстановлены границы|Ошибочных предложений|Нормализация ключей|Осталось неверных ключей|Частично ошибочных|Одна ошибка среди нескольких предложений|Пар с разными метками",
                 ([k,*vals(v,"sentence_boundaries_recoverable positive_sentence_count rows_requiring_key_cleanup bad_keys_after_cleanup partially_flagged_answers one_flagged_among_several doublets_with_different_labels")]
                  for k,v in bench.items())),
           "### Генераторы и разметчики",
           table("Набор|Модель или источник ответа|Ответов|Разметчик",
                 ([k,g,n,", ".join(v["annotators"])] for k,v in bench.items() for g,n in v["generators"].items()),2)]
    for name,title in [("smoke","Смоук"),("run","Основной zero-shot прогон")]:
        runs = load(root+"baseline/"+name)["completed"]
        out += ["## "+title,
                "Длина полного входа включает документы, вопрос, инструкцию и две копии ответа. "
                "Время относится к обработке набора без загрузки модели.",
                table("Набор|Всего|С ошибкой|Всего токенов|Максимум|Секунды|Пик, ГиБ",
                      ([k,*vals(v,"n positive tokens longest"),round(v["seconds_this_session"],2),
                        round(v["peak_gib"],2)] for k,v in runs.items()))]
    return out


REPORTS = {"ragtruth/TABLES.md":truth, "ragognize/TABLES.md":ragognize,
           "overlap/TABLES.md":overlap, "rag-mix/TABLES.md":mixed, "rag-transfer/AUDIT.md":datasets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name,render in REPORTS.items():
        doc = ROOT/"docs"/name
        body = "\n\n".join(render())+"\n"
        if args.check:
            if doc.read_text(encoding="utf-8") != body:
                raise SystemExit(f"Out of date: {name}")
        else:
            doc.parent.mkdir(exist_ok=True,parents=True)
            doc.write_text(body,encoding="utf-8")
        print(name, "OK")


if __name__ == "__main__":
    main()
