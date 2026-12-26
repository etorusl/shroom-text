"""Rebuild the four transfer tests' complete Markdown tables from checked JSON."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "output/analysis/rag-datasets/baseline"
OUT = ROOT / "docs/rag-transfer/TABLES.md"
LINK = "../../output/analysis/rag-datasets/baseline"
SETS = {"techqa": "TechQA", "cuad": "CUAD", "trivia": "TRIVIA+", "rushallu": "RusHallu-RAG"}
GROUPS = {"by_generator": "Генератор", "by_source": "Источник",
          "by_position": "Позиция", "by_context_tokens": "Контекст",
          "by_answer_shape": "Состав ответа"}
SHAPES = {"clean": "нет ошибок", "partial": "часть предложений", "all": "все предложения"}
BANDS = {"<4096": "до 4 096", "4096-8191": "4 096–8 191",
         "8192-16383": "8 192–16 383", "16384+": "от 16 384"}
BOOT = {"auroc": "ROC-AUC", "average_precision": "AP", "accuracy": "Accuracy",
        "precision": "Precision", "recall": "Recall", "f1": "F1",
        "delta_f1_vs_always_one": "ΔF1, п. п."}
MATRIX = ("tp", "fp", "fn", "tn")
PRF = ("precision", "recall", "f1")
CLASSIFICATION = (*PRF, "accuracy", "false_positive_rate")
HITS = ("predicted", "gold", "hit_predicted", "hit_gold")
TYPES = ("contradiction", "unsupported")
EXPECTED_SLICES = {"techqa": 10, "cuad": 9, "trivia": 16, "rushallu": 10}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(scores):
    """Check all stored measures and denominators before rendering every slice."""
    require(set(scores) == {"n", "gate", "response", "localization", "char", "type_on_hits"},
            "Unexpected score fields")
    g, r, loc, char = (scores[k] for k in ("gate", "response", "localization", "char"))
    require(set(r) == {*MATRIX, *CLASSIFICATION}, "Unexpected response schema")
    require(set(g) == {*r, "n", "positive_rate", "predicted_rate", "auroc", "average_precision",
                       "always_one_f1", "delta_f1_vs_always_one"}, "Unexpected Gate schema")
    require(set(loc) == {*HITS, *PRF, "answer_hits", "partial_answers", "mode"},
            "Unexpected localization schema")
    require(set(char) == {*HITS, *PRF, "total", "highlighted_fraction", "mean_highlighted_fraction"},
            "Unexpected char schema")
    for item in (g, r):
        require(sum(item[k] for k in MATRIX) == scores["n"] == g["n"], "Matrix size mismatch")
    require(g["tp"] + g["fn"] == r["tp"] + r["fn"], "Inconsistent response denominator")
    require(loc["answer_hits"] <= r["tp"] <= g["tp"], "Inconsistent positive counts")
    require(char["hit_predicted"] == char["hit_gold"], "Character intersection mismatch")
    types = scores["type_on_hits"]
    if types is None:
        return
    require(set(types) == {"n", "correct", "accuracy", "confusion", "gold_by_type",
                           "detected_by_type", "end_to_end_recall"}, "Unexpected types schema")
    for key in ("confusion", "gold_by_type", "detected_by_type", "end_to_end_recall"):
        require(set(types[key]) == set(TYPES), f"Unexpected categories in {key}")
    m = types["confusion"]
    for k in TYPES:
        require(set(m[k]) == set(TYPES) and sum(m[k].values()) == types["detected_by_type"][k]
                <= types["gold_by_type"][k], "Type matrix mismatch")
    require(sum(types["detected_by_type"].values()) == types["n"]
            and sum(m[k][k] for k in TYPES) == types["correct"], "Wrong type denominator")


def load(slug, run, base=BASE):
    raw = (base / f"{slug}.json").read_bytes()
    check = run["completed"][slug]
    require(hashlib.sha256(raw).hexdigest() == check["metrics_sha256"], f"Checksum mismatch: {slug}")
    d = json.loads(raw)
    require(set(d) == {"threshold", "overall", "bootstrap", "pairs", *GROUPS}
            - ({"by_answer_shape"} if slug == "rushallu" else {"by_position"}),
            f"Missing or unexpected slices in {slug}")
    overall = d["overall"]
    require(d["threshold"] == run["spec"]["thresholds"]["g_thr"] == 0.5
            and overall["n"] == check["n"]
            and overall["gate"]["tp"] + overall["gate"]["fn"] == check["positive"],
            f"Unexpected test set or threshold in {slug}")
    rows = [("**Весь набор**", overall)]
    for key, label in GROUPS.items():
        if key not in d:
            continue
        group = d[key]
        require(sum(s["n"] for s in group.values()) == overall["n"], f"Partial breakdown: {key}")
        for field, counts in (("gate", MATRIX), ("response", MATRIX), ("localization", HITS),
                              ("char", (*HITS, "total"))):
            for count in counts:
                require(sum(s[field][count] for s in group.values()) == overall[field][count],
                        f"Broken subtotal in {slug}/{key}/{field}/{count}")
        for value, scores in group.items():
            text = (BANDS[value] if key == "by_context_tokens" else
                    SHAPES[value] if key == "by_answer_shape" else f"`{value}`")
            rows.append((f"{label} · {text}", scores))
    require(len(rows) == EXPECTED_SLICES[slug] + 1 and len({k for k, _ in rows}) == len(rows),
            f"Missing or duplicate groups in {slug}")
    for _, scores in rows:
        verify(scores)
        mode = "span" if slug == "rushallu" else "sentence"
        require(scores["localization"]["mode"] == mode, "Different localization units")
        if slug in ("trivia", "rushallu"):
            require((scores["type_on_hits"] is not None) == bool(scores["localization"]["gold"]),
                    "Missing typed references")
        else:
            require(scores["type_on_hits"] is None, "Unexpected typed references")
    return d, rows


def pct(x):
    return "—" if x is None else f"{100 * x:.2f}".replace(".", ",")


def values(obj, keys):
    return [obj[k] for k in keys]


def rates(obj, keys):
    return list(map(pct, values(obj, keys)))


def table(header, rows):
    def line(cells):
        require(len(cells) == len(header), "Wrong column count")
        return "| " + " | ".join(f"{c:,}".replace(",", " ") if type(c) is int else str(c)
                                  for c in cells) + " |"
    return "\n".join([line(header), line(["---"] + ["---:"] * (len(header) - 1)),
                      *(line(r) for r in rows)])


def comparisons(data):
    pairs, bounds = [], []
    for slug, (d, _) in data.items():
        p = d["pairs"]
        require(set(p) == {"n", "wins", "ties", "losses", "both_correct", "ranking_accuracy",
                           "both_correct_rate"} and p["wins"] + p["ties"] + p["losses"] == p["n"],
                "Wrong pair totals")
        pairs.append([SETS[slug], p["n"], p["wins"], p["ties"], p["losses"],
                      pct(p["ranking_accuracy"]), p["both_correct"], pct(p["both_correct_rate"])])
        b = d["bootstrap"]
        require(set(b["estimates"]) == set(BOOT) and b["group"] == "cluster" and b["seed"] == 13,
                "Unexpected bootstrap metadata")
        for metric, title in BOOT.items():
            item = b["estimates"][metric]
            require(set(item) == {"value", "interval95", "valid_draws"}
                    and item["value"] == d["overall"]["gate"][metric], "Bootstrap mismatch")
            lo, hi = item["interval95"] or (None, None)
            bounds.append([SETS[slug], title, b["n_clusters"], pct(item["value"]), pct(lo), pct(hi),
                           f"{item['valid_draws']} / {b['draws']}"])
    yield "## Пары ответов"
    yield ("У двух ответов совпадают вопрос и контекст, а эталонные метки различаются. "
           "При верном порядке Gate даёт ошибочному ответу больший риск. Ничья приносит полбалла. "
           "Пара разделена, если у ошибочного ответа балл не ниже 0,5, а у чистого — ниже 0,5.")
    yield table(["Набор", "Пар", "Верный порядок", "Ничья", "Обратный", "Ранг, %", "Разделено",
                 "Разделено, %"], pairs)
    yield "## Доверительные интервалы Gate"
    yield ("95%-е интервалы получены бутстрепом по группам с возвращением, seed 13. В CUAD "
           "вместе выбирались ответы по одному договору, в остальных наборах — ответы на одинаковый "
           "вопрос с одинаковым контекстом. Указаны границы распределения на уровнях 2,5% и 97,5%. "
           "В последнем столбце показано, для скольких выборок метрика определена.")
    yield table(["Набор", "Метрика", "Групп", "Оценка", "Низ", "Верх", "Допустимых / всех"], bounds)


def typed(rows):
    summary, matrix = [], []
    for label, scores in rows:
        t = scores["type_on_hits"]
        summary.append([label, scores["n"], sum(t["gold_by_type"].values()) if t else 0,
                        t["n"] if t else 0, t["correct"] if t else 0, pct(t["accuracy"] if t else None)])
        for k in TYPES:
            a, b = values(t["confusion"][k], TYPES) if t else (0, 0)
            n = t["gold_by_type"][k] if t else 0
            found = t["detected_by_type"][k] if t else 0
            matrix.append([label, k, n, found, n - found, a, b,
                           pct(t["end_to_end_recall"][k] if t else None)])
    yield "### Типы найденных ошибок"
    yield table(["Срез", "Ответов", "Эталонов", "Найдено", "Тип верен", "Accuracy на найденных"],
                summary)
    yield ("Каждые две строки образуют матрицу ошибок одного среза. Столбцы C и U показывают, "
           "сколько раз предсказаны `contradiction` и `unsupported`. При нескольких совпадениях "
           "выбрано выделение с наибольшим непробельным пересечением. Полнота учитывает и пропуски.")
    yield table(["Срез", "Эталонный тип", "Всего", "Найдено", "Пропущено", "C", "U",
                 "Полнота с типом"], matrix)


def sections(slug, rows, link=LINK):
    yield f"## {SETS[slug]}"
    yield (f"[Исходные метрики]({link}/{slug}.json) · {len(rows)-1} срезов и весь набор. "
           + ("Единица локализации — спан." if slug == "rushallu"
              else "Единица локализации — предложение."))
    def block(title, columns, get):
        yield "### " + title
        yield table(["Срез", "N", *columns],
                    ([k, s["n"], *get(s)] for k, s in rows))
    yield from block("Gate и состав выборки", ["С ошибкой", "Тревог", "Ошибок, %", "Тревог, %",
                                              "ROC-AUC", "AP", "F1 всех", "ΔF1"],
                     lambda s: [s["gate"]["tp"] + s["gate"]["fn"], s["gate"]["tp"] + s["gate"]["fp"],
                                *rates(s["gate"], ("positive_rate", "predicted_rate", "auroc",
                                                    "average_precision", "always_one_f1",
                                                    "delta_f1_vs_always_one"))])
    for key, name in (("gate", "Gate при пороге 0,5"), ("response", "Итоговый флаг после подсветки")):
        yield from block(name, ["TP", "FP", "FN", "TN", "P", "R", "F1", "Accuracy", "FPR"],
                         lambda s: values(s[key], MATRIX) + rates(s[key], CLASSIFICATION))
    yield from block("Где остаётся хотя бы одно попадание",
                     ["С ошибкой", "Частично", "Потеряно на Gate", "Потеряно далее",
                      "Мимо", "Попаданий", "Среди TP, %", "Среди ошибок, %"], funnel)
    yield from block("Локализация", ["Выделено", "Эталонов", "Верных выделений", "Найдено", "P", "R", "F1"],
                     lambda s: values(s["localization"], HITS) + rates(s["localization"], PRF))
    yield from block("Символы", ["Всего", "Выделено", "Эталон", "Общих", "P", "R", "F1",
                                 "Доля, %", "Средняя, %"],
                     lambda s: values(s["char"], ("total", "predicted", "gold", "hit_gold"))
                     + rates(s["char"], (*PRF, "highlighted_fraction", "mean_highlighted_fraction")))
    if slug in ("trivia", "rushallu"):
        yield from typed(rows)
    else:
        yield "В этом наборе нет эталонной классификации ошибок по типам."


def funnel(s):
    g, r, loc = s["gate"], s["response"], s["localization"]
    n, hits = g["tp"] + g["fn"], loc["answer_hits"]
    partial = loc["partial_answers"] if loc["mode"] == "sentence" else "—"
    return [n, partial, g["fn"], g["tp"] - r["tp"], r["tp"] - hits, hits,
            pct(hits / r["tp"] if r["tp"] else None), pct(hits / n if n else None)]


def render(mixed=False):
    base = BASE.with_name("mixed-test") if mixed else BASE
    link = f"../../output/analysis/rag-datasets/{base.name}"
    run = json.loads((base / "run.json").read_text(encoding="utf-8"))
    require(run["status"] == "complete" and not run["smoke"] and set(run["completed"]) == set(SETS),
            "Expected all four complete evaluations")
    data = {slug: load(slug, run, base) for slug in SETS}
    if mixed:
        training = json.loads((BASE.parent / "mix/complete.json").read_text(encoding="utf-8"))
        require(run["spec"]["checkpoint"] == training["best_sha256"]
                and run["spec"]["step"] == training["best_step"], "Unexpected mixed checkpoint")
        intro = f"""# Все таблицы после смешанного дообучения

[Выводы](RESULTS.md) · [Парные сравнения](COMPARISON.md) · [Протокол](README.md) · [Журнал запуска]({link}/run.json)

Шаг {training['best_step']} выбран на dev. TechQA, CUAD и TRIVIA+ проверяют адаптацию на отложенных данных. RusHallu-RAG проверяет перенос за пределы обучающей смеси."""
    else:
        intro = """# Все таблицы переноса RAGTruth Echo без дообучения

[Разбор результатов](RESULTS.md) · [Краткая сводка](SUMMARY.md) · [Протокол](QUEUE.md) · [Журнал запуска](../../output/analysis/rag-datasets/baseline/run.json)"""
    intro += """

[Пары](#пары-ответов) · [Интервалы](#доверительные-интервалы-gate) · [TechQA](#techqa) · [CUAD](#cuad) · [TRIVIA+](#trivia) · [RusHallu-RAG](#rushallu-rag)

Четыре набора содержат 2 285 ответов. Ниже приведены все 45 срезов и четыре общих результата. Внутри одного разбиения каждый ответ встречается один раз. Разбиения по генератору, источнику, длине и составу ответа описывают одни и те же примеры. Складывать их между собой нельзя.

## Как читать таблицы

- **N** — число ответов. Доли и метрики приведены в процентах с двумя знаками после запятой. Прочерк означает, что показатель не определён или неприменим. При пустом знаменателе для P, R и F1 оставлен ноль по правилам исходного расчёта. Нулевые метрики при отсутствии эталонных ошибок не характеризуют качество их обнаружения.
- **Gate** оценивает весь ответ. Чем выше балл, тем вероятнее ошибка. ROC-AUC и AP (средняя точность по кривой precision–recall) характеризуют ранжирование. F1 всех получен, если считать каждый ответ ошибочным. ΔF1 показывает разницу между F1 Gate и этой базой в процентных пунктах.
- **Итоговый флаг** требует прохождения порогов Gate и символьной уверенности по 0,5 и хотя бы одного выделения после очистки. TP и FN — обнаруженные и пропущенные ошибочные ответы. FP и TN — ложные тревоги и правильно распознанные чистые ответы. P — точность среди срабатываний, R — полнота среди эталонов. Accuracy — доля верных решений, FPR — доля ложных тревог среди чистых ответов.
- **Попадания по ответам** считаются среди действительно ошибочных ответов. «Частично» означает, что ошибочна только часть предложений. «Потеряно далее» — Gate открылся, но выделений не осталось. «Мимо» — выделения есть, однако ни одно не касается эталонной ошибки. «Среди TP» использует в знаменателе только ошибочные ответы с итоговой подсветкой. Знаменатель «Среди ошибок» включает все ошибочные ответы.
- **Локализация** засчитывает попадание в предложение или спан хотя бы по одному непробельному символу. Для P считаются верные выделения, для R — найденные эталоны. Один спан может задеть несколько эталонов. На уровне предложений каждое задетое предложение считается отдельно.
- **Символы** измеряют пересечение масок, включая пробелы. «Доля» — отношение числа выделенных символов к общему числу символов. «Средняя» — среднее долей по ответам с одинаковым весом каждого ответа.
- **Контекст** измерен в токенах документов без вопроса и ответа. Позиция в RusHallu-RAG сохраняет исходное значение `rel_position_mod`. Для этого набора использованы только чистые ответы и ответы с целевыми категориями. Названия источников `ms_marco` и `msmarco` в TRIVIA+ сохранены раздельно. Расхождения в малых группах требуют проверки на дополнительных примерах."""
    blocks = [intro, *comparisons(data)]
    for slug, (_, rows) in data.items():
        blocks.extend(sections(slug, rows, link))
    command = "python3 scripts/tables_rag_transfer.py" + (" --mixed" if mixed else "")
    blocks.append("""## Воспроизведение

[Скрипт построения таблиц](../../scripts/tables_rag_transfer.py) использует только стандартную библиотеку Python. Из корня репозитория запустите `python3 scripts/tables_rag_transfer.py` для обновления или `python3 scripts/tables_rag_transfer.py --check` для проверки сохранённой версии. Скрипт сверяет контрольные суммы JSON, перечни показателей, число групп, суммы счётчиков и матрицы типов.""")
    blocks[-1] = blocks[-1].replace("python3 scripts/tables_rag_transfer.py", command)
    return "\n\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="Render the mixed checkpoint tables")
    parser.add_argument("--check", action="store_true", help="Verify existing tables without modifying them")
    args = parser.parse_args()
    text = render(args.mixed)
    out = ROOT/"docs/rag-mix/TEST_TABLES.md" if args.mixed else OUT
    if args.check:
        if not out.exists() or out.read_text(encoding="utf-8") != text:
            raise SystemExit(f"Run {Path(__file__).name} to refresh {out}")
    else:
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_text(text, encoding="utf-8")
    print(f"{out.name}: 4 datasets, {sum(EXPECTED_SLICES.values())} slices, {len(BOOT)*len(SETS)} intervals")


if __name__ == "__main__":
    main()
