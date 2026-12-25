"""Render both context ablations from their saved aggregate reports, offline."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/cf100/TABLES.md"
EDIT = {"contradiction": "Противоречие", "unsupported": "Нет подтверждения"}
KIND = {"dates": "Даты", "quantities": "Количество", "places": "Места",
        "people": "Люди", "polarity": "Полярность"}
MENTION = {"True": "Упоминание есть", "False": "Упоминания нет"}
GROUPS = {"all": "Все", "originally_clean": "Изначально чистые",
          "originally_positive": "Изначально с ошибкой"}


def num(v):
    if isinstance(v, float):
        return f"{v:.6f}".replace(".", ",")
    return str(v)


def table(headers, rows):
    def line(cells):
        if len(cells) != len(headers):
            raise ValueError(f"Bad table row {cells}")
        return "| " + " | ".join(map(num, cells)) + " |"
    return "\n".join([line(headers), line(["---"] + ["---:"] * (len(headers)-1)),
                      *(line(r) for r in rows)])


def require_keys(obj, keys):
    diff = set(obj) ^ set(keys)
    if diff:
        raise ValueError(f"Unmapped or missing report fields: {sorted(diff)}")


def slices(cf):
    result = [("Все", cf["all"])]
    mapping = {"by_edit": EDIT, "by_kind": KIND, "other_mention": MENTION,
               "by_edit_and_mention": {f"{k}_{m}": f"{label}, {mention.lower()}"
                                       for k, label in EDIT.items() for m, mention in MENTION.items()}}
    for field, labels in mapping.items():
        data = cf[field]
        require_keys(data, labels)
        if sum(r["n"] for r in data.values()) != cf["all"]["n"]:
            raise ValueError(f"Inconsistent groups in {field}")
        result.extend((label, data[key]) for key, label in labels.items())
    return result


def detail_tables(cf):
    groups = slices(cf)
    used = {"n"}

    def grid(columns):
        used.update(columns)
        return table(["Срез", "Пар", *columns.values()],
                     ([label, row["n"], *(row[k] for k in columns)] for label, row in groups))

    def variants(left, right, names):
        used.update((left, right))
        return table(["Срез", "Пар", *(f"{name}, {v}" for name in names
                                       for v in ("исх.", "изм.", "перефр."))],
                     ([label, row["n"], *row[left], *row[right]] for label, row in groups))

    sections = [
        "## CF100 по всем группам",
        "В каждой таблице после общей строки идут четыре разбиения тех же пар. "
        "Сначала показан вид правки, затем категория факта, наличие другого упоминания "
        "и сочетание вида правки с упоминанием. В группе с упоминанием исходное значение "
        "осталось в изменённом документе в другой роли. Складывать строки разных разбиений нельзя.",
        "### Средние оценки по трём вариантам",
        "«Исх.» означает исходный документ, «изм.» — документ с заменой факта или удалением "
        "подтверждения, «перефр.» — перефразирование с сохранением факта. Вопрос и ответ "
        "одинаковы во всех трёх вариантах. Для цели сначала усредняются вероятности символов "
        "на проверяемом участке ответа, затем полученные оценки по сюжетам.",
        variants("gate_means", "target_means", ("Gate", "Цель")),
        "### Ответы с положительным решением",
        "Gate срабатывает при оценке от 0,5. Для итоговой подсветки должны пройти оба "
        "порога и остаться хотя бы один фрагмент после очистки. В таблице приведены количества ответов.",
        variants("gate_positives", "final_positives", ("Gate", "Подсветка")),
        "### Изменения Gate и оценки цели",
        "Сравниваем изменённый документ с исходным. «Выше обоих» означает, что Gate на изменённом "
        "документе выше, чем на исходном и перефразированном. Контроль — замена исходного документа "
        "перефразированным. В последнем столбце учтена смена решения Gate в любую сторону.",
        grid({"gate_increase": "Gate вырос", "gate_switch": "Gate 0 → 1",
              "gate_edit_above_both": "Выше обоих", "target_score_increased": "Оценка цели выросла",
              "gate_control_changes": "Gate сменился в контроле"}),
        "### Размер изменения Gate",
        "Для каждого сюжета Δ — изменение Gate после правки. Контрольное отклонение — модуль разности "
        "Gate между исходным документом и перефразированием. Последний столбец сравнивает эти величины "
        "внутри каждой пары до усреднения.",
        grid({"mean_gate_delta": "Среднее Δ", "mean_abs_control_delta": "Среднее отклонение в контроле",
              "gate_edit_larger_than_control_change": "Пар с Δ больше отклонения"}),
        "### Переключения итоговой подсветки",
        "Первые два счётчика сравнивают исходный и изменённый документы. «Контроль сменился» означает "
        "различие между исходным документом и перефразированием. «Оба чисты» требует отсутствия "
        "подсветки в этих двух вариантах. В последнем столбце подсвечен только изменённый вариант.",
        grid({"final_switch": "0 → 1", "reversed": "1 → 0", "controls_changed": "Контроль сменился",
              "original_and_control_clean": "Оба чисты",
              "both_controls_clean_edit_positive": "Только после правки"}),
        "### Потери при фильтрации после правки документа",
        "В столбце top-k учтены только ответы, уже прошедшие Gate. «Без подсветки» — часть прошедших "
        "оба порога, у которой не осталось фрагмента.",
        grid({"blocked_by_gate": "Отсечено Gate", "blocked_by_topk_after_gate": "Отсечено top-k",
              "both_thresholds_pass": "Прошли оба порога", "empty_after_passing": "Из них без подсветки"}),
        "### Локализация после правки",
        "Попадание требует хотя бы одного общего символа с целью. Полное покрытие допускает лишнюю "
        "подсветку. Для попадания с типом нужен хотя бы один пересекающийся фрагмент нужного класса. "
        "IoU равен отношению размера пересечения масок к размеру их объединения. Он усредняется по всем вариантам группы с правкой документа.",
        grid({"hits_if_raw_bio": "Попаданий BIO до фильтров", "hits": "Итоговых попаданий",
              "full_coverage": "Покрыта вся цель", "hits_with_correct_type": "Попаданий с типом",
              "mean_edited_iou": "Средний IoU"}),
        "### Диагностика границ после правки",
        "Первый показатель требует совпадения всей посимвольной маски BIO с целью до обработки. "
        "Для второго достаточно одного итогового интервала с теми же границами. Два последних "
        "столбца исключают любые дополнительные интервалы.",
        grid({"exact_mask_if_raw_bio": "Точная маска BIO", "exact": "Есть точный интервал",
              "only_exact": "Только точный", "only_exact_typed": "Только точный с верным типом"}),
        "### Одновременная проверка решения и локализации",
        "Первые два столбца метрик требуют переключения итоговой подсветки с 0 на 1 после правки. "
        "Строгий критерий для тройки требует двух чистых контрольных ответов и единственного "
        "точного фрагмента верного типа на изменённом документе.",
        grid({"switched_with_hit": "Переключение с попаданием",
              "switched_with_typed_hit": "С попаданием и верным типом",
              "all_three_strict": "Строгий критерий для тройки"}),
    ]
    for _, row in groups:
        require_keys(row, used)
    return sections


def prf(rows):
    cols = ("support", "tp", "fp", "fn", "precision", "recall", "f1")
    body = []
    for label, data in rows:
        require_keys(data, (*cols, "tn") if "tn" in data else cols)
        body.append([label, *[data[k] for k in cols[:4]], data.get("tn", "—"),
                     *[data[k] for k in cols[4:]]])
    return table(["Уровень", "В эталоне", "TP", "FP", "FN", "TN", "Точность", "Полнота", "F1"], body)


def main_metrics(cf):
    m, gate, types = cf["primary_200"], cf["gate_ranking_200"], cf["types_on_gold"]
    require_keys(m, ("n", "response", "char", "typed_char", "exact_span", "exact_typed_span"))
    require_keys(m["typed_char"], ("micro", "per_class", "macro_f1"))
    require_keys(gate, ("auroc", "average_precision", "positive_rate"))
    require_keys(types, ("n", "accuracy", "macro_f1", "per_class", "confusion"))
    for data in (m["typed_char"]["per_class"], types["per_class"], types["confusion"],
                 *types["confusion"].values()):
        require_keys(data, EDIT)
    return [
        f"## CF100 на {m['n']} основных входах",
        "В расчёт входят исходный и изменённый документы каждой пары. Перефразирования "
        "оцениваются отдельно как контроль. TP — верно найденные положительные примеры, "
        "FP — ложные тревоги, FN — пропуски, TN — верно распознанные отрицательные примеры. "
        "Прочерк означает, что соответствующего счётчика нет в отчёте.",
        prf([("Ответ", m["response"]), ("Символы", m["char"]),
             ("Символы с типом, микро", m["typed_char"]["micro"]),
             *((f"Символы, {v.lower()}", m["typed_char"]["per_class"][k]) for k, v in EDIT.items()),
             ("Точные интервалы", m["exact_span"]), ("Точные интервалы с типом", m["exact_typed_span"])]),
        table(["Показатель", "Значение"], [
            ("Доля ответов с ошибкой", gate["positive_rate"]),
            ("Gate ROC-AUC", gate["auroc"]), ("Gate Average Precision", gate["average_precision"]),
            ("Макро-F1 по типизированным символам", m["typed_char"]["macro_f1"])]),
        "### Классификатор на эталонных границах",
        "MLP получает границы из разметки. По строкам матрицы указан эталонный класс, "
        "по столбцам — предсказанный. Эти показатели изолируют классификацию от поиска границ.",
        table(["Эталон", *EDIT.values()], ([v, *(types["confusion"][k][p] for p in EDIT)]
                                           for k, v in EDIT.items())),
        prf([(v, types["per_class"][k]) for k, v in EDIT.items()]),
        table(["Фрагментов", "Доля верных классификаций", "Макро-F1"],
              [[types["n"], types["accuracy"], types["macro_f1"]]]),
    ]


def shuffled(report):
    require_keys(report, (*GROUPS, "split", "seed", "epoch", "thresholds",
                          "original_gate_max_abs_diff_vs_training", "note", "bootstrap", "original_labels"))
    gate = report["thresholds"]
    require_keys(gate, ("g_thr", "tau"))
    rows = [(label, report[key]) for key, label in GROUPS.items()]
    fields = ("gate_mean", "gate_median", "gate_pass", "flagged", "mean_char_coverage")
    counts = {"gate_increased": "Gate вырос", "gate_decreased": "Gate снизился",
              "sources_with_mean_gate_increase": "Источников с ростом среднего Gate",
              "flips_0_to_1": "Подсветка 0 → 1", "flips_1_to_0": "Подсветка 1 → 0",
              "changed_mask": "Маска изменилась"}
    for _, row in rows:
        require_keys(row, (*fields, *counts, "n", "sources", "mean_gate_shift",
                           "mean_abs_gate_shift", "paired_delta_interval95"))
        require_keys(row["paired_delta_interval95"], ("gate", "flagged_rate", "coverage"))
    agree = report["original_labels"]
    require_keys(agree, ("correct", "shuffled"))
    measures = {"iou": "Средний IoU", "dirty_iou": "IoU на исходно ошибочных ответах",
                "response_f1": "F1 по ответам", "char_f1": "F1 по символам",
                "typed_char_f1": "Микро-F1 по символам с типом"}
    ranking = {"auroc": "Gate ROC-AUC", "average_precision": "Gate Average Precision",
               "positive_rate": "Доля исходно ошибочных ответов"}
    a, b = agree["correct"], agree["shuffled"]
    for entry in (a, b):
        require_keys(entry, (*measures, "ranking"))
        require_keys(entry["ranking"], ranking)
    shifts = []
    for label, r in rows:
        for k, name, delta in (
            ("gate", "Средний Gate", r["mean_gate_shift"]),
            ("flagged_rate", "Доля ответов с подсветкой", (r["flagged"][1]-r["flagged"][0])/r["n"]),
            ("coverage", "Среднее покрытие", r["mean_char_coverage"][1]-r["mean_char_coverage"][0])):
            shifts.append([label, name, delta, *r["paired_delta_interval95"][k]])
    return [
        "## Перемешивание документов на RAGTruth QA",
        "Каждой группе ответов на один вопрос подставили один чужой комплект документов. "
        "Вопрос и ответ оставались прежними. Один источник может давать и чистые, и ошибочные "
        "ответы, поэтому числа источников в двух подгруппах не складываются.",
        table(["Выборка", "Эпоха", "Seed", "Порог Gate", "Порог top-k", "Макс. расхождение Gate"],
              [[report["split"], report["epoch"], report["seed"], gate["g_thr"], gate["tau"],
                report["original_gate_max_abs_diff_vs_training"]]]),
        "Максимальное расхождение сравнивает исходный Gate при повторном прогоне с оценкой, "
        "сохранённой на этапе обучения. В таблице ниже покрытие — средняя доля подсвеченных символов "
        "в ответе. Счётчик Gate учитывает прохождение первого порога, подсветка — итоговый результат.",
        table(["Срез", "Документы", "Ответов", "Источников", "Средний Gate", "Медиана Gate",
               "Прошли Gate", "С подсветкой", "Покрытие"],
              ([label, variant, r["n"], r["sources"], *(r[k][i] for k in fields)]
               for label, r in rows for i, variant in enumerate(("Исходные", "Чужие")))),
        "### Изменения по ответам и источникам",
        table(["Срез", *counts.values()], ([label, *(r[k] for k in counts)] for label, r in rows)),
        table(["Срез", "Среднее изменение Gate", "Средний модуль изменения Gate"],
              ([label, r["mean_gate_shift"], r["mean_abs_gate_shift"]] for label, r in rows)),
        "### Парные изменения с 95%-ми интервалами",
        "Из значения после подмены вычитается исходное значение. Изменения долей указаны "
        "в долях единицы. В 5 000 повторных выборках с возвращением ответы на один вопрос "
        "выбирались вместе. Перестановка оставалась фиксированной, seed 13.",
        table(["Срез", "Показатель", "Изменение", "Нижняя граница", "Верхняя граница"], shifts),
        "### Согласие с исходной разметкой",
        "После подмены исходные метки перестают описывать новый контекст. Снижение показателей "
        "в последнем столбце измеряет потерю согласия с прежними метками. Для оценки правильности "
        "после подмены нужна новая разметка.",
        table(["Показатель", "Исходные документы", "Чужие документы"],
              [[label, a[k], b[k]] for k, label in measures.items()] +
              [[label, a["ranking"][k], b["ranking"][k]] for k, label in ranking.items()]),
    ]


def render():
    cf = json.loads((ROOT / "output/cf100/report.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "output/ragtruth/comparison.json").read_text(encoding="utf-8"))
    require_keys(cf, ("order", "all", "by_edit", "by_kind", "other_mention", "by_edit_and_mention",
                      "primary_200", "gate_ranking_200", "types_on_gold"))
    if cf["order"] != ["original", "edited", "paraphrase"]:
        raise ValueError("Unexpected CF100 variant order")
    with (ROOT / "output/cf100/cases.csv").open(encoding="utf-8-sig", newline="") as f:
        n = sum(1 for _ in csv.DictReader(f))
    with (ROOT / "output/ragtruth/pairs.jsonl").open(encoding="utf-8") as f:
        n_pairs = sum(1 for line in f if line.strip())
    if (n != cf["all"]["n"] or cf["primary_200"]["n"] != 2*n or n_pairs != report["all"]["n"]):
        raise ValueError("Source counts differ from the reports")
    parts = [
        "# Все таблицы двух экспериментов с заменой контекста",
        "[Изменение одного факта в CF100](RESULTS.md) · "
        "[Перемешивание документов RAGTruth QA](../ragtruth/CONTEXT.md)",
        "В CF100 после правки документа ожидается подсветка, поскольку документ перестаёт подтверждать "
        "конкретную деталь неизменного ответа. Перемешивание RAGTruth QA проверяет чувствительность "
        "к подмене документов целиком. В обоих опытах используется чекпоинт четвёртой эпохи RAGTruth Echo. "
        "Оценки и доли приведены от 0 до 1 с округлением до шести знаков. Счётчики указаны целиком.",
        *main_metrics(cf), *detail_tables(cf), *shuffled(report),
        "## Данные и повторная сборка",
        "Для CF100 доступны [сводка](../../output/cf100/report.json) и [все пары в CSV](../../output/cf100/cases.csv). "
        "Для RAGTruth QA доступны [сводка](../../output/ragtruth/comparison.json) и "
        "[попарные изменения](../../output/ragtruth/pairs.jsonl).",
        "Из корня проекта выполните `python3 scripts/tables_context.py`. Для проверки совпадения "
        "таблиц с текущими данными без перезаписи используйте `python3 scripts/tables_context.py --check`. "
        "Достаточно стандартной библиотеки Python.",
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Detect stale tables without rewriting files")
    args = parser.parse_args()
    text = render()
    if args.check:
        if OUT.read_text(encoding="utf-8") != text:
            raise SystemExit("Context tables are stale")
    else:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_text(text, encoding="utf-8")
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
