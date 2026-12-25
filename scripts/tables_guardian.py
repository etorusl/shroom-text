"""Rebuild the Guardian appendix from published aggregates using only Python's stdlib."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "output" / "guardian"
OUTPUT = ROOT / "docs" / "guardian" / "TABLES.md"
GROUPS = {
    "overall": "Вся выборка",
    "by_kind": "Формат хода",
    "by_domain": "Предметная область",
    "by_origin": "Источник",
    "by_tokens": "Длина полного входа в токенах",
    "by_truncated": "Обрезка входа",
}
COUNTS = {"n": "Ходов", "tp": "TP", "fp": "FP", "fn": "FN", "tn": "TN"}
RATES = {"positive_rate": "Доля ошибок", "predicted_rate": "Доля тревог", "accuracy": "Accuracy"}
SCORES = {
    "precision": "Precision", "recall": "Recall", "f1": "F1",
    "auroc": "ROC-AUC", "average_precision": "AP",
    "always_one_f1": "F1 всегда 1", "delta_f1_vs_always_one": "ΔF1",
}
# Snapshot of the original pre-run training plan, kept verbatim for comparison.
PLAN = """| Параметр | Значение |
|---|---|
| Обучение | 18 550 ходов, из них 8 289 с ошибкой. Всего 124 275 393 токена |
| Валидация | 500 ходов, 222 с ошибкой |
| Тест | Все 512 ходов из пилота, 132 с ошибкой |
| Режим | 1 эпоха на запуск, 1 160 обновлений, seed 13 |
| Градиенты | 1 пример за раз, накопление на 16 примерах, норма до 1 |
| Оптимизатор | AdamW, максимальный LR 0,0002 для головы с LayerMix, 0,00005 для LoRA |
| Расписание | Разогрев 5% шагов, затем косинусное снижение до 10% от максимума |
| Отбор | Наибольший ROC-AUC на валидации после шагов 290, 580, 870 и 1 160 |
| Оценка | Сохранённая лучшая модель на тесте, фиксированный порог 0,5 |"""


def read(filename):
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def check_scores(metrics, cross):
    """Match every CSV row and field to JSON, including nulls and repeated totals."""
    groups = {"overall": {"all": metrics["overall"]}}
    groups.update({key: value for key, value in metrics.items() if key.startswith("by_")})
    if groups.keys() != GROUPS.keys():
        raise ValueError("Unexpected groups in metrics.json")
    expected = {(g, k): values for g, items in groups.items() for k, values in items.items()}
    with (DATA / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            key = record.pop("group"), record.pop("value")
            values = {k: float(v) if v else None for k, v in record.items()}
            if values != expected.pop(key):
                raise ValueError(f"CSV/JSON mismatch for {key}")
    if expected:
        raise ValueError(f"Rows missing from CSV: {list(expected)}")
    fields = COUNTS | RATES | SCORES
    for name, entries in [*groups.items(), ("cross", cross)]:
        keys = set(fields) | ({"long_inputs"} if name == "cross" else set())
        for value, row in entries.items():
            if row.keys() != keys or row["n"] != sum(row[k] for k in ("tp", "fp", "fn", "tn")):
                raise ValueError(f"Invalid columns or confusion matrix for {name}/{value}")
        for key in COUNTS:
            if sum(row[key] for row in entries.values()) != metrics["overall"][key]:
                raise ValueError(f"Inconsistent total for {name}/{key}")
    long_count = sum(row["n"] for k, row in groups["by_tokens"].items()
                     if int(k.split("-")[0]) > 8192)
    if sum(row["long_inputs"] for row in cross.values()) != long_count:
        raise ValueError("Long input counts disagree")
    return groups


def number(x):
    if x is None:
        return "—"
    if isinstance(x, int):
        return str(x)
    return f"{x:.4f}".replace(".", ",")


def table(headers, rows, left=1):
    def line(cells):
        if len(cells) != len(headers):
            raise ValueError("Unexpected table width")
        return "| " + " | ".join(map(str, cells)) + " |"
    alignment = [":---"] * left + ["---:"] * (len(headers) - left)
    return "\n".join([line(headers), line(alignment), *(line(row) for row in rows)])


def score_tables(entries, cross=False):
    counts = dict(COUNTS)
    if cross:
        counts["long_inputs"] = "> 8 192"
    for fields in (counts | RATES, SCORES):
        rows = ([f"`{key}`", *(number(row[k]) for k in fields)] for key, row in entries.items())
        yield table(["Срез", *fields.values()], rows)


def render():
    metrics = read("metrics.json")
    cross = read("by_origin_kind.json")
    groups = check_scores(metrics, cross)
    intervals = {"all": metrics["bootstrap"], **read("kind_intervals.json")}
    sections = [
        "# Guardian · полные таблицы пилота",
        "[Результаты и интерпретация](RESULTS.md) · [Обучение бинарной головы](TRAINING.md)",
        f"Замороженный Gate из RAGTruth Echo. Тревога при оценке от {number(metrics['threshold'])}. "
        f"Здесь приведены все {sum(map(len, groups.values()))} строки [сводного CSV](../../output/guardian/summary.csv) "
        f"и {len(cross)} сочетаний источника и формата из [отдельной разбивки](../../output/guardian/by_origin_kind.json). "
        "Каждый разрез описывает одни и те же ходы. Суммировать разные разрезы нельзя.",
        "В первой таблице каждого раздела TP и FN обозначают обнаруженные и пропущенные ошибки, "
        "FP и TN — ложные тревоги и верно распознанные корректные ходы. "
        "Во второй таблице AP означает Average Precision. «F1 всегда 1» относится к правилу "
        "«считать каждый ход ошибочным». ΔF1 равна F1 модели минус F1 этого правила.",
        "Все доли и метрики округлены до четырёх знаков. ΔF1 выражена в долях единицы. "
        "Прочерк означает, что ROC-AUC или AP не определена. При нулевом знаменателе "
        "precision, recall и F1 равны нулю. Значения с полной точностью доступны в "
        "[JSON пилота](../../output/guardian/metrics.json).",
    ]
    for key, label in GROUPS.items():
        sections.extend([f"## {label}", *score_tables(groups[key])])
    sections.extend(["## Источник и формат хода",
                     "В столбце «> 8 192» указано число входов длиннее 8 192 токенов.",
                     *score_tables(cross, cross=True),
                     "## Интервалы неопределённости",
                     "Кластерный бутстрэп использует связанные ходы как единицу повторной выборки. "
                     "Сохранены интервалы для всего пилота и [двух форматов](../../output/guardian/kind_intervals.json). "
                     "Для шести смешанных ходов отдельный интервал не рассчитывали."])
    meta = [[key, info["group"], info["n_clusters"], info["draws"], info["seed"]]
            for key, info in intervals.items()]
    sections.append(table(["Срез", "Группировка", "Групп", "Повторов", "Seed"], meta, left=2))
    names = RATES | SCORES
    for key, info in intervals.items():
        scores = metrics["overall"] if key == "all" else metrics["by_kind"][key]
        rows = []
        for field, estimate in info["estimates"].items():
            if scores[field] != estimate["value"]:
                raise ValueError(f"Inconsistent interval estimate for {key}/{field}")
            low, high = estimate["interval95"]
            rows.append([names[field], number(estimate["value"]), number(low), number(high),
                         estimate["valid_draws"]])
        sections.extend([f"### Срез `{key}`", table(
            ["Метрика", "Оценка", "Нижняя граница 95%", "Верхняя граница 95%", "Допустимых повторов"], rows)])
    sections.extend(["## Приложение · исходный план обучения",
                     "Таблица сохранена в первоначальном виде. Выполнены оба смоука. В основном запуске "
                     "с переносом сохранилось 32 обновления. Обучение с новой инициализацией отменили. "
                     "Полная валидация и итоговая оценка в этом плане остались невыполненными.",
                     PLAN, "Для сборки таблиц из опубликованных агрегатов выполните "
                     "`python3 scripts/tables_guardian.py` из корня проекта. "
                     "[Скрипт сборки](../../scripts/tables_guardian.py) использует только стандартную библиотеку Python."])
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    if args.check:
        if text != OUTPUT.read_text(encoding="utf-8"):
            raise SystemExit("Guardian tables are stale")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(text, encoding="utf-8")
    print(OUTPUT.relative_to(ROOT))
