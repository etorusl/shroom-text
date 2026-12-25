"""Measure region coverage without requiring exact boundaries or error types."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/ragtruth-echo"
OUT = ROOT / "output/overlap"
DOC = ROOT / "docs/overlap/RESULTS.md"
DATASETS = {
    "RAGTruth QA": ("ragtruth-qa", "test", 875),
    "RAGognize": ("ragognize", "ragognize-test", 11124),
}
RULES = {"overlap": -1, "gap_10": 10}


def read_unique(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for record in map(json.loads, stream):
            uid = record["id"]
            if uid in rows:
                raise ValueError(f"{path}: duplicate ID {uid}")
            rows[uid] = record
    return rows


def intervals(labels, length):
    result = set()
    for span in labels:
        a, b = span["start"], span["end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= length:
            raise ValueError(f"Bad interval [{a}, {b}) for length {length}")
        result.add((a, b))
    return sorted(result)


def extract(dataset, test, predictions):
    gold = read_unique(test)
    pred = read_unique(predictions)
    if not gold or gold.keys() != pred.keys():
        raise ValueError(f"{dataset}: empty split or unmatched IDs")
    for uid, item in gold.items():
        meta = item["meta"]
        length = len(item["response"])
        yield dict(dataset=dataset, id=uid, model=meta["model"], answerable=meta.get("answerable"),
                   gold=intervals(item["labels"], length),
                   predicted=intervals(pred[uid]["labels"], length))


def measurements(rows, gap):
    """Count each interval at most once per direction. Adjacent spans have gap zero."""
    answers = flagged = positive = both = hit = 0
    gold = predicted = gold_flagged = gold_hit = pred_hit = 0
    for row in rows:
        ref, pred = row["gold"], row["predicted"]
        answers += 1
        positive += bool(ref)
        flagged += bool(pred)
        both += bool(ref and pred)
        gold += len(ref)
        predicted += len(pred)
        if pred:
            gold_flagged += len(ref)
        matched_ref, matched_pred = set(), set()
        for i, (a, b) in enumerate(ref):
            for j, (c, d) in enumerate(pred):
                if max(c - b, a - d) <= gap:
                    matched_ref.add(i)
                    matched_pred.add(j)
        hit += bool(matched_ref)
        gold_hit += len(matched_ref)
        pred_hit += len(matched_pred)

    def ratio(a, b):
        return a / b if b else None

    return dict(n=answers, gold_answers=positive, predicted_answers=flagged,
                both_positive=both, hit_answers=hit, answer_precision=ratio(hit, flagged),
                answer_recall=ratio(hit, positive), hit_given_both=ratio(hit, both),
                gold_spans=gold, pred_spans=predicted, hit_gold_spans=gold_hit,
                hit_pred_spans=pred_hit, span_precision=ratio(pred_hit, predicted),
                span_recall=ratio(gold_hit, gold), gold_spans_in_flagged=gold_flagged,
                span_recall_in_flagged=ratio(gold_hit, gold_flagged))


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        ds = row["dataset"]
        groups[ds, "test", "all"].append(row)
        groups[ds, "model", row["model"]].append(row)
        if row["answerable"] is not None:
            value = "Answerable" if row["answerable"] else "Unanswerable"
            groups[ds, "answerability", value].append(row)
            groups[ds, "model_answerability", row["model"] + "/" + value].append(row)
    for dataset, group, value in sorted(groups):
        for rule, gap in RULES.items():
            yield dict(dataset=dataset, group=group, value=value, rule=rule,
                       **measurements(groups[dataset, group, value], gap))


def markdown(results, report=DOC, output=OUT, offsets=OUT / "offsets.jsonl.gz"):
    def pct(x):
        return "—" if x is None else f"{100 * x:.2f}%".replace(".", ",")

    lines = ["""# Насколько близко подсветка попадает к ошибке

На отложенных ответах RAGTruth QA и RAGognize измеряем, помогает ли подсветка найти проблемное место в тексте. Использованы итоговые интервалы детектора после обоих порогов и обработки границ. Веса и пороги сохранены. Тип ошибки не учитывается.

[Полные таблицы по всем группам](TABLES.md)

## Правила попадания

- **Пересечение** требует хотя бы одного общего символа.
- **Зазор ≤ 10** допускает также соседние выделения и до десяти символов между интервалами. Это дополнительная проверка чувствительности к выбору допуска. Десять символов выбраны для иллюстрации.
- Для интервалов `[a,b)` и `[c,d)` считаем `max(c-b, a-d)`. При пересечении значение отрицательно, при соприкосновении равно нулю. Координаты отсчитываются в исходной строке Python от нуля, правая граница исключена.
- **P по спанам** — доля всех выделений модели, попавших хотя бы в одну ошибку. **R по спанам** — доля всех размеченных ошибок с хотя бы одним попаданием. Совпадающие координаты внутри ответа учитываются один раз. Один длинный фрагмент может задеть несколько коротких, поэтому числители у P и R могут различаться.
- **P по ответам** — доля ответов с попаданием среди всех ответов, которые модель пометила. **R по ответам** — доля ответов с попаданием среди всех ответов с ошибкой. Для попадания достаточно одной подходящей пары интервалов. Обычная метрика обнаружения по ответам засчитывает даже выделение в другой части ошибочного ответа.
- Счётчики суммируются по всему срезу. Прочерк означает нулевой знаменатель. Широкая подсветка может завысить частоту попаданий. Её избыточность дополнительно отражают символьные метрики в отчётах [RAGTruth QA](../ragtruth/RESULTS.md) и [RAGognize](../ragognize/RESULTS.md).

## Результаты по выборкам

| Выборка | Правило | P по спанам | R по спанам | P по ответам | R по ответам |
|---|---|---:|---:|---:|---:|"""]
    for row in results:
        if row["group"] != "test":
            continue
        rule = "Пересечение" if row["rule"] == "overlap" else "Зазор ≤ 10"
        cells = [f"{pct(row[metric])} ({row[top]}/{row[base]})" for metric, top, base in (
            ("span_precision", "hit_pred_spans", "pred_spans"),
            ("span_recall", "hit_gold_spans", "gold_spans"),
            ("answer_precision", "hit_answers", "predicted_answers"),
            ("answer_recall", "hit_answers", "gold_answers"))]
        lines.append("| " + " | ".join([row["dataset"], rule] + cells) + " |")
    lines.append("""
## Локализация, когда детектор уже заметил ошибочный ответ

Здесь оставлены только ответы, где есть и эталонная ошибка, и хотя бы одна подсветка. Этот срез исключает пропуски на уровне ответа. Для общей полноты нужны значения из таблицы выше.
""")
    for r in results:
        if r["group"] != "test" or r["rule"] != "overlap":
            continue
        lines.append(f"- **{r['dataset']}**. Есть пересечение в {r['hit_answers']} из "
                     f"{r['both_positive']} ответов ({pct(r['hit_given_both'])}). "
                     f"Затронуто {r['hit_gold_spans']} из {r['gold_spans_in_flagged']} "
                     f"ошибок ({pct(r['span_recall_in_flagged'])}). "
                     "Число эталонных фрагментов в ответах без подсветки — "
                     f"{r['gold_spans'] - r['gold_spans_in_flagged']}.")
    for ds in DATASETS:
        lines.append(f"""
## {ds} по группам

Для обеих единиц анализа сначала приведены точность и полнота при пересечении, затем при зазоре до 10 символов. В столбце «С ошибками» указано число ответов с разметкой ошибки. Малые группы дают нестабильные оценки.

| Группа | Ответы | С ошибками | P / R спанов | P / R спанов ≤ 10 | P / R ответов | P / R ответов ≤ 10 |
|---|---:|---:|---:|---:|---:|---:|""")
        groups = defaultdict(dict)
        for r in results:
            if r["dataset"] == ds and r["group"] in ("model", "answerability"):
                groups[r["value"]][r["rule"]] = r
        for name, pair in groups.items():
            cells = [name, str(pair["overlap"]["n"]), str(pair["overlap"]["gold_answers"])]
            for level in ("span", "answer"):
                for key in RULES:
                    cells.append(" / ".join(pct(pair[key][f"{level}_{m}"]) for m in ("precision", "recall")))
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("""
## Пересчёт

Из корня проекта запустите `python3 scripts/report_overlap.py --offline`. Нужен только Python 3.12. Файл [offsets.jsonl.gz](offsets.jsonl.gz) содержит ID, выборку, генератор, признак достаточности документов при наличии и координаты обеих сторон без исходных текстов.

Чтобы заново собрать интервалы из первичных данных, подготовьте [обе тестовые выборки](../../RAG_DATA.md) и выполните `python3 scripts/report_overlap.py`. Скрипт сопоставляет строки по ID с файлами `runs/ragtruth-echo/test/predictions.jsonl` и `runs/ragtruth-echo/ragognize-test/predictions.jsonl`. Все группы, включая сочетания генератора и достаточности документов, доступны в [CSV](summary.csv) и [JSON](metrics.json).

Источники разметки и условия использования приведены в [описании данных](../../RAG_DATA.md). Часть RAGognize в файле интервалов преобразована из данных Fabian Ridder, Laurin Lessel и Malte Schilling и распространяется по [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
""")
    links = {
        "TABLES.md": DOC.with_name("TABLES.md"),
        "../ragtruth/RESULTS.md": ROOT / "docs/ragtruth/RESULTS.md",
        "../ragognize/RESULTS.md": ROOT / "docs/ragognize/RESULTS.md",
        "../../RAG_DATA.md": ROOT / "docs/RAG_DATA.md",
        "offsets.jsonl.gz": offsets,
        "summary.csv": output / "summary.csv",
        "metrics.json": output / "metrics.json",
    }
    text = "\n".join(lines)
    for label, path in links.items():
        target = Path(os.path.relpath(path, report.parent)).as_posix()
        text = text.replace(f"]({label})", f"]({target})")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use published offsets without raw data")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.offline:
        with gzip.open(OUT / "offsets.jsonl.gz", "rt", encoding="utf-8") as source:
            rows = list(map(json.loads, source))
    else:
        rows = [r for ds, (data, run, _) in DATASETS.items()
                for r in extract(ds, ROOT / "data" / data / "test.jsonl", RUN / run / "predictions.jsonl")]
    if (Counter(r["dataset"] for r in rows) != {k: v[2] for k, v in DATASETS.items()}
            or len({(r["dataset"], r["id"]) for r in rows}) != len(rows)):
        raise ValueError("Unexpected split sizes or duplicate IDs")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.offline:
        with (args.out / "offsets.jsonl.gz").open("wb") as target:
            with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed:
                for row in rows:
                    compressed.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    results = list(grouped(rows))
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = DOC if args.out.resolve() == OUT.resolve() else args.out / "RESULTS.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    offsets = (OUT if args.offline else args.out) / "offsets.jsonl.gz"
    report.write_text(markdown(results, report, args.out, offsets), encoding="utf-8")
    print(f"{len(rows)} responses, {len(results)} group/rule combinations")


if __name__ == "__main__":
    main()
