"""Rebuild the four mixed-training validation reports from the saved aggregates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "output/analysis/rag-datasets/mix"
OUT = ROOT / "docs/rag-mix/DEV.md"
NAMES = {"ragtruth": "RAGTruth QA", "ragognize": "RAGognize", "techqa": "TechQA",
         "cuad": "CUAD", "trivia": "TRIVIA+"}
WEIGHTS = {"bce": 1, "tversky": 1, "ranking": .5, "gate": .2, "bio": .5, "consistency": .3}


def load():
    history = json.loads((DATA / "history.json").read_bytes())
    run = json.loads((DATA / "complete.json").read_bytes())
    raw = (DATA / "tokens.json").read_bytes()
    dev = json.loads(raw)["splits"]["dev"]
    if (run["smoke"] or run["tokens"] != hashlib.sha256(raw).hexdigest()
            or run["n_dev"] != dev["n"] or run["selection"] != "macro_localization_f1"
            or run["thresholds"] != {"g_thr": .5, "tau": .5} or run["type_loss"]
            or [r["step"] for r in history] != [math.ceil(run["steps"] * k / 4) for k in range(1, 5)]):
        raise ValueError("Unexpected validation inputs or schedule")
    for row in history:
        datasets = row["dev"]["datasets"]
        losses = row["train_loss"]
        if (datasets.keys() != NAMES.keys()
                or not math.isclose(sum(losses[k]*w for k, w in WEIGHTS.items()), losses["total"], abs_tol=1e-6)
                or not math.isclose(mean(d["localization"]["f1"] for d in datasets.values()),
                                    row["dev"]["macro_localization_f1"])):
            raise ValueError(f"Inconsistent averages at step {row['step']}")
        for key, d in datasets.items():
            ref = dev["datasets"][key]
            loc = d["localization"]
            mode = "span" if key in {"ragtruth", "ragognize"} else "sentence"
            if (loc["mode"] != mode or not 0 < loc["gold"] <= ref["spans"]
                    or (mode == "sentence" and loc["gold"] != ref["spans"])
                    or loc["gold"] != history[0]["dev"]["datasets"][key]["localization"]["gold"]):
                raise ValueError(f"Inconsistent reference intervals for {key}")
            for section in ("gate", "response"):
                c = d[section]
                if (c["tp"] + c["fn"] != ref["positive"] or c["fp"] + c["tn"] != ref["n"] - ref["positive"]
                        or any(c[k] > d["gate"][k] for k in ("tp", "fp"))):
                    raise ValueError(f"Inconsistent {section} counts for {key}")
    best = max(history, key=lambda row: row["dev"]["macro_localization_f1"])
    if best["step"] != run["best_step"] or best["dev"]["macro_localization_f1"] != run["best_dev_macro_f1"]:
        raise ValueError("Selected checkpoint is not the best on dev")
    return history, run, dev


def fmt(value):
    return f"{value:,}".replace(",", " ")


def pct(value):
    return f"{value*100:.2f}".replace(".", ",")


def table(columns, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(columns), line(["---"] + ["---:"] * (len(columns)-1)), *map(line, rows)])


def render():
    history, run, dev = load()
    best = run["best_step"]
    first = history[0]["dev"]
    delta = run["best_dev_macro_f1"] - first["macro_localization_f1"]
    out = ["# Смешанное дообучение на пяти наборах · результаты на dev",
           "[Протокол](README.md) · [Состав выборок](TABLES.md) · "
           "[История проверок](../../output/analysis/rag-datasets/mix/history.json) · "
           "[Завершение обучения](../../output/analysis/rag-datasets/mix/complete.json)",
           f"**Выбран шаг {fmt(best)} с макро-F1 локализации {pct(run['best_dev_macro_f1'])}%.** "
           f"С первой проверки на шаге {fmt(history[0]['step'])} показатель вырос на {pct(delta)} п. п. "
           "К первой проверке модель уже прошла четверть эпохи. Выигрыш относительно исходных "
           "весов проверяем [на одних и тех же тестовых примерах](RESULTS.md).",
           f"Каждый раз проверяли все {fmt(dev['n'])} ответов dev, включая {dev['positive']} с ошибкой. "
           "RusHallu-RAG в выборе весов не участвовал. Пороги Gate и top-k фиксированы на 0,5. "
           "Все метрики качества приведены в процентах. P означает точность, R — полноту.",
           "## Выбор чекпоинта",
           "Метрики в сводной таблице усреднены по пяти наборам. "
           "Каждый набор весит 20%. F1 сначала вычисляется внутри набора, затем усредняется."]
    summary, losses, locs = [], [], []
    for row in history:
        step, ds = row["step"], row["dev"]["datasets"]
        n = min(step * run["accum"], run["n"])
        def macro(section, key="f1", datasets=ds):
            return pct(mean(d[section][key] for d in datasets.values()))
        summary.append([fmt(step), fmt(n), macro("gate", "auroc"), macro("gate", "average_precision"),
                        macro("gate"), macro("response"), macro("char"), macro("localization")])
        locs.append([fmt(step), *(pct(ds[k]["localization"]["f1"]) for k in NAMES),
                     pct(row["dev"]["macro_localization_f1"])])
        losses.append([fmt(step), *(f"{row['train_loss'][k]:.5f}".replace(".", ",") for k in ("total", *WEIGHTS))])
    out += [table(["Шаг", "Ответов train", "Gate AUC", "Gate AP", "Gate F1", "Ответ F1", "Символы F1",
                   "Локализация F1"], summary),
            "### F1 локализации по наборам", table(["Шаг", *NAMES.values(), "Среднее"], locs)]

    def scores(section, fields):
        for key, label in NAMES.items():
            for row in history:
                metrics = row["dev"]["datasets"][key][section]
                yield [label, fmt(row["step"]),
                       *(fmt(metrics[k]) if isinstance(metrics[k], int) else pct(metrics[k]) for k in fields)]

    counts = ["tp", "fp", "fn", "tn"]
    prf = ["precision", "recall", "f1"]
    hit = ["predicted", "hit_predicted", "gold", "hit_gold"]
    gold = first["datasets"]["ragtruth"]["localization"]["gold"]
    out += ["## Локализация ошибки",
            "В TechQA, CUAD и TRIVIA+ достаточно подсветить хотя бы один непробельный символ ошибочного "
            "предложения. Подсветка соседнего правильного предложения снижает точность. В RAGTruth QA "
            "и RAGognize засчитывается пересечение спанов хотя бы по одному непробельному символу. "
            "Одна подсветка может задеть несколько эталонов, а несколько подсветок могут попасть в один "
            "эталон. Поэтому число верных предсказаний для P и найденных эталонов для R может различаться.",
            f"В RAGTruth QA из {dev['datasets']['ragtruth']['spans']} меток получилось {gold} уникальных "
            "интервалов. Одинаковые границы в одном ответе учитываются один раз независимо от типа ошибки.",
            table(["Набор", "Шаг", "Предсказано", "Из них верно", "Эталонов", "Из них найдено", "P", "R", "F1"],
                  scores("localization", hit + prf)),
            "## Gate",
            "Положительный ответ содержит хотя бы одну ошибку. TP и FN показывают найденные и пропущенные "
            "ответы с ошибкой, FP и TN — ложные тревоги и правильно отклонённые чистые ответы. "
            "ROC-AUC и средняя точность AP оценивают ранжирование по вероятности Gate.",
            table(["Набор", "Шаг", "N", "TP", "FP", "FN", "TN", "P", "R", "F1", "Accuracy", "ROC-AUC", "AP"],
                  scores("gate", ["n"] + counts + prf + ["accuracy", "auroc", "average_precision"])),
            "### Частота срабатываний Gate",
            "Первый процент показывает долю ответов с ошибками по разметке, второй — долю срабатываний Gate. "
            "Для сравнения взято правило, которое помечает каждый ответ как ошибочный. "
            "Последний столбец показывает разницу F1 между Gate и этим правилом в процентных пунктах.",
            table(["Набор", "Шаг", "С ошибкой", "Gate сработал", "F1 правила", "Δ F1, п. п."],
                  scores("gate", ["positive_rate", "predicted_rate", "always_one_f1", "delta_f1_vs_always_one"])),
            "## Итоговая подсветка на уровне ответа",
            "Ответ считается положительным, если после Gate, порога top-k, декодирования BIO и очистки "
            "остался хотя бы один фрагмент. Для TP здесь достаточно любой подсветки в ответе с ошибкой. "
            "Попадание в саму ошибку проверяется отдельно в таблице локализации.",
            table(["Набор", "Шаг", "TP", "FP", "FN", "TN", "P", "R", "F1"], scores("response", counts + prf)),
            "## Символьная разметка",
            "Считаются все позиции символов, включая пробелы. Пересечение показывает число позиций, "
            "вошедших в обе маски. Последний столбец показывает долю подсвеченных символов во всех ответах набора.",
            table(["Набор", "Шаг", "Подсвечено", "Эталон", "Пересечение", "P", "R", "F1", "Доля текста"],
                  scores("char", ["predicted", "gold", "hit_gold", *prf, "highlighted_fraction"])),
            "## Потери на обучении",
            "Средние накоплены с начала эпохи по всем пройденным обучающим ответам. В столбцах отдельных "
            "слагаемых даны значения до взвешивания. [Общая потеря](../../shroom/locator.py) равна "
            "BCE + Tversky + 0,5 × Ranking + 0,2 × Gate + 0,5 × BIO + 0,3 × Consistency.",
            table(["Шаг", "Общая", "BCE", "Tversky", "Ranking", "Gate", "BIO", "Consistency"], losses),
            "## Воспроизведение",
            f"SHA-256 выбранного файла `runs/rag-mix-01/train/best.pt` — `{run['best_sha256']}`.",
            "[Скрипт](../../scripts/report_rag_mix_dev.py) использует только стандартную библиотеку Python. "
            "Для сверки таблиц из корня проекта выполните `python3 scripts/report_rag_mix_dev.py --check`. "
            "Для обновления отчёта запустите ту же команду без `--check`."]
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    content = render()
    if parser.parse_args().check:
        if OUT.read_text(encoding="utf-8") != content:
            raise SystemExit("DEV.md is out of date")
    else:
        OUT.write_text(content, encoding="utf-8")
