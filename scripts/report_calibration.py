"""Render calibration results from completed jobs, including partially finished queues."""
import argparse
import hashlib
import json
from pathlib import Path


METHODS = {
    "baseline": "Исходные пороги", "grid": "Перебор порогов",
    "platt": "Platt", "isotonic": "Изотоническая регрессия", "beta": "Beta",
    "joint_bce": "Логистическая регрессия · BCE",
    "joint_brier": "Логистическая регрессия · Brier",
    "mlp_bce": "MLP · BCE", "mlp_brier": "MLP · Brier",
}
SOURCES = {"techqa": "TechQA", "cuad": "CUAD", "trivia": "TRIVIA+"}


def number(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}".replace(".", ",")


def pct(x):
    return number(x * 100, 2) if x is not None else "—"


def pair(a, b):
    return f"{a} / {b}"


def pr(result):
    return pair(pct(result["precision"]), pct(result["recall"]))


def threshold(policy):
    if "threshold" in policy:
        return number(policy["threshold"], 6)
    return pair(number(policy["g_thr"], 2), number(policy["tau"], 2))


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return [line(columns), line(["---"] + ["---:"] * (len(columns)-1)),
            *(line(r) for r in rows), ""]


def read_jobs(folder, n_dev):
    jobs, details = {}, {}
    for method in METHODS:
        path = folder / method / "complete.json"
        if not path.is_file():
            continue
        job = json.loads(path.read_text(encoding="utf-8"))
        if (job["status"] != "complete" or job["method"] != method
                or job["smoke"] or job["n_dev"] != n_dev):
            raise ValueError(f"Unexpected run in {path}")
        jobs[method] = job
        metrics = path.with_name("metrics.json")
        if metrics.is_file():
            data = metrics.read_bytes()
            expected = job.get("files", {}).get(metrics.name)
            if expected and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Incorrect digest for {metrics}")
            details[method] = json.loads(data)
    return jobs, details


def section(folder, title, size):
    jobs, details = read_jobs(folder, size)
    lines = [f"## {title}", "", f"Завершено {len(jobs)} из {len(METHODS)} вариантов.", ""]
    responses, scores, relocation, sources = [], [], [], []
    for method, name in METHODS.items():
        if method not in jobs:
            responses.append([name, "Ожидается"] + ["—"] * 6)
            continue
        job = jobs[method]
        dev, response = job["dev"], job["response"]
        responses.append([name, threshold(job["policy"]), pr(dev), pr(response),
                          pct(response["f1"]), pair(response["tp"], response["fp"]),
                          pct(job["sentence_f1"]), pct(job["hit_recall"])])
        c = job["calibration"]
        scores.append([name, number(c["brier"]), number(c["nll"]), pct(c["ece"]), pct(c["auroc"])])
        natural, move = job["natural"], job["move"]
        relocation.append([name, natural["move"], natural["hit_both"], natural["hit"],
                           natural["n"] - natural["clean"], move["move"], move["hit_both"]])
        if method in details:
            row = [name]
            for source in SOURCES:
                entry = details[method][source]
                row.extend([pr(entry["response"]), pct(entry["localization"]["f1"])])
            sources.append(row)
    lines += table(["Метод", "Порог", "Dev P / R", "Test P / R", "F1 ответов", "TP / FP",
                    "F1 предложений", "Попадания, %"], responses)
    if not jobs:
        return lines
    ceiling = pct(next(iter(jobs.values()))["bio_ceiling"])
    lines += [f"При снятии обоих фильтров BIO даёт подсветку в {ceiling}% ответов с ошибкой. "
              "Это предел полноты по ответам для данного декодера.", "",
              "### Вероятность ошибки в ответе", ""]
    lines += table(["Метод", "Brier", "NLL", "ECE, %", "ROC-AUC, %"], scores)
    if sources:
        lines += ["### Тест по источникам", ""]
        columns = ["Метод"]
        for label in SOURCES.values():
            columns.extend([f"{label} P / R", f"{label} F1 предложений"])
        lines += table(columns, sources)
    lines += ["### Перенос подсветки", ""]
    lines += table(["Метод", "Длинные строго / 30", "Обе позиции / 30", "Попадания / 60",
                    "Ложные тревоги / 30", "Короткие строго / 50", "Обе позиции / 50"], relocation)
    return lines


def audit_section(root):
    path = root / "diagnostics.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    stages = data["breakdown"]["english"]
    lines = ["## Пределы калибровки", "",
             "У исходного Mixed 144 пропуска из 393 ответов с ошибкой. В 42 случаях символьный "
             "декодер уже подготовил фрагмент, но пороги его скрыли. Ещё в 63 ответах BIO "
             "присвоил каждому символу метку O, а в 39 все выделения после очистки оказались "
             "короче трёх символов. В том числе 18 раз весь ответ был короче трёх символов.", "",
             "В таблице показаны решения фильтров при порогах 0,5 и состояние подсветки до применения "
             "фильтров. Первые четыре строки относятся к ответам с ошибкой.", ""]
    rows = []
    for key, label in (("both","Прошли оба порога"),("gate_only","Прошли только Gate"),
                       ("topk_only","Прошли только top-k"),("neither","Оба ниже порога"),
                       ("clean","Все чистые ответы")):
        counts = stages[key]
        rows.append([label, sum(counts.values()), counts.get("candidate",0), counts.get("all_O",0),
                     counts.get("short_span",0), counts.get("short_answer",0)])
    if sum(r[1] for r in rows[:4])!=393 or sum(r[2] for r in rows[:4])!=291:
        raise ValueError("Unexpected decoder replay")
    lines += table(["При исходных порогах","Всего","Есть фрагмент","Только O",
                    "Короткие фрагменты в ответе от 3 символов","Весь ответ до 2 символов"],rows)
    lines += ["Оба порога не прошёл 101 ошибочный ответ. У 21 из них была готовая подсветка. "
              "Если убрать оба порога, появятся 42 дополнительных срабатывания на ответах с "
              "ошибками и 70 ложных тревог на чистых. Только в 38 из 42 случаев новое выделение "
              "попадает в ошибочное предложение. Максимальная доля ответов с попаданием "
              "составляет 285 из 393 (72,52%).", "",
              "## Как состав dev меняет оценку точности", "",
              "В каждой строке применены одни и те же пороги. Для перебора они выбраны по общему "
              "Mixed dev. RAGTruth QA и RAGognize повышают среднюю точность на dev. В основной "
              "английский тест эти источники не входят. Отдельная проверка на 1 122 примерах ниже "
              "добавлена после просмотра первых результатов и носит исследовательский характер.", ""]
    rows = []
    for key, label in (("mixed","Mixed dev"),("benchmark","Три источника бенчмарка"),
                       ("auxiliary","RAGTruth QA и RAGognize")):
        item = data["dev"][key]
        rows.append([label,item["n"],pr(item["fixed"]),pr(item["grid_mixed"]),pr(item["no_gates"])])
    lines += table(["Dev","Ответов","Исходные P / R","Перебор P / R","Без фильтров P / R"],rows)
    lines += ["Для сравнения приводим качество каждого исходного сигнала на тесте "
              "до применения порогов.", ""]
    lines += table(["Сигнал","Brier","NLL","ECE, %","ROC-AUC, %"],
                   [[name,number(s["brier"]),number(s["nll"]),pct(s["ece"]),pct(s["auroc"])]
                    for name,s in data["raw_risk"].items()])
    return lines


def render(root):
    lines = [
        "# Калибровка детектора Mixed", "",
        "[Исходный результат](RESULTS.md) · [Перенос на длинных ответах](NATURAL.md) · "
        "[Короткие пары](MOVE.md) · [Выбор порогов](../../scripts/calibration_selection.py)", "",
        "Веса Mixed с BiGRU и правила декодирования BIO зафиксированы. Во всех вариантах тест "
        "содержит 1 469 английских ответов, из них 393 с ошибкой. Отдельно проверяем перенос "
        "подсветки при изменении документов. Эти пары в общий тест не входят.", "",
        "Основная выборка dev содержит 2 129 ответов, из них 613 с ошибкой. Для проверки "
        "чувствительности оставляем только TechQA, CUAD и TRIVIA+ из этой же выборки "
        "(1 122 ответа, 305 с ошибкой). Так проверяем влияние RAGTruth QA и RAGognize "
        "на настройку калибратора и порогов.", "",
        "Для подбора порогов dev разделён на пять частей по связанным группам. Каждый ответ "
        "получает оценку калибратора, обученного на четырёх других частях. По объединённым "
        "прогнозам (OOF) выбираем максимальную полноту при точности от 70%. Если условие "
        "недостижимо, выбираем наибольшую доступную точность. Исходные пороги фиксированы. "
        "Калибратор переобучаем на всём dev с сохранением выбранного порога. Результат dev "
        "зависит от подбора, а на тесте точность может оказаться ниже цели.", "",
        "Два порога в таблице относятся к Gate и top-k соответственно. Platt, изотоническая "
        "регрессия и Beta используют только Gate. Логистическая регрессия объединяет оба "
        "сигнала. MLP использует девять признаков, включая длины контекста и ответа.", "",
        "P и R означают точность и полноту по ответам. Положительный прогноз требует "
        "непустой подсветки. TP и FP считают верные и ложные срабатывания. Попадания показывают "
        "долю всех ошибочных ответов, где подсветка задела хотя бы одно ошибочное предложение. "
        "P, R и F1 даны в процентах. Для F1 предложений достаточно пересечения по одному "
        "непробельному символу.", "",
        "Brier, NLL, ECE и ROC-AUC считаем до фильтров по всем ответам. ECE использует десять "
        "равных интервалов. Для исходных порогов и перебора условно берём один и тот же "
        "диагностический балл `min(Gate, top-k)`. Brier и другие метрики этого балла не "
        "описывают качество выбора двух порогов.", "",
        "Строгий перенос требует подсветить только нужный блок в каждой из двух версий. "
        "«Обе позиции» допускает лишние выделения. На длинных ответах также считаем попадания "
        "по отдельным версиям с одной ошибкой и ложные тревоги на исходных версиях.", "",
    ]
    lines += audit_section(root)
    lines += section(root / "full", "Основной прогон по Mixed dev, 2 129 ответов", 2129)
    lines += section(root / "benchmark", "Чувствительность к составу dev, 1 122 ответа", 1122)
    lines += ["## Как повторить", "",
              "Использованы Gemma 4 12B IT и Mixed шага 1 009. Нужны данные, чекпоинт и кеши "
              "завершённых [аблейшенов декодера](DECODER_QUEUE.md). Команды запускаются из "
              "корня окружения проекта на Everest, с доступной физической картой 1. "
              "Скрипт подготовки сначала проверяет 110 примеров, включая вход на 62 942 токена, "
              "и сверяет все прогнозы с архивом Mixed. Он возобновляет подготовку по сохранённым "
              "строкам. Для нового эксперимента используйте свободный каталог.", "",
              "```bash", "export CUDA_VISIBLE_DEVICES=\"$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)\"",
              "export PYTHONPATH=\"$PWD/deps:$PWD\" HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True",
              "run=runs/calibration-01",
              "python3 -u scripts/calibration_features.py --out \"$run/features\"",
              "export CUDA_VISIBLE_DEVICES=\"\"",
              "python3 -u scripts/calibration_queue.py --root \"$run\" --smoke",
              "python3 -u scripts/calibration_queue.py --root \"$run\"",
              "python3 -u scripts/calibration_benchmark.py --root \"$run\"",
              "python3 -u scripts/calibration_diagnostics.py \"$run\"",
              "python3 scripts/report_calibration.py --root \"$run\" --out \"$run/CALIBRATION.md\"",
              "```", "",
              "В [архиве результатов](../../output/analysis/rag-datasets/calibration) сохранены "
              "параметры, выбор порогов, сводки смоуков и метрики. Индивидуальные предсказания "
              "хранятся на Everest.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Missing directory {args.root}")
    document = render(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(document, encoding="utf-8")
