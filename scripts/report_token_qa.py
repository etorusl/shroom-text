"""Write a self-contained Russian report from the frozen RAGTruth QA comparison."""
import argparse
import json
import math
from pathlib import Path


def number(x, places=2, signed=False):
    if not math.isfinite(x):
        raise ValueError("Nonfinite metric")
    sign = "+" if signed and x > 0 else ""
    return sign + f"{x:.{places}f}".replace(".", ",")


def pct(x):
    return number(100*x)


def pp(x):
    return number(100*x, signed=True)


def render(result, selection):
    old, new = result["baseline"], result["token"]
    boot = result["bootstrap"]
    if any(old[k] != new[k] for k in ("n", "n_dirty", "n_clean")):
        raise ValueError("Different test cohorts")
    if not any(all(r[k] == selection[k] for k in ("epoch", "threshold", "dev_iou"))
               for r in selection["history"]):
        raise ValueError("Selection missing from epoch history")
    if selection["dev_iou"] != max(r["dev_iou"] for r in selection["history"]):
        raise ValueError("Selected epoch did not maximize dev IoU")

    def interval(name):
        lo, hi = boot["delta_interval95"][name]
        return f"{pp(lo)} … {pp(hi)}"

    def change(field, a, b):
        delta = result["delta"][field]
        if not math.isclose(delta, b-a, abs_tol=1e-10):
            raise ValueError(f"Inconsistent paired delta for {field}")
        return pp(delta)

    def finding(key, label):
        lo, hi = boot["delta_interval95"][key]
        direction = ("выше у токенной модели" if lo > 0 else "ниже у токенной модели"
                     if hi < 0 else "различие не установлено")
        return f"{label} — {direction}."

    def pair(line, key, get):
        a,b = get(old), get(new)
        return f"| {line} | {pct(a)} | {pct(b)} | {change(key,a,b)} | {interval(key)} |"

    lines = [
        "# RAGTruth QA · токенная и символьная подсветка", "",
        f"На одном тесте из {old['n']} ответов с {boot['sources']} источниками "
        f"размечено {old['n_dirty']} ответов с ошибкой и {old['n_clean']} чистых. "
        f"Токенная модель попала в ошибку в **{new['nonwhite_hits']}** ответах, "
        f"символьная — в **{old['nonwhite_hits']}**. Ложных тревог у них соответственно "
        f"**{new['response']['fp']}** и **{old['response']['fp']}**.", "",
        finding("nonwhite_hit_rate","Доля попаданий по непробельному символу") + " " +
        finding("response_f1","F1 по ответам"), "",
        "## Сравнение на отложенном тесте", "",
        "Значения моделей приведены в процентах. Разность равна результату токенной модели "
        "минус результат символьной. Разность и границы интервалов даны в процентных пунктах.", "",
        "| Показатель | Символы | Токены | Разность | 95% ДИ разности |",
        "|---|---:|---:|---:|---:|",
        pair("Попадание по непробельному символу", "nonwhite_hit_rate", lambda r:r["nonwhite_hit_rate"]),
        pair("Пересечение по любому символу", "dirty_hit_rate", lambda r:r["dirty_hit_rate"]),
        pair("Попадание с зазором до 10 символов", "near_hit_rate", lambda r:r["near_hit_rate"]),
    ]
    for section, label, metrics in [
        ("response","Ответы",("precision","recall","f1")),
        ("char","Символы",("precision","recall","f1")),
        ("span_overlap","Фрагменты с пересечением",("precision","recall")),
        ("span_near","Фрагменты с зазором до 10 символов",("precision","recall")),
    ]:
        for metric in metrics:
            name = {"precision":"точность", "recall":"полнота","f1":"F1"}[metric]
            lines.append(pair(f"{label} · {name}", f"{section}_{metric}", lambda r:r[section][metric]))
    for key,label in [("false_positive_rate","Ложные тревоги среди чистых ответов"),
                      ("highlighted_fraction","Доля выделенных символов во всём тесте"),
                      ("iou","Средний IoU по всем ответам"),
                      ("dirty_iou","Средний IoU на ответах с ошибкой")]:
        lines.append(pair(label,key,lambda r:r[key]))
    lines += ["", "| Модель | TP | FP | FN | TN | Любое пересечение | Зазор ≤ 10 | Найдено ошибок | Верных выделений |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for title, row in [("Символьная",old), ("Токенная",new)]:
        c, spans = row["response"],row["span_overlap"]
        lines.append(f"| {title} | {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} | {row['dirty_hits']} | "
                     f"{row['near_hits']} | {spans['matched_gold']}/{spans['gold']} | "
                     f"{spans['matched_pred']}/{spans['predicted']} |")
    lines += [
        "", "Для TP достаточно подсветки в ответе с ошибкой. Для основного попадания нужно "
        "хотя бы одно общее непробельное место с эталоном. Доля попаданий считается среди ответов "
        "с ошибкой. Допуск в десять символов измеряет расстояние между краями интервалов. "
        "Для точности фрагментов считаем выделения, пересёкшие эталон, для полноты — "
        "эталоны, затронутые хотя бы одним выделением. Совпадающие координаты учитываем один раз. "
        "Два пустых множества символов дают IoU 1.", "",
        f"Парный бутстреп использует {boot['repeats']} выборок источников с возвращением "
        f"и seed {boot['seed']}. Ответы на один вопрос и предсказания обеих моделей остаются вместе. "
        "Указаны квантили 2,5% и 97,5%. Эти интервалы описывают разброс по источникам при фиксированных весах. "
        "Для выводов о повторяемости обучения нужны дополнительные запуски.", "",
        "## По генераторам", "",
        "В каждой паре сначала указана символьная модель, затем токенная. Попадания требуют "
        "непробельного пересечения. При малом числе ответов с ошибкой оценки нестабильны.", "",
        "| Генератор | Ответов | С ошибкой | Попадания | FP | F1 ответов, % | F1 символов, % |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for name, models in sorted(result["per_generator"].items()):
        a, b = models["baseline"], models["token"]
        lines.append(f"| {name} | {a['n']} | {a['n_dirty']} | {a['nonwhite_hits']} / {b['nonwhite_hits']} | "
                     f"{a['response']['fp']} / {b['response']['fp']} | "
                     f"{pct(a['response']['f1'])} / {pct(b['response']['f1'])} | "
                     f"{pct(a['char']['f1'])} / {pct(b['char']['f1'])} |")
    lines += [
        "", "## Условия и выбор весов", "",
        "Только RAGTruth QA на английском, 4 597 примеров train и 295 dev. Обе модели используют "
        "Gemma 4 12B IT с двумя копиями ответа и признаками слоёв 24, 32, 40 и 47. "
        "Базовые веса заморожены. В первой эпохе обучается голова, в эпохах 2–5 также LoRA "
        "ранга 16 на проекциях внимания слоёв 24–47.", "",
        "Символьная модель использует свёртки, BiGRU, BIO, Gate и top-k с порогами 0,5. "
        "Токенная модель смешивает признаки слоёв, применяет BiGRU и бинарный MLP. "
        "Токен с непробельным пересечением получает положительную метку с весом 4 в бинарной "
        "кросс-энтропии. Пустые и пробельные токены не участвуют в потере. "
        "Соседние срабатывания через пробелы объединяются, односимвольные ошибки сохраняются. "
        "Типы галлюцинаций в сравнение не входят. Одновременно изменены единица разметки, "
        "функция потерь и декодирование, поэтому их отдельные эффекты не измерены.", "",
        f"Для токенной модели выбрана **эпоха {selection['epoch']}**, порог **{number(selection['threshold'])}**, "
        f"средний символьный IoU на dev **{pct(selection['dev_iou'])}%**. "
        "Порог перебирался от 0,01 до 0,99 с шагом 0,01 по пяти эпохам. "
        "Тест использован после выбора.", "",
        "| Эпоха | Потеря train | Порог | Средний IoU dev, % |", "|---|---:|---:|---:|"]
    for r in selection["history"]:
        lines.append(f"| {r['epoch']} | {number(r['train_loss'],4)} | {number(r['threshold'])} | {pct(r['dev_iou'])} |")
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    result, selection = (json.loads((run/f"{name}.json").read_text(encoding="utf-8"))
                         for name in ("comparison","selection"))
    text = render(result, selection)
    tmp = run/"RESULTS.md.tmp"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(run/"RESULTS.md")


if __name__ == "__main__":
    main()
