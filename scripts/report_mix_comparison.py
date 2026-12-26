"""Paired, cluster-resampled comparison of frozen RAGTruth and mixed checkpoints."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import report_rag_transfer as rt
else:
    import report_rag_transfer as rt


DATASETS = {"techqa": "TechQA", "cuad": "CUAD", "trivia": "TRIVIA+", "rushallu": "RusHallu-RAG"}
METRICS = {
    "gate": ("auroc", "average_precision", "precision", "recall", "f1", "accuracy", "false_positive_rate"),
    "response": ("precision", "recall", "f1", "accuracy", "false_positive_rate"),
    "localization": ("precision", "recall", "f1", "answer_hit_rate"),
    "char": ("precision", "recall", "f1", "highlighted_fraction"),
}
EVENTS = {
    "gate_tp": "Gate на ответах с ошибкой",
    "response_tp": "Подсветка на ответах с ошибкой",
    "answer_hit": "Попадание хотя бы в одну ошибку",
    "gate_fp": "Gate на чистых ответах",
    "response_fp": "Подсветка на чистых ответах",
}
STAGES = {"miss": "Пропуск Gate", "empty": "Нет подсветки после Gate",
          "wrong": "Подсветка мимо", "hit": "Попадание"}
SLICES = {"by_generator": "Генератор", "by_source": "Источник", "by_position": "Позиция документа",
          "by_context_tokens": "Токенов контекста", "by_answer_shape": "Разметка ответа"}


def _rates(summary):
    flat = {}
    for section, keys in METRICS.items():
        for key in keys:
            if key == "answer_hit_rate":
                n = summary["gate"]["tp"] + summary["gate"]["fn"]
                value = summary["localization"]["answer_hits"] / n if n else None
            else:
                value = summary[section][key]
            flat[f"{section}.{key}"] = value
    return flat


def _weighted(rows):
    """Reuse the original scorer and accumulate all micro counts with the same weights."""
    gate_score = rt.scorer(rows)
    columns = ("hit_pred", "pred", "hit_gold", "gold", "answer_hit",
               "shared_chars", "pred_chars", "gold_chars", "chars")
    counts = np.asarray([[r["flagged"] and r["label"], r["flagged"] and not r["label"],
                          *(r["counts"][key] for key in columns)] for r in rows], dtype=np.int64)

    def score(weights):
        gate = gate_score(weights)
        pos, neg = gate["tp"] + gate["fn"], gate["fp"] + gate["tn"]
        gate["false_positive_rate"] = gate["fp"] / neg if neg else None
        tp, fp, hp, p, hg, g, hits, shared, pred, gold, total = (weights @ counts).tolist()
        return _rates(dict(gate=gate, response=rt._response(tp, fp, pos-tp, neg-fp),
                           localization=dict(rt._prf(hp, p, hg, g), answer_hits=hits),
                           char=dict(rt._prf(shared, pred, shared, gold), highlighted_fraction=pred/total)))
    return score


def paired_bootstrap(before, after, draws=2000, seed=13):
    """Both models see each sampled group the same number of times, including ties."""
    if not before or draws < 1 or any((a["cluster"], a["label"]) != (b["cluster"], b["label"])
                                     for a, b in zip(before, after, strict=True)):
        raise ValueError("Invalid or unpaired bootstrap inputs")
    levels, group = np.unique([r["cluster"] for r in before], return_inverse=True)
    n = len(levels)
    rng = np.random.default_rng(seed)
    left, right = _weighted(before), _weighted(after)
    unit = np.ones(len(before), dtype=np.int64)
    x, y = left(unit), right(unit)
    if x != _rates(rt._summarize(before)) or y != _rates(rt._summarize(after)):
        raise ValueError("Weighted and reference metrics disagree")
    samples = {k: [] for k in x}
    if n > 1:
        for _ in range(draws):
            w = np.bincount(rng.integers(n, size=n), minlength=n)[group]
            a, b = left(w), right(w)
            for k, values in samples.items():
                if a[k] is not None and b[k] is not None:
                    values.append(b[k] - a[k])
    estimates = {}
    for k, values in samples.items():
        delta = y[k] - x[k] if x[k] is not None and y[k] is not None else None
        interval = np.quantile(values, [.025, .975]).tolist() if values else None
        estimates[k] = dict(baseline=x[k], mixed=y[k], delta=delta,
                            interval95=interval, valid_draws=len(values))
    return dict(group="meta.group", n_clusters=n, seed=seed, draws=draws if n > 1 else 0,
                estimates=estimates)


def transitions(before, after):
    def stage(r):
        if r["g"] < rt.THRESHOLD:
            return "miss"
        if not r["flagged"]:
            return "empty"
        return "hit" if r["counts"]["answer_hit"] else "wrong"

    events = {k: Counter() for k in EVENTS}
    flow = {k: dict.fromkeys(STAGES, 0) for k in STAGES}
    for a, b in zip(before, after, strict=True):
        sa, sb = stage(a), stage(b)
        suffix = "tp" if a["label"] else "fp"
        decisions = {"gate_" + suffix: (sa != "miss", sb != "miss"),
                     "response_" + suffix: (a["flagged"], b["flagged"])}
        if a["label"]:
            flow[sa][sb] += 1
            decisions["answer_hit"] = (sa == "hit", sb == "hit")
        for key, pair in decisions.items():
            events[key][pair] += 1
    return dict(events={k: dict(neither=c[False, False], lost=c[True, False],
                                gained=c[False, True], both=c[True, True])
                        for k, c in events.items()}, positive_flow=flow)


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(path, name, gold):
    folder = path/name
    done = json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    preds = rt.read_unique(folder/"predictions.jsonl")
    if not gold or gold.keys() != preds.keys():
        raise ValueError(f"{folder}: empty data or unmatched IDs")
    checks = dict(name=name, n=len(gold), positive=sum(r["meta"]["gold"] for r in gold.values()),
                  tokens=sum(r["tokens"] for r in preds.values()),
                  longest=max(r["tokens"] for r in preds.values()),
                  sha256=_sha(folder/"predictions.jsonl"), metrics_sha256=_sha(folder/"metrics.json"))
    if done.get("smoke") is not False or any(done.get(k) != v for k, v in checks.items()):
        raise ValueError(f"{folder}: invalid complete.json or mismatched checksums")
    measured, lengths = [], {}
    for uid, row in gold.items():
        p = preds[uid]
        m = rt._measure(row, p)
        if (p.get("truncated") is not False or type(p.get("topk")) not in (int, float)
                or not 0 <= p["topk"] <= 1 or p["tokens"] < p["context_tokens"]
                or (m["flagged"] and min(p["topk"], m["g"]) < rt.THRESHOLD)):
            raise ValueError(f"{folder}: invalid lengths or incompatible decoding thresholds")
        measured.append(m)
        lengths[uid] = [p["tokens"], p["context_tokens"]]
    metrics = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
    # Rebuild all point estimates, including the breakdowns. Marginal CIs are not used.
    expected = rt.report(gold.values(), preds.values())
    for key in expected.keys() - {"bootstrap"}:
        if metrics.get(key) != expected[key]:
            raise ValueError(f"{folder}: inconsistent {key} in metrics.json")
    return measured, lengths, expected, checks


def compare_dataset(data, baseline, mixed, name, draws=2000, seed=13):
    path = data/(name + ".jsonl")
    gold = rt.read_unique(path)
    digest = _sha(path)
    if (data/"manifest.json").exists():
        manifest = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
        if digest != manifest["datasets"][name]["sha256"]:
            raise ValueError(f"{name}: data checksum differs from manifest")
    a, la, ma, ca = _load(baseline, name, gold)
    b, lb, mb, cb = _load(mixed, name, gold)
    if la != lb:
        raise ValueError(f"{name}: token counts differ between runs")
    if (data/"lengths.json").exists():
        rows = json.loads((data/"lengths.json").read_text(encoding="utf-8"))[name]
        if len(rows) != len(la) or {r[0]:r[1:3] for r in rows} != la:
            raise ValueError(f"{name}: lengths differ from tokenization preflight")
    slices = {key: {k: dict(n=s["n"], positive=s["gate"]["tp"] + s["gate"]["fn"],
                            baseline=_rates(s), mixed=_rates(mb[key][k]))
                    for k, s in ma[key].items()} for key in SLICES if key in ma}
    return dict(regime="ood" if name == "rushallu" else "adaptation",
                data_sha256=digest, verification=dict(baseline=ca, mixed=cb),
                overall=dict(baseline=ma["overall"], mixed=mb["overall"]),
                pairs=dict(baseline=ma["pairs"], mixed=mb["pairs"]),
                bootstrap=paired_bootstrap(a, b, draws, seed), slices=slices, **transitions(a, b))


def _pct(x, sign=False):
    if x is None:
        return "—"
    return (f"{100*x:+.2f}" if sign else f"{100*x:.2f}").replace(".", ",")


def _table(lines, header, rows):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", r"\|").replace("\n", " ") for c in cells) + " |"

    lines.extend(["", line(header), line(["---"] + ["---:"] * (len(header)-1))])
    lines.extend(line(row) for row in rows)
    lines.append("")


def markdown(result):
    lines = ["# RAGTruth Echo до и после смешанного дообучения", "",
             "База — исходный RAGTruth Echo. Смесь — чекпоинт после смешанного дообучения. "
             "TechQA, CUAD и TRIVIA+ измеряют адаптацию на отложенных английских тестах. "
             "RusHallu-RAG проверяет перенос на русский язык вне обучающей смеси (OOD).", "",
             "Пороги Gate и top-k фиксированы на 0,5 без подбора по тесту. "
             "Response означает наличие итоговой подсветки. Попадание требует хотя бы одного "
             "непробельного символа в ошибочном предложении либо в эталонном спане на RusHallu-RAG. "
             "Для символьных метрик учитываются и пробелы. Доля попаданий по ответам считается "
             "среди всех ответов с ошибкой. FPR — доля ложных срабатываний на чистых ответах.", "",
             "Метрики даны в процентах. Δ — смесь минус база в процентных пунктах. "
             "95%-е интервалы для Δ получены парным бутстрепом с возвращением. "
             "Для CUAD единица выборки — контекст договора, для остальных — пара вопроса и контекста. "
             "Обе модели получают одни и те же группы с одинаковыми кратностями. "
             "Интервалы учитывают вариативность тестовой выборки при фиксированных весах. "
             "Прочерк означает неопределённое значение. В парных колонках слева база, справа смесь.", ""]
    names = {"gate": "Gate", "response": "Response", "localization": "Локализация", "char": "Символы"}
    labels = {"auroc": "ROC-AUC", "average_precision": "AP", "f1": "F1",
              "false_positive_rate": "FPR", "answer_hit_rate": "Доля попаданий по ответам",
              "highlighted_fraction": "Доля подсвеченного текста"}
    for name, ds in result["datasets"].items():
        a, b = ds["overall"]["baseline"], ds["overall"]["mixed"]
        boot = ds["bootstrap"]
        pos = a["gate"]["tp"] + a["gate"]["fn"]
        unit = "предложения" if a["localization"]["mode"] == "sentence" else "спаны"
        lines.extend([f"## {DATASETS[name]}", "",
                      f"Ответов {a['n']}, из них с ошибкой {pos}, чистых {a['n']-pos}. "
                      f"Единицы локализации — {unit}. Групп {boot['n_clusters']}, "
                      f"повторов {boot['draws']}, seed {boot['seed']}.", "", "### Метрики"])
        rows = []
        for key, e in boot["estimates"].items():
            section, metric = key.split(".")
            ci = e["interval95"]
            interval = " … ".join(_pct(v, True) for v in ci) if ci else "—"
            rows.append([names[section] + " · " + labels.get(metric, metric.capitalize()),
                         _pct(e["baseline"]), _pct(e["mixed"]), _pct(e["delta"], True),
                         interval, e["valid_draws"]])
        _table(lines, ["Метрика", "База", "Смесь", "Δ", "95% ДИ для Δ", "Валидных повторов"], rows)
        lines.append("### Абсолютные числа")
        _table(lines, ["Решение", "TP", "FP", "FN", "TN"],
               [[names[s] + " · " + model, *(m[s][k] for k in ("tp", "fp", "fn", "tn"))]
                for s in ("gate", "response") for model, m in (("база", a), ("смесь", b))])
        _table(lines, ["Единицы", "Эталон", "Предсказано", "Найдено эталонных", "Верных предсказаний"],
               [[names[s] + " · " + model, *(m[s][k] for k in ("gold", "predicted", "hit_gold", "hit_predicted"))]
                for s in ("localization", "char") for model, m in (("база", a), ("смесь", b))])
        lines.append("### Изменения на одних и тех же ответах")
        _table(lines, ["Событие", "База", "Смесь", "У обеих", "Только у базы", "Только у смеси", "Ни у одной"],
               [[EVENTS[k], e["both"]+e["lost"], e["both"]+e["gained"], e["both"],
                 e["lost"], e["gained"], e["neither"]] for k, e in ds["events"].items()])
        lines.append("Переходы на ответах с ошибкой. Строки показывают результат базы, столбцы — смеси.")
        _table(lines, ["База ↓ / смесь →", *STAGES.values()],
               [[STAGES[k], *(row[j] for j in STAGES)] for k, row in ds["positive_flow"].items()])
        if a["type_on_hits"]:
            lines.append("### Типы ошибок")
            lines.extend(["", "Тип проверяется при непробельном пересечении с фрагментом. "
                          "Сквозная полнота учитывает также пропущенные фрагменты."])
            _table(lines, ["Модель", "Эталон", "Всего", "Найдено", *rt.TYPES, "Сквозная полнота"],
                   [[model, k, t["gold_by_type"][k], t["detected_by_type"][k],
                     *(t["confusion"][k][j] for j in rt.TYPES), _pct(t["end_to_end_recall"][k])]
                    for model, t in (("База", a["type_on_hits"]), ("Смесь", b["type_on_hits"])) for k in rt.TYPES])
        if ds["pairs"]["baseline"]["n"]:
            lines.append("### Пары с одним чистым и одним ошибочным ответом на одном входе")
            _table(lines, ["Модель", "Пар", "Выигрыш", "Ничья", "Проигрыш", "Ранжирование", "Оба верны"],
                   [[model, p["n"], p["wins"], p["ties"], p["losses"], _pct(p["ranking_accuracy"]),
                     _pct(p["both_correct_rate"])] for model, p in zip(("База", "Смесь"), ds["pairs"].values())])
        lines.append("### Срезы по группам")
        for group, subsets in ds["slices"].items():
            keys = ("gate.auroc", "gate.f1", "response.f1", "localization.precision",
                    "localization.recall", "localization.f1", "char.f1", "response.false_positive_rate")
            _table(lines, [SLICES[group], "N", "С ошибкой", "Gate AUC", "Gate F1", "Response F1",
                           "Лок. P", "Лок. R", "Лок. F1", "Симв. F1", "Response FPR"],
                   [[k, s["n"], s["positive"],
                     *(_pct(s["baseline"][v]) + " → " + _pct(s["mixed"][v]) for v in keys)]
                    for k, s in subsets.items()])
    return "\n".join(lines)


def run(data, baseline, mixed, out, datasets=tuple(DATASETS), draws=2000, seed=13):
    result = dict(thresholds=dict(g_thr=rt.THRESHOLD, tau=rt.THRESHOLD), delta="mixed - baseline",
                  datasets={name: compare_dataset(data, baseline, mixed, name, draws, seed)
                            for name in datasets})
    encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    report = markdown(result)
    out.mkdir(parents=True, exist_ok=True)
    (out/"comparison.json").write_text(encoded, encoding="utf-8")
    (out/"report.md").write_text(report, encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "baseline", "mixed", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=tuple(DATASETS))
    args = parser.parse_args()
    run(**vars(args))
