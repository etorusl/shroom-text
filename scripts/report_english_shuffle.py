"""Measure paired sensitivity to a fixed permutation of complete English RAG contexts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


DATASETS = {"techqa": "TechQA", "cuad": "CUAD", "trivia": "TRIVIA+"}
MODELS = {"base": "RAGTruth", "mixed": "Смесь"}
SLICES = {"all": "Все", "clean": "Чистые", "positive": "С ошибкой",
          "clean_unflagged": "Чистые без подсветки у обеих"}
SCORES = {"gate_mean": "Средний Gate", "topk_mean": "Средний top-k",
          "gate_pass": "Gate ≥ 0,5", "flagged": "С подсветкой", "coverage": "Средняя доля текста"}
CHANGES = {"mask_changed": "Маска изменилась", "abs_gate_change": "Средний модуль сдвига Gate"}
THRESHOLD = .5


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique(path):
    result = {}
    with path.open(encoding="utf-8") as file:
        for row in map(json.loads, file):
            uid = row["id"]
            if not isinstance(uid, str) or not uid or uid in result:
                raise ValueError(f"{path}: missing or duplicate ID")
            result[uid] = row
    if not result:
        raise ValueError(f"{path}: no examples")
    return result


def donors_for(rows, plan):
    pairs = plan["pairs"]
    donor = dict(pairs)
    if len(pairs) != len(rows) or donor.keys() != rows.keys() or set(donor.values()) != rows.keys():
        raise ValueError("Invalid donor IDs")
    assignment = {}
    counts = Counter(r["context"] for r in rows.values())
    for uid, other in pairs:
        src, dst = rows[uid]["context"], rows[other]["context"]
        if (not src.strip() or src == dst or counts[src] != counts[dst]
                or assignment.setdefault(src, dst) != dst):
            raise ValueError("Context was unchanged, split or assigned across multiplicities")
    if len(assignment) != plan["groups"] or set(assignment.values()) != set(counts):
        raise ValueError("Expected a permutation of all unique contexts")
    return donor


def load_preds(folder, name, rows, plan_sha=None):
    info = read(folder/"complete.json")
    path = folder/"predictions.jsonl"
    digest = sha(path)
    if (info["name"] != name or info["n"] != len(rows) or info["smoke"] is not False
            or (plan_sha and info.get("model", folder.parent.name) != folder.parent.name)
            or info["sha256"] != digest or (plan_sha and info["plan_sha256"] != plan_sha)):
        raise ValueError(f"{folder}: incomplete run or checksum mismatch")
    result = unique(path)
    if rows.keys() != result.keys():
        raise ValueError(f"{folder}: unmatched prediction IDs")
    return result, digest


def measure(pred, length):
    g, top = pred["g"], pred["topk"]
    if (length <= 0 or pred["truncated"] is not False
            or any(type(pred[k]) is not int for k in ("tokens", "context_tokens"))
            or not 1 <= pred["context_tokens"] <= pred["tokens"]
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (g, top))
            or not isinstance(pred["labels"], list)
            or (pred["labels"] and min(g, top) < THRESHOLD)):
        raise ValueError("Invalid scores, decoding thresholds or lengths")
    mask = bytearray(length)
    for span in pred["labels"]:
        a, b = span["start"], span["end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= length:
            raise ValueError("Invalid character interval")
        mask[a:b] = b"\x01" * (b-a)
    return [g, top, g >= THRESHOLD, bool(pred["labels"]), sum(mask)/length], mask


def paired_rows(data, baseline, mixed, shuffle, plan, plan_sha, name):
    path = data/(name+".jsonl")
    gold = unique(path)
    hashes = {"data": sha(path)}
    if (data/"manifest.json").exists():
        expected = read(data/"manifest.json")["datasets"][name]["sha256"]
        if hashes["data"] != expected:
            raise ValueError("Unexpected data checksum")
    donor = donors_for(gold, plan)
    outputs = {}
    lengths = {}
    for folder in (data, shuffle):
        if (folder/"lengths.json").exists():
            saved = read(folder/"lengths.json")[name]
            sequence = saved.values() if isinstance(saved, dict) else saved
            lengths[folder] = {r[0]: tuple(r[1:3]) for r in sequence}
            if len(saved) != len(gold) or lengths[folder].keys() != gold.keys():
                raise ValueError("Invalid length manifest")
    for model, original in zip(MODELS, (baseline, mixed), strict=True):
        before, h0 = load_preds(original/name, name, gold)
        after, h1 = load_preds(shuffle/model/name, name, gold, plan_sha)
        outputs[model] = (before, after)
        hashes[model] = dict(original=h0, shuffled=h1)
    records, groups = [], {}
    for uid, row in gold.items():
        y = row["meta"]["gold"]
        if y not in (0, 1) or bool(row["labels"]) != y:
            raise ValueError("Inconsistent original label")
        length = len(row["response"])
        scores, changes, sizes = [], [], set()
        for original, shuffled in outputs.values():
            a, b = original[uid], shuffled[uid]
            if b["context_tokens"] != original[donor[uid]]["context_tokens"]:
                raise ValueError("Wrong donor context length")
            for folder, current in ((data, a), (shuffle, b)):
                dims = current["tokens"], current["context_tokens"]
                if folder in lengths and lengths[folder][uid] != dims:
                    raise ValueError("Mismatch with preflight length")
            sizes.add((a["tokens"], a["context_tokens"], b["tokens"], b["context_tokens"]))
            x, left = measure(a, length)
            z, right = measure(b, length)
            scores.append([x, z])
            changes.append([left != right, abs(z[0]-x[0])])
        if len(sizes) != 1:
            raise ValueError("Input lengths differ between checkpoints")
        records.append(dict(dataset=name, group=groups.setdefault(row["context"], len(groups)),
                            gold=y, chars=length, scores=scores, changes=changes))
    return records, hashes


def bootstrap(rows, values, draws, seed):
    """Sample original contexts within each dataset. Keep models and conditions paired."""
    if draws < 1:
        raise ValueError("Expected positive bootstrap draws")
    indices = {}
    for i, r in enumerate(rows):
        indices.setdefault(r["dataset"], []).append(i)
    rng = np.random.default_rng(seed)
    sums = np.zeros((draws, 1+values.shape[1]*values.shape[2]))
    inputs = np.column_stack((np.ones(len(rows)), values.reshape(len(rows), -1)))
    count = 0
    for ids in indices.values():
        groups, inverse = np.unique([rows[i]["group"] for i in ids], return_inverse=True)
        n = len(groups)
        count += n
        grouped = np.zeros((n, sums.shape[1]))
        np.add.at(grouped, inverse, inputs[ids])
        for i in range(0, draws, 64):
            sample = rng.integers(n, size=(min(64, draws-i), n))
            sums[i:i+64] += grouped[sample].sum(axis=1)
    if count == len(indices):
        return count, None
    return count, (sums[:, 1:] / sums[:, :1]).reshape(draws, *values.shape[1:])


def summarize(rows, draws, seed):
    if not rows:
        return dict(n=0, groups=0)
    # [answer, checkpoint, original/shuffled, measure]
    scores = np.asarray([r["scores"] for r in rows], dtype=float)
    changes = np.asarray([r["changes"] for r in rows], dtype=float)
    diffs = np.concatenate((scores[:, :, 1] - scores[:, :, 0], changes), axis=2)
    groups, samples = bootstrap(rows, diffs, draws, seed)
    out = dict(n=len(rows), groups=groups, contrast={})
    chars = np.asarray([r["chars"] for r in rows])

    def ci(series):
        return np.quantile(series, [.025, .975]).tolist() if series is not None else None

    for j, model in enumerate(MODELS):
        d = out[model] = {"transitions": {}}
        for k, key in enumerate((*SCORES, *CHANGES)):
            est = dict(value=float(diffs[:, j, k].mean()),
                       interval95=ci(None if samples is None else samples[:, j, k]))
            if key in SCORES:
                a, b = scores[:, j, :, k].T
                est.update(before=float(a.mean()), after=float(b.mean()), delta=est.pop("value"))
                if key in ("gate_pass", "flagged"):
                    d["transitions"][key] = dict(before=int(a.sum()), after=int(b.sum()),
                                                  off_to_on=int((a < b).sum()), on_to_off=int((a > b).sum()))
                if key == "coverage":
                    d["characters"] = dict(total=int(chars.sum()), before=int(np.rint(chars @ a)),
                                           after=int(np.rint(chars @ b)))
            if key == "mask_changed":
                est["n"] = int(diffs[:, j, k].sum())
            d[key] = est
    for k, key in enumerate((*SCORES, *CHANGES)):
        out["contrast"][key] = dict(delta=float((diffs[:, 1, k]-diffs[:, 0, k]).mean()),
                                    interval95=ci(None if samples is None else samples[:, 1, k]-samples[:, 0, k]))
    return out


def slices(rows, draws, seed):
    clean = [r for r in rows if not r["gold"]]
    return {key: summarize(subset, draws, seed) for key, subset in (
        ("all", rows), ("clean", clean), ("positive", [r for r in rows if r["gold"]]),
        ("clean_unflagged", [r for r in clean if not any(model[0][3] for model in r["scores"])]))}


def markdown(result):
    def fmt(x, signed=False):
        return (f"{100*x:+.2f}" if signed else f"{100*x:.2f}").replace(".", ",")

    def interval(d):
        bounds = d["interval95"]
        return " … ".join(fmt(v, True) for v in bounds) if bounds else "—"

    lines = ["# Чувствительность к замене контекста", "",
             "Внутри каждого набора переставили полные документы между разными контекстами "
             "одинаковой кратности. Вопрос и ответ сохранены. Обе модели получили одинаковую подмену. "
             "База — RAGTruth Echo, смесь — тот же детектор после смешанного обучения.", "",
             "Исходные метки используются только для разбиения ответов на группы. "
             "После замены они могут стать неверными. Изменение решений показывает чувствительность к контексту. "
             "Объяснить его могут как проверка смысла, так и потеря совпадающих слов.", "",
             "Все оценки и доли умножены на 100. Изменение Δ равно значению после подмены минус исходное. "
             "У долей изменение измеряется в процентных пунктах. У обоих порогов значение 0,5. "
             "Средняя доля текста даёт каждому ответу одинаковый вес. Маска учитывает подсвеченные "
             "символы, включая пробелы, независимо от типа фрагмента.", "",
             "В парном сравнении из изменения у смеси вычитается изменение у базы. Для изменения маски "
             "и модуля сдвига сравниваются сами показатели чувствительности. "
             f"Для 95%-х интервалов использован парный бутстреп ({result['draws']} повторов, seed {result['seed']}). "
             "Исходные уникальные контексты выбирались с возвращением внутри каждого набора. "
             "Ответы одного контекста и прогнозы обеих моделей брались вместе. Сводка даёт каждому ответу "
             f"одинаковый вес. Интервалы условны на одной перестановке (seed {result['permutation_seed']}) "
             "и фиксированных весах. Прочерк означает, что для интервала мало групп.", ""]

    def table(headers, rows):
        lines.extend(["", "| " + " | ".join(headers) + " |",
                      "| --- |" + " ---: |"*(len(headers)-1)])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    for name, sections in [("overall", result["overall"]), *result["datasets"].items()]:
        lines.append("## " + DATASETS.get(name, "Сводка по выбранным наборам"))
        means, switches, masks, contrasts = [], [], [], []
        for key, label in SLICES.items():
            s = sections[key]
            if not s["n"]:
                continue
            for model, title in MODELS.items():
                m = s[model]
                cells = [f"{fmt(m[k]['before'])} → {fmt(m[k]['after'])} ({fmt(m[k]['delta'], True)})" for k in SCORES]
                means.append([label, title, s["n"], s["groups"], *cells])
                flips = [m["transitions"][k][key] for k in ("gate_pass", "flagged")
                         for key in ("before", "after", "off_to_on", "on_to_off")]
                switches.append([label, title, *flips])
                c = m["characters"]
                masks.append([label, title, m["mask_changed"]["n"], fmt(m["mask_changed"]["value"]),
                              fmt(m["abs_gate_change"]["value"]), c["before"], c["after"], c["total"]])
            for k, title in {**SCORES, **CHANGES}.items():
                contrasts.append([label, title,
                                  *(cell for model in MODELS for cell in
                                    (fmt(s[model][k].get("delta", s[model][k].get("value")), True),
                                     interval(s[model][k]))),
                                  fmt(s["contrast"][k]["delta"], True), interval(s["contrast"][k])])
        table(["Исходные ответы", "Модель", "N", "Контексты", *SCORES.values()], means)
        table(["Исходные ответы", "Модель", "Gate до", "После", "0→1", "1→0",
               "Подсветка до", "После", "0→1", "1→0"], switches)
        table(["Исходные ответы", "Модель", "Смена маски, N", "Смена маски, %", "Модуль сдвига Gate",
               "Символов до", "После", "Всего символов"], masks)
        table(["Исходные ответы", "Показатель", "База", "95% ДИ", "Смесь", "95% ДИ",
               "Парная разность", "95% ДИ"], contrasts)
    return "\n".join(lines)


def run(data, baseline, mixed, shuffle, out, datasets=tuple(DATASETS), draws=2000, seed=13):
    if not datasets or len(datasets) != len(set(datasets)):
        raise ValueError("Expected unique dataset names")
    path = shuffle/"plan.json"
    plan, plan_sha = read(path), sha(path)
    result = dict(seed=seed, draws=draws, permutation_seed=plan["seed"], plan_sha256=plan_sha,
                  threshold=THRESHOLD, hashes={}, datasets={})
    all_rows = []
    for name in datasets:
        rows, hashes = paired_rows(data, baseline, mixed, shuffle, plan["datasets"][name], plan_sha, name)
        all_rows.extend(rows)
        result["hashes"][name] = hashes
        result["datasets"][name] = slices(rows, draws, seed)
    result["overall"] = slices(all_rows, draws, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (out/"report.md").write_text(markdown(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "baseline", "mixed", "shuffle", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=tuple(DATASETS))
    run(**vars(parser.parse_args()))
