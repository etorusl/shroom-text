"""Audit response recall on the frozen Mixed train and dev positives.

Example: python scripts/report_train_dev_gap.py --rows positives.jsonl --mix data/shroom-v1/mixed \
    --history output/analysis/rag-datasets/mix/history.json --out results
Each row supplies id, split, dataset, g, topk, raw_bio, bio, hit, n and chars.
raw_bio, bio and hit are measured independently of both response filters.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

NAMES = {"ragtruth": "RAGTruth QA", "ragognize": "RAGognize", "techqa": "TechQA",
         "cuad": "CUAD", "trivia": "TRIVIA+"}
BENCHMARK = ("techqa", "cuad", "trivia")
POSITIVE = {"train": dict(zip(NAMES, [1447, 1896, 432, 128, 752])),
            "dev": dict(zip(NAMES, [99, 209, 136, 48, 121]))}
MIX_SHA = {"train": "df5f727b7e5feab37e6da0b03cbb6ba4c024519ca21ae1375db62d932a15ad8d",
           "dev": "9c5c25828fe18a4252f4c2e64547bfdfb0510bf4b8b5455097bec653790c8c41"}
# Canonical SHA-256 of sorted (positive ID, Unicode answer length) pairs.
IDS_SHA = {"train": "4db6b54795b43b008188fb1eb9c9c7a12c6ae4403e46a8703e034b28304ad1c3",
           "dev": "a0a52ec1e06c735c16bbbb8e52dd1cda097916f39102c3eb921b21537c20e7c0"}
CHECKPOINT = "d85849cae8341648778f3fa8f6885db6045def3fbbaf5f6442c62a524aa32984"
STAGES = ("gate", "topk", "both", "raw_bio", "bio", "bio_hit", "final", "hit")
MISSES = ("all_O", "cleanup", "blocked")


def validate(rows, partial=False):
    seen = set()
    sizes = {s: Counter() for s in POSITIVE}
    identifiers = defaultdict(list)
    for r in rows:
        uid = r.get("id") if isinstance(r, dict) else None
        if not isinstance(uid, str) or uid in seen or not uid.partition(":")[2].strip():
            raise ValueError(f"Invalid or duplicate ID {uid!r}")
        seen.add(uid)
        split, name = r.get("split"), r.get("dataset")
        if (not isinstance(split, str) or not isinstance(name, str) or split not in POSITIVE
                or name not in NAMES or uid.partition(":")[0] != name):
            raise ValueError(f"Incorrect split or dataset for {uid}")
        if (any(type(r.get(k)) not in (int, float) or not 0 <= r[k] <= 1 for k in ("g", "topk"))
                or any(type(r.get(k)) is not int or r[k] <= 0 for k in ("n", "chars"))
                or any(type(r.get(k)) is not bool for k in ("raw_bio", "bio", "hit"))
                or r["hit"] > r["bio"] or r["bio"] > r["raw_bio"] or (r["bio"] and r["chars"] < 3)
                or r.get("checkpoint", CHECKPOINT) != CHECKPOINT or r.get("truncated", False) is not False):
            raise ValueError(f"Invalid scores, lengths or BIO flags for {uid}")
        sizes[split][name] += 1
        identifiers[split].append((uid, r["chars"]))
    if not seen:
        raise ValueError("No rows")
    for s, expected in POSITIVE.items():
        if any(sizes[s][k] > n for k,n in expected.items()) or (not partial and sizes[s] != expected):
            raise ValueError(f"Unexpected positive counts for {s}: {sizes[s]}")
        if sizes[s] == expected:
            payload = json.dumps(sorted(identifiers[s]), ensure_ascii=False, separators=(",", ":"))
            if hashlib.sha256(payload.encode()).hexdigest() != IDS_SHA[s]:
                raise ValueError(f"Positive IDs or response lengths differ for {s}")
    return sizes == POSITIVE


def clusters(path, rows):
    """Match the source files and join related inputs, including links through clean rows."""
    wanted = {r["id"]: (r["split"], r["dataset"], r["chars"]) for r in rows}
    parent, known = {}, {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for split, expected in MIX_SHA.items():
        digest = hashlib.sha256()
        with (path / f"{split}.jsonl").open("rb") as f:
            for line in f:
                digest.update(line)
                r = json.loads(line)
                uid, dataset = r["id"], r["meta"]["dataset"]
                if uid in wanted and (not r["labels"] or
                        wanted[uid] != (split, dataset, len(r["response"]))):
                    raise ValueError(f"Not a matching positive row: {uid}")
                parent[uid] = uid
                # CUAD deliberately repeats template questions across unrelated contracts.
                for field in (("context",) if dataset == "cuad" else ("prompt", "context")):
                    value = " ".join(r[field].casefold().split()).encode()
                    key = (split, dataset, field, hashlib.sha256(value).digest())
                    other = known.setdefault(key, uid)
                    parent[find(uid)] = find(other)
        if digest.hexdigest() != expected:
            raise ValueError(f"Wrong SHA-256 for {split}.jsonl")
    if not wanted.keys() <= parent.keys():
        raise ValueError("Missing prediction IDs in training archive")
    return {uid: find(uid) for uid in wanted}


def events(r):
    g, k = r["g"] >= .5, r["topk"] >= .5
    return (g, k, g and k, r["raw_bio"], r["bio"], r["hit"],
            g and k and r["bio"], g and k and r["hit"])


def summary(rows, groups):
    counts = dict.fromkeys(STAGES, 0)
    for r in rows:
        for k, hit in zip(STAGES, events(r), strict=True):
            counts[k] += int(hit)
    n = len(rows)
    misses = dict(all_O=n-counts["raw_bio"], cleanup=counts["raw_bio"]-counts["bio"],
                  blocked=counts["bio"]-counts["final"])
    blocks = Counter("both" if r["g"] < .5 and r["topk"] < .5 else
                     "gate" if r["g"] < .5 else "topk"
                     for r in rows if r["bio"] and min(r["g"], r["topk"]) < .5)
    return dict(n=n, groups=len({groups[r["id"]] for r in rows}) if groups is not None else None,
                counts=counts, recall={k: v/n if n else None for k,v in counts.items()},
                blocked_by={k: blocks[k] for k in ("gate", "topk", "both")},
                shorter_than_min=sum(r["chars"] < 3 for r in rows),
                misses=misses, wrong=counts["final"]-counts["hit"])


def resample(rows, groups, rng, draws):
    """Sample clusters with replacement. All positive answers in a cluster travel together."""
    import numpy as np
    members = defaultdict(list)
    for r in rows:
        members[groups[r["id"]]].append(events(r))
    if len(members) < 2:
        return None
    data = np.array([[len(members[k]), *np.sum(members[k], axis=0)] for k in sorted(members)])
    result = np.empty((draws, len(STAGES)))
    for offset in range(0, draws, 64):
        part = result[offset:offset+64]
        batch = rng.integers(len(data), size=(len(part), len(data)))
        sums = data[batch].sum(axis=1)
        part[:] = sums[:,1:] / sums[:,:1]
    return result


def compare(rows, *, mix=None, partial=False, draws=2000, seed=13):
    if draws < 0:
        raise ValueError("Negative bootstrap count")
    complete = validate(rows, partial)
    groups = clusters(mix, rows) if mix is not None else None
    if groups is not None and draws:
        import numpy as np
        rng = np.random.default_rng(seed)
    else:
        draws = 0

    selected = defaultdict(list)
    for r in rows:
        selected[r["split"],r["dataset"]].append(r)
    samples, stats = {}, {}
    for split in POSITIVE:
        stats[split] = {}
        for name in NAMES:
            part = selected[split,name]
            stats[split][name] = summary(part, groups)
            if draws:
                samples[split,name] = resample(part, groups, rng, draws)
        stats[split]["micro"] = summary([r for r in rows if r["split"] == split], groups)
        if complete:
            stats[split]["benchmark"] = summary([r for r in rows if r["split"] == split
                                                  and r["dataset"] in BENCHMARK], groups)
            for mode in ("micro", "dev_weighted", "benchmark", "benchmark_dev_weighted"):
                weighted = mode.endswith("dev_weighted")
                subset = BENCHMARK if mode.startswith("benchmark") else NAMES
                weights = {k: POSITIVE["dev" if weighted else split][k] for k in subset}
                proportions = {name: n / sum(weights.values()) for name, n in weights.items()}
                if weighted:
                    stats[split][mode] = dict(recall={
                        k: sum(w * stats[split][name]["recall"][k] for name,w in proportions.items())
                        for k in STAGES})
                if draws and all(samples[split,n] is not None for n in subset):
                    samples[split,mode] = sum(w*samples[split,n] for n,w in proportions.items())

    gaps = {}
    for name in stats["train"]:
        if not complete and any(stats[s][name]["n"] !=
                (sum(POSITIVE[s].values()) if name == "micro" else POSITIVE[s][name]) for s in POSITIVE):
            continue  # Omit biased prefix differences from partial reports.
        gap = {k: stats["train"][name]["recall"][k]-stats["dev"][name]["recall"][k] for k in STAGES}
        ci = None
        if draws and all(samples.get((s,name)) is not None for s in POSITIVE):
            delta = samples["train",name] - samples["dev",name]
            ci = dict(zip(STAGES, np.quantile(delta, [.025,.975], axis=0).T.tolist()))
        gaps[name] = dict(delta=gap, interval95=ci)
    return dict(complete=complete, checkpoint=CHECKPOINT, thresholds=dict(g=.5, topk=.5),
                mix_sha256=MIX_SHA if groups is not None else None,
                bootstrap=dict(draws=draws, seed=seed), splits=stats, train_minus_dev=gaps)


def fmt(value):
    return "—" if value is None else f"{100*value:.2f}".replace(".", ",")


def dev_history(path, result):
    """Reconstruct micro scores from the full dev passes, including false positives."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "8acf7e1eea071826124256fd3eff10eeaff5a677fbbd54e9b6c8469f0ef410a6":
        raise ValueError("Unexpected Mixed validation history")
    history = []
    for point in json.loads(data):
        source = point["dev"]["datasets"]
        row = dict(step=point["step"])
        for key, names in (("micro", NAMES), ("benchmark", BENCHMARK)):
            tp, fp, fn = (sum(source[name]["response"][metric] for name in names)
                          for metric in ("tp", "fp", "fn"))
            row[key] = dict(tp=tp, fp=fp, fn=fn, recall=tp/(tp+fn), precision=tp/(tp+fp))
        history.append(row)
    if not result["complete"] or any(history[-1][k]["tp"] != result["splits"]["dev"][k]["counts"]["final"]
                                    for k in ("micro", "benchmark")):
        raise ValueError("Frozen recall differs from the original validation")
    return history


def markdown(result):
    stats = result["splits"]
    names = {**NAMES, "micro": "Все пять", "dev_weighted": "Пять с весами dev",
             "benchmark": "Три источника бенчмарка",
             "benchmark_dev_weighted": "Три с весами dev"}
    lines = ["# Полнота Mixed на train и dev", "",
             "Gemma 4 12B IT с BiGRU, шаг 1 009. Оба порога равны 0,5. "
             "В расчёт входят только ответы с размеченной ошибкой. "
             "Оценить точность и ложные тревоги по этой выборке нельзя.", ""]
    if not result["complete"]:
        lines += ["**Промежуточный расчёт.** Состав отдельных наборов ещё неполный. "
                  "Разность показана только для полностью обработанных пар выборок.", ""]
    lines += ["## Итоговая подсветка", "",
              "Полнота по ответам учитывает любое выделение. Для попадания нужна хотя бы одна "
              "общая непробельная позиция с размеченным фрагментом. Разность равна train минус dev.", "",
              "| Набор | Ответы train / dev | Train, % | Dev, % | Разность, п. п. | 95% ДИ, п. п. | "
              "Попадания train / dev, % |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    order = (*NAMES, "micro", "dev_weighted", "benchmark", "benchmark_dev_weighted")
    for name in order:
        if name not in result["train_minus_dev"]:
            continue
        gap = result["train_minus_dev"][name]
        a,b = (stats[s][name] for s in POSITIVE)
        n = f'{a["n"]} / {b["n"]}' if "n" in a else "—"
        low_high = gap["interval95"]
        interval = " … ".join(map(fmt, low_high["final"])) if low_high else "—"
        x, y = a["recall"], b["recall"]
        lines.append(f'| {names[name]} | {n} | {fmt(x["final"])} | {fmt(y["final"])} | '
                     f'{fmt(gap["delta"]["final"])} | {interval} | {fmt(x["hit"])} / {fmt(y["hit"])} |')
    if result["complete"]:
        lines += ["", "Отдельный срез охватывает TechQA, CUAD и TRIVIA+. Эти источники входят "
                  "в английский бенчмарк. Здесь используем только train и dev, без тестовых ответов. "
                  "В строках с весами dev усредняем полноту с одинаковыми для train и dev весами "
                  "по числу положительных ответов каждого источника на dev. В остальных строках "
                  "каждый ответ имеет одинаковый вес внутри своей выборки."]
    if result["bootstrap"]["draws"]:
        repeats = f'{result["bootstrap"]["draws"]:,}'.replace(",", " ")
        lines += ["", f"Для 95% интервалов использован групповой бутстреп, "
                  f'{repeats} повторов, seed {result["bootstrap"]["seed"]}. '
                  "Внутри каждого источника отдельно для train и dev выбираем с возвращением группы "
                  "с общими нормализованными вопросами или контекстами. В CUAD группируем только по договору. "
                  "Доли источников фиксированы. Интервалы характеризуют разброс при фиксированных весах модели."]
    lines += ["", "## Полнота по этапам, %", "",
              "Знаменатель каждого столбца — все положительные ответы строки. Gate и top-k проверены "
              "по отдельности. BIO показан до и после очистки с отключёнными фильтрами. "
              "Для итогового флага нужны оба фильтра и оставшийся фрагмент.", "",
              "| Набор | Выборка | Ответов | Gate | Top-k | Оба | BIO до очистки | BIO после | Флаг | Попадание |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    observed = [(names[k],s,stats[s][k]) for k in (*NAMES,"micro","benchmark")
                for s in POSITIVE if k in stats[s] and stats[s][k]["n"]]
    for name,s,r in observed:
        cells = " | ".join(fmt(r["recall"][k]) for k in STAGES if k != "bio_hit")
        lines.append(f'| {name} | {s} | {r["n"]} | {cells} |')
    lines += ["", "## Причины пропусков", "",
              "Сначала проверяем наличие любого BIO-фрагмента, затем очистку и только потом фильтры. "
              "Каждый пропуск попадает ровно в одну категорию. Последний столбец относится к ответам, "
              "которые получили подсветку мимо всех ошибок.", "",
              "| Набор | Выборка | Всего пропусков | Все O | Убрала очистка | Отсекли фильтры | Подсветка мимо |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name,s,r in observed:
        m = r["misses"]
        cells = " | ".join(str(m[k]) for k in MISSES)
        lines.append(f'| {name} | {s} | {sum(m.values())} | {cells} | {r["wrong"]} |')
    lines += ["", "## Фильтры и минимальная длина", "",
              "Первые три числовых столбца делят пропуски с готовым BIO-фрагментом по сработавшим "
              "фильтрам. Последний столбец отдельно показывает ответы длиной до двух символов. "
              "В них невозможно сохранить фрагмент при минимальной длине в три символа. "
              "Они уже учтены в столбцах «Все O» и «Убрала очистка» предыдущей таблицы.", "",
              "| Набор | Выборка | Только Gate | Только top-k | Оба | Весь ответ короче 3 символов |",
              "|---|---|---:|---:|---:|---:|"]
    for name,s,r in observed:
        b = r["blocked_by"]
        lines.append(f'| {name} | {s} | {b["gate"]} | {b["topk"]} | {b["both"]} | {r["shorter_than_min"]} |')
    if result.get("history"):
        lines += ["", "## Как менялся результат на dev за первую эпоху Mixed", "",
                  "Для этой таблицы использован [журнал обучения](../../output/analysis/rag-datasets/mix/history.json). "
                  "Он включает и чистые ответы, поэтому здесь доступна точность. Пороги одинаковы на всех шагах. "
                  "Суммируем срабатывания по источникам перед расчётом метрик. Исторических оценок "
                  "на всей обучающей выборке для первых трёх шагов нет.", "",
                  "| Шаг | Найдено из 613 | Полнота, % | Точность, % | Найдено из 305 на трёх источниках | Полнота, % | Точность, % |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for point in result["history"]:
            cells = [str(point["step"])]
            for key in ("micro", "benchmark"):
                item = point[key]
                cells.extend([str(item["tp"]), fmt(item["recall"]), fmt(item["precision"])])
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Разрыв по полноте может быть связан с обобщением, сложностью примеров, "
              "разметкой и порогами. Сам по себе он не показывает, помогут ли дополнительные эпохи. "
              "Dev уже использовали для выбора чекпоинта.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--mix", type=Path, help="Original Mixed JSONLs for source checks and bootstrap")
    parser.add_argument("--history", type=Path, help="Archived validation history for the same Mixed run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    payload = args.rows.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines()]
    result = compare(rows, mix=args.mix, partial=args.partial, draws=args.draws, seed=args.seed)
    if args.history:
        result["history"] = dev_history(args.history, result)
    result["rows_sha256"] = hashlib.sha256(payload).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (args.out/"REPORT.md").write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
