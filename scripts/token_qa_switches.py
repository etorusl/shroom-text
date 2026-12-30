"""Count paired transitions from the frozen character run to the token run on RAGTruth QA."""
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/ragtruth-echo/test"
TEST = ROOT / "data/ragtruth-qa/test.jsonl"
EXPECTED = {"hit": 127, "empty_bio": 20, "filtered": 8, "miss": 5, "fp": 54, "tn": 661}


def rows(path):
    with path.open(encoding="utf-8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def index(records):
    by_id = {}
    for row in records:
        uid = row["id"]
        if uid in by_id:
            raise ValueError(f"Duplicate ID {uid}")
        by_id[uid] = row
    return by_id


def spans(record, length):
    labels = record.get("labels")
    if not isinstance(labels, list):
        raise ValueError(f"{record['id']}: missing labels")
    pairs = []
    for span in labels:
        a, b = span.get("start"), span.get("end")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= length:
            raise ValueError(f"{record['id']}: invalid span")
        pairs.append((a, b))
    return pairs


def outcome(text, gold, pred):
    if not gold:
        return "fp" if pred else "tn"
    if not pred:
        return "empty"
    if any(text[max(a, c):min(b, d)].strip() for a, b in gold for c, d in pred):
        return "hit"
    return "miss"


def analyze(items, baseline, raw, token):
    old, new = index(baseline), index(token)
    gold = index(items)
    if not gold or not gold.keys() == old.keys() == new.keys():
        raise ValueError("Unmatched test or prediction IDs")
    dirty = {k: dict(hit=0, miss=0, empty=0) for k in ("hit", "empty_bio", "filtered", "miss")}
    clean = {k: dict(fp=0, tn=0) for k in ("fp", "tn")}
    # Stream raw.jsonl. It also contains character scores and type logits, neither needed here.
    for row in raw:
        uid = row["id"]
        if uid not in gold:
            raise ValueError(f"Unknown or duplicate raw ID {uid}")
        item = gold.pop(uid)
        text = item["response"]
        n = len(text)
        ref, a, b = (spans(record, n) for record in (item, old[uid], new[uid]))
        tags = row["bio"]
        if len(tags) != n or any(t not in (0, 1, 2) for t in tags):
            raise ValueError(f"{uid}: invalid BIO sequence")
        if a and not any(tags):
            raise ValueError(f"{uid}: character prediction without BIO")
        before, after = outcome(text, ref, a), outcome(text, ref, b)
        if before == "empty":
            before = "filtered" if any(tags) else "empty_bio"
        (dirty if ref else clean)[before][after] += 1
    if gold:
        raise ValueError("Missing raw IDs")
    held = dirty["hit"]["hit"]
    back = sum(v["hit"] for k, v in dirty.items() if k != "hit")
    lost = sum(dirty["hit"].values()) - held
    return dict(n=len(old), dirty=dirty, clean=clean, retained=held, lost=lost, recovered=back,
                hit_delta=back-lost, fp_delta=clean["tn"]["fp"]-clean["fp"]["tn"])


def render(result):
    dirty, clean = result["dirty"], result["clean"]
    hits = sum(dirty["hit"].values())
    missed = sum(sum(v.values()) for k, v in dirty.items() if k != "hit")
    lines = [
        "# RAGTruth QA · что изменилось при переходе к токенам", "",
        f"Из {hits} прежних попаданий токенная модель сохранила **{result['retained']}**, "
        f"потеряла **{result['lost']}**. Из {missed} пропусков исправила **{result['recovered']}**. "
        f"Итого попаданий **{hits} → {hits + result['hit_delta']}**.", "",
        "| Символьная модель | Ответов с ошибкой | Токены попали | Мимо | Пусто |",
        "|---|---:|---:|---:|---:|"]
    for k, title in (("hit", "Попадание"), ("empty_bio", "Пустой BIO"),
                     ("filtered", "Подсветка отсечена"), ("miss", "Подсветка мимо")):
        v = dirty[k]
        lines.append(f"| {title} | {sum(v.values())} | {v['hit']} | {v['miss']} | {v['empty']} |")
    false = sum(clean["fp"].values())
    lines += [
        "", f"Ложные тревоги на чистых ответах **{false} → {false + result['fp_delta']}**. "
        f"Убрано {clean['fp']['tn']}, добавлено {clean['tn']['fp']}.", "",
        "| Символьная модель | Чистых ответов | Токены подсветили | Пусто |",
        "|---|---:|---:|---:|"]
    for k, title in (("fp", "Ложная тревога"), ("tn", "Нет подсветки")):
        v = clean[k]
        lines.append(f"| {title} | {sum(v.values())} | {v['fp']} | {v['tn']} |")
    lines += [
        "", f"Сопоставлены {result['n']} ответов по ID при зафиксированных предсказаниях. "
        "Попадание требует хотя бы одного общего непробельного символа с любой эталонной ошибкой "
        "в ответе. Две модели могут попасть в разные ошибки одного ответа. "
        "Пустой BIO означает, что все метки равны O. В строке «Подсветка отсечена» "
        "есть B или I, но итоговый список выделений пуст. В строке «Подсветка мимо» "
        "есть выделения без попаданий."]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    result = analyze(rows(TEST), rows(BASE/"predictions.jsonl"), rows(BASE/"raw.jsonl"),
                     rows(run/"test/predictions.jsonl"))
    totals = {k: sum(v.values()) for k, v in {**result["dirty"], **result["clean"]}.items()}
    if totals != EXPECTED:
        raise ValueError(f"Unexpected RAGTruth QA baseline cohorts {totals}")
    (run/"switches.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    (run/"SWITCHES.md").write_text(render(result), encoding="utf-8")


if __name__ == "__main__":
    main()
