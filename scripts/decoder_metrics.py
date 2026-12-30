"""Metrics for fixed and learned decoder filters on sentence-labeled answers.

Response flags count nonempty span lists. A sentence is positive if a span
covers any non-whitespace character in it. Character counts use the union
of full intervals including whitespace, matching report_rag_transfer.
"""
from collections import Counter, defaultdict

if __package__:
    from .report_rag_transfer import _index, _prf, _response
else:
    from report_rag_transfer import _index, _prf, _response


def _coverage(item, text, *, reference):
    spans = item.get("labels")
    if not isinstance(spans, (list, tuple)):
        raise ValueError(f"{item['id']}: missing labels")
    chars = set()
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError(f"{item['id']}: expected a span dictionary")
        a, b = span.get("start"), span.get("end")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError(f"{item['id']}: invalid offsets")
        if reference and "text" in span and span["text"] != text[a:b]:
            raise ValueError(f"{item['id']}: inconsistent gold quote")
        chars.update(range(a, b))
    return chars


def _measurements(rows, preds):
    refs, predictions = _index(rows), _index(preds)
    if not refs or refs.keys() != predictions.keys():
        raise ValueError("Empty split or mismatched IDs")
    for key, row in refs.items():
        pred = predictions[key]
        text, meta = row.get("response"), row.get("meta")
        if not isinstance(text, str) or not text.strip() or not isinstance(meta, dict):
            raise ValueError(f"{key}: missing answer or metadata")
        if pred.get("truncated", False) is not False:
            raise ValueError(f"{key}: incomplete prediction")
        for field in ("g", "topk"):
            if field in pred and (type(pred[field]) not in (int, float) or not 0 <= pred[field] <= 1):
                raise ValueError(f"{key}: invalid {field}")
        units, y = meta.get("units"), meta.get("gold")
        if not isinstance(units, (list, tuple)) or not units:
            raise ValueError(f"{key}: missing scoring units")
        ref_chars = _coverage(row, text, reference=True)
        marked = _coverage(pred, text, reference=False)
        if type(y) not in (int, bool) or y not in (0, 1) or y != bool(ref_chars):
            raise ValueError(f"{key}: invalid response label")
        gold, found = set(), set()
        prev = 0
        for i, unit in enumerate(units):
            if not isinstance(unit, (list, tuple)) or len(unit) != 2:
                raise ValueError(f"{key}: expected a pair of unit offsets")
            a, b = unit
            if (type(a) is not int or type(b) is not int or not prev <= a < b <= len(text)
                    or text[prev:a].strip() or not text[a:b].strip()):
                raise ValueError(f"{key}: invalid or incomplete scoring units")
            prev = b
            ink = {j for j in range(a, b) if not text[j].isspace()}
            if not ink.isdisjoint(ref_chars):
                gold.add(i)
            if not ink.isdisjoint(marked):
                found.add(i)
        if text[prev:].strip() or bool(gold) != bool(y):
            raise ValueError(f"{key}: missing answer suffix or blank gold")
        yield row, gold, found, ref_chars, marked


def _metrics(tp, predicted, gold):
    return dict(_prf(tp, predicted, tp, gold), tp=tp, fp=predicted-tp, fn=gold-tp)


def aggregate(rows, preds):
    """Micro-average answers, sentence projections and characters with frozen offsets."""
    flags, totals = Counter(), Counter()
    for row, gold, found, ref_chars, marked in _measurements(rows, preds):
        flags[bool(gold), bool(marked)] += 1
        length = len(row["response"])
        common = len(gold & found)
        totals.update(n=1, predicted=len(found), gold=len(gold), hits=common,
                      partial=int(0 < len(gold) < len(row["meta"]["units"])),
                      answer_hits=int(common > 0), chars=length, char_gold=len(ref_chars),
                      char_predicted=len(marked), char_hits=len(ref_chars & marked),
                      share=len(marked)/length)
    response = _response(flags[True, True], flags[False, True],
                         flags[True, False], flags[False, False])
    local = _metrics(totals["hits"], totals["predicted"], totals["gold"])
    local.update(answer_hits=totals["answer_hits"], partial_answers=totals["partial"], mode="sentence")
    char = _metrics(totals["char_hits"], totals["char_predicted"], totals["char_gold"])
    char.update(total=totals["chars"],
                highlighted_fraction=totals["char_predicted"]/totals["chars"],
                mean_highlighted_fraction=totals["share"]/totals["n"])
    return dict(n=totals["n"], response=response, localization=local, char=char)


def relocation(rows, preds):
    """Count complete matched stories and separate single-error outcomes.

    move requires exactly the expected unit in both directions. target_move
    ignores additional non-target units. hit_both allows any extra units.
    The keys exact, hit, empty and extra count 2*n individual single-error inputs.
    """
    stories = defaultdict(dict)
    for row, gold, found, _, _ in _measurements(rows, preds):
        key, _, version = row["id"].rpartition(":")
        if not key.strip() or version not in ("0", "1", "2", "3"):
            raise ValueError(f"{row['id']}: expected story:version")
        stories[key][int(version)] = (row, gold, found)
    counts = dict.fromkeys(("move", "hit_both", "target_move", "clean", "dual", "all_four",
                            "exact", "hit", "empty", "extra"), 0)
    for key, versions in stories.items():
        if len(versions) != 4:
            raise ValueError(f"{key}: missing version")
        ref = versions[0][0]
        for row, _, _ in versions.values():
            if (row["response"] != ref["response"] or row["meta"]["units"] != ref["meta"]["units"]
                    or row.get("prompt") != ref.get("prompt")):
                raise ValueError(f"{key}: changed response, question or segmentation")
        gold = [versions[v][1] for v in range(4)]
        found = [versions[v][2] for v in range(4)]
        targets = gold[1] | gold[2]
        if (gold[0] or len(gold[1]) != 1 or len(gold[2]) != 1
                or len(targets) != 2 or targets != gold[3]):
            raise ValueError(f"{key}: inconsistent intervention labels")
        counts["clean"] += not found[0]
        counts["dual"] += found[3] == targets
        counts["all_four"] += found == gold
        counts["move"] += found[1:3] == gold[1:3]
        counts["hit_both"] += all(gold[v] <= found[v] for v in (1, 2))
        counts["target_move"] += all(found[v] & targets == gold[v] for v in (1, 2))
        for v in (1, 2):
            counts["exact"] += found[v] == gold[v]
            counts["hit"] += gold[v] <= found[v]
            counts["empty"] += not found[v]
            counts["extra"] += bool(found[v] - gold[v])
    return dict(n=len(stories), **counts)
