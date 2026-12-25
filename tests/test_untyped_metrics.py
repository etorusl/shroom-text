import json
import unittest

from shroom.rag_metrics import rag_scores
from shroom.scoring import score
from shroom.untyped_metrics import untyped_scores


def example(uid, *spans):
    return {"id": uid, "response": " 🦊e\u0301ab", "labels": list(spans)}


def span(a, b, **kwargs):
    return {"start": a, "end": b, **kwargs}


class UntypedMetricTests(unittest.TestCase):
    def test_pooling_overlap_and_unordered_ids(self):
        # "🦊" counts once and the decomposed "é" counts twice.
        gold = [example("a", span(1, 4, label=None)), example("b", span(0, 1)),
                example("c"), example("d"), example("e", span(4, 6))]
        pred = [example("b", span(5, 6)), example("a", span(2, 5)),
                example("e"), example("d"), example("c", span(1, 3))]
        report = untyped_scores(gold, pred)
        self.assertEqual(report["n"], 5)
        self.assertEqual(report["n_clean"], 2)
        self.assertEqual(report["n_dirty"], 3)
        self.assertEqual(report["response"]["tp"], 2)
        self.assertEqual(report["response"]["tn"], 1)
        self.assertEqual(report["response"]["f1"], 2 / 3)
        self.assertEqual(report["char"]["tp"], 2)
        self.assertEqual(report["char"]["support"], 6)
        self.assertEqual(report["char"]["f1"], 1 / 3)
        self.assertEqual(report["dirty_hits"], 1)
        self.assertAlmostEqual(report["iou"], 1.5 / 5)
        self.assertAlmostEqual(report["dirty_iou"], .5 / 3)
        self.assertEqual(report["floor"], 2 / 5)
        json.dumps(report, allow_nan=False)

    def test_mixed_types_nested_adjacent_and_duplicates(self):
        def typed(a, b, category):
            return span(a, b, label=category, prob=1.0)

        x, y = "contradiction", "unsupported"
        gold = [example("a", typed(0, 4, x), typed(0, 4, x), typed(0, 4, y),
                        typed(1, 2, x), typed(4, 6, y)), example("b")]
        pred = [example("a", typed(0, 4, y), typed(2, 6, x), typed(2, 6, x)),
                example("b", typed(0, 1, y))]
        report = untyped_scores(gold, pred)
        self.assertEqual(report["char"]["tp"], 6)
        self.assertEqual(report["exact_span"]["support"], 3)
        self.assertEqual(report["exact_span"]["tp"], 1)
        self.assertEqual(report["exact_span"]["fp"], 2)
        rag, loc = rag_scores(gold, pred), score(gold, pred)
        self.assertEqual(report, {key: rag[key] if key in rag else loc[key] for key in report})
        for r in gold + pred:
            r["labels"] = [span(s["start"], s["end"]) for s in r["labels"]]
        self.assertEqual(untyped_scores(gold, pred), report)

    def test_empty_answers_and_empty_baseline(self):
        empty = dict(id="x", response="", labels=[])
        result = untyped_scores([empty], [{"id": "x", "labels": []}])
        self.assertEqual(result["iou"], 1.)
        self.assertEqual(result["dirty_iou"], 0.)
        self.assertEqual(result["exact_span"]["f1"], 0.)
        self.assertEqual(result["response"]["f1"], 0.)
        self.assertEqual(result["char"]["f1"], 0.)
        json.dumps(result, allow_nan=False)
        result = untyped_scores([empty, example("y", span(1, 2))], [empty, example("y")])
        self.assertEqual(result["floor"], result["iou"])

    def test_invalid_inputs(self):
        x = example("x")
        for a, b in [([], []), ([x], []), ([x], [example("y")]), ([x, x], [x, x]),
                     ([x], [x, x]), ([x], [{"id": "x"}]), ([dict(x, response=None)], [x])]:
            with self.assertRaises(ValueError):
                untyped_scores(a, b)
        for invalid in [span(2, 2), span(-1, 1), span(0, 7), span(True, 2), span(1, 3.5),
                        {"start": 2}, {}]:
            bad = example("x", invalid)
            for a, b in [(bad, x), (x, bad)]:
                with self.assertRaises(ValueError):
                    untyped_scores([a], [b])
