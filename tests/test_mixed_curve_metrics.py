import json
import unittest

from scripts.mixed_curve_metrics import SOURCES, summarize


def example(uid, *, gold=True, raw=True, spans=((0, 3),), g=.5, topk=.5):
    row = dict(id=uid, dataset=uid.split(":")[0], response="猫🙂x\u2003abc",
               labels=[dict(start=0, end=4)] if gold else [])
    pred = dict(id=uid, g=g, topk=topk, raw_bio=raw,
                bio_spans=[dict(start=a, end=b) for a, b in spans])
    return row, pred


class MixedCurveMetrics(unittest.TestCase):
    def test_micro_benchmark_and_positive_denominators(self):
        examples = [
            example("ragtruth:1", spans=((3, 7),)),  # only whitespace in common
            example("ragognize:1", g=.49),
            example("techqa:1"),
            example("techqa:2", topk=.49),
            example("cuad:1", raw=False, spans=()),
            example("trivia:1", spans=()),  # cleanup without all-O
            example("ragtruth:0", gold=False),
            example("ragognize:0", gold=False, raw=False, spans=()),
            example("techqa:0", gold=False, g=0.),
            example("cuad:0", gold=False),
            example("trivia:0", gold=False, topk=0.),
        ]
        rows, preds = zip(*examples)
        result = summarize(rows, preds)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(set(result["datasets"]), set(SOURCES))
        micro = result["micro"]
        self.assertEqual((micro["n"], micro["positives"]), (11, 6))
        self.assertEqual(micro["response"], dict(tp=2, fp=2, fn=4, tn=3,
                                               precision=.5, recall=2/6, f1=.4))
        self.assertEqual(micro["gate"]["tp"], 5)
        self.assertEqual(micro["topk"]["tp"], 5)
        self.assertEqual(micro["all_o_rate_all"], 2/11)
        for key, count in (("hit", 1), ("all_o", 1), ("empty_bio", 2)):
            self.assertEqual(micro[key], count)
            self.assertEqual(micro[key + "_rate"], count/6)
        b = result["benchmark"]
        self.assertEqual((b["n"], b["positives"]), (7, 4))
        self.assertEqual(b["response"], dict(tp=1, fp=1, fn=3, tn=2,
                                              precision=.5, recall=.25, f1=1/3))
        self.assertEqual(b["hit_rate"], .25)
        self.assertEqual(result["datasets"]["ragtruth"]["hit"], 0)
        self.assertEqual(result["datasets"]["techqa"]["hit_rate"], .5)
        self.assertEqual(result["datasets"]["trivia"]["all_o"], 0)
        self.assertEqual(result["datasets"]["trivia"]["empty_bio"], 1)

    def test_hit_once_for_multiple_overlaps_and_no_sentence_units_needed(self):
        row, pred = example("trivia:1", spans=((0, 3), (4, 7)))
        row["labels"].append(dict(start=4, end=7))
        train = summarize([row], [pred])
        self.assertEqual(train["benchmark"]["hit"], 1)
        self.assertEqual(train["micro"]["hit_rate"], 1.)
        self.assertEqual(summarize([dict(row, units=[[0, 4], [4, 7]])], [pred]), train)

    def test_invalid_predictions_and_pairs(self):
        row, pred = example("techqa:1")
        for change in (dict(id="other"), dict(g=float("nan")), dict(topk=1.1),
                       dict(raw_bio=False), dict(raw_bio=1), dict(bio_spans=None),
                       dict(bio_spans=[dict(start=1, end=8)])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([row], [dict(pred, **change)])
        other, second = example("cuad:1")
        for rows, preds in (([], []), ([row], []), ([row, row], [pred, pred]),
                            ([row, other], [second, pred]), ([dict(row, dataset="new")], [pred])):
            with self.assertRaises(ValueError):
                summarize(rows, preds)


if __name__ == "__main__":
    unittest.main()
