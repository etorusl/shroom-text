"""Check probability metrics independently from filtering and highlighting."""
import json
import math
import unittest

import numpy as np

from scripts.calibration_report import probability_metrics, report


def example(key, gold, candidates):
    units = [[0, 3], [4, 8]]

    def spans(indices):
        return [dict(start=units[i][0], end=units[i][1]) for i in indices]

    return dict(id=key, response="one two.", labels=spans(gold), bio_spans=spans(candidates),
                meta=dict(gold=int(bool(gold)), units=units))


class CalibrationReport(unittest.TestCase):
    def test_scoring_rules_bins_and_ties(self):
        info = probability_metrics([0, 1, 0, 1], [0, .5, .5, 1])
        self.assertAlmostEqual(info["auroc"], .875)
        self.assertAlmostEqual(info["average_precision"], (1 + 2/3)/2)
        self.assertAlmostEqual(info["brier"], .125)
        self.assertAlmostEqual(info["nll"], math.log(2)/2)
        self.assertEqual(info["ece"], 0.)
        self.assertEqual([x["n"] for x in info["reliability"]], [1,0,0,0,0,2,0,0,0,1])
        info = probability_metrics([0, 0], [1., .2])
        self.assertAlmostEqual(info["ece"], .6)
        self.assertIsNone(info["auroc"])
        self.assertIsNone(info["average_precision"])
        json.dumps(info, allow_nan=False)

    def test_detection_and_localization_can_differ(self):
        tiny = dict(id="c", response="42", labels=[dict(start=0, end=2)], bio_spans=[],
                    meta=dict(gold=1, units=[[0,2]]))
        sets = dict(techqa=[example("a", [0], [0]), example("b", [0], [1]), tiny],
                    trivia=[example("a", [1], [1]), example("b", [], [1])])
        probabilities = dict(techqa=np.array([.9, .8, .8]), trivia=[.1, .6])
        decisions = dict(techqa=np.ones(3, dtype=bool), trivia=[False, True])
        out = report(sets, probabilities, decisions)
        json.dumps(out, allow_nan=False)
        english = out["english"]
        self.assertEqual(english["n"], 5)
        self.assertEqual(english["calibration"]["n"], 5)
        self.assertAlmostEqual(english["calibration"]["brier"], (.01 + .04 + .04 + .81 + .36)/5)
        self.assertEqual(english["response"]["recall"], .5)
        self.assertEqual(english["response"]["fp"], 1)
        self.assertEqual(english["hit_recall"], .25)
        self.assertEqual(english["length_slices"]["chars_lt_3"]["n"], 1)
        self.assertEqual(english["diagnostics"], dict(
            positive=4, accepted=4, accepted_empty=1, positive_without_bio=1,
            positive_bio_filtered=1, flagged_positive_without_hit=1,
            bio_recall_ceiling=.75, bio_hit_recall_ceiling=.5))

    def test_contrasts_do_not_enter_pooled_test(self):
        items = [example(f"story:{i}", indices, indices)
                 for i, indices in enumerate(([], [0], [1], [0,1]))]
        sets = dict(move=items, natural=items, cuad=[example("a", [], [])])
        out = report(sets, {k: [.9]*len(v) for k, v in sets.items()},
                     dict(move=[1,1,1,1], natural=[1,1,0,1], cuad=[0]))
        self.assertEqual(out["move"]["relocation"]["move"], 1)
        self.assertEqual(out["natural"]["relocation"]["move"], 0)
        self.assertEqual(out["natural"]["relocation"]["empty"], 1)
        self.assertEqual(out["english"]["n"], 1)
        self.assertEqual(out["english"]["hit_recall"], 0.)

    def test_validation(self):
        for bad in ([2], [np.nan], [np.inf], [0, 1], [[0]], []):
            with self.assertRaises(ValueError):
                probability_metrics([1], bad)
            with self.assertRaises(ValueError):
                report({"techqa": [example("a", [], [])]}, {"techqa": [.2]}, {"techqa": bad})
        with self.assertRaises(ValueError):
            report({"techqa": [example("a", [], [])]}, {}, {})
        with self.assertRaises(ValueError):
            report({"move": [example("a:0", [], [])]}, {"move": [.6]}, {"move": [1]})


if __name__ == "__main__":
    unittest.main()
