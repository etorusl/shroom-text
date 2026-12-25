"""Location-aware answer metrics and bidirectional span coverage."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.report_overlap import extract, grouped, intervals, measurements


class OverlapTests(unittest.TestCase):
    def test_half_open_and_thresholds(self):
        rows = [dict(gold=[(0, 5)], predicted=[(4, 6), (5, 6), (15, 17), (16, 20)])]
        self.assertEqual(measurements(rows, -1)["hit_pred_spans"], 1)
        self.assertEqual(measurements(rows, 0)["hit_pred_spans"], 2)
        self.assertEqual(measurements(rows, 10)["hit_pred_spans"], 3)
        rows = [dict(predicted=[(0, 5)], gold=rows[0]["predicted"])]
        self.assertEqual(measurements(rows, 10)["hit_gold_spans"], 3)

    def test_multiple_hits_and_misses(self):
        rows = [
            dict(gold=[(1, 2), (3, 5)], predicted=[(0, 6), (1, 3)]),
            dict(gold=[(1, 2)], predicted=[(12, 14)]),
            dict(gold=[(2, 5)], predicted=[]),
            dict(gold=[], predicted=[(3, 5)]),
            dict(gold=[], predicted=[]),
        ]
        m = measurements(rows, -1)
        self.assertEqual(m["span_recall"], .5)
        self.assertEqual(m["span_precision"], .5)
        self.assertEqual(m["span_recall_in_flagged"], 2 / 3)
        self.assertEqual(m["answer_precision"], 1 / 3)
        self.assertEqual(m["answer_recall"], 1 / 3)
        self.assertEqual(m["hit_given_both"], .5)
        self.assertEqual(measurements(rows, 10)["hit_answers"], 2)
        self.assertIsNone(measurements(rows[-1:], -1)["span_precision"])

    def test_deduplicate_and_validate(self):
        self.assertEqual(intervals([dict(start=1, end=3, label=k) for k in ("a", "b")], 3), [(1, 3)])
        for a,b in [(1, 1), (-1, 1), (0, 4), (True, 2)]:
            with self.assertRaises(ValueError):
                intervals([dict(start=a, end=b)], 3)

    def test_join_by_id_and_grouping(self):
        with TemporaryDirectory() as d:
            ref, pred = Path(d) / "ref", Path(d) / "pred"
            rows = [dict(id=str(n), labels=[dict(start=0, end=1)] if n else [],
                         response="Я", meta=dict(model="toy", answerable=bool(n))) for n in range(2)]
            lines = [json.dumps(row) + "\n" for row in rows]
            ref.write_text("".join(lines))
            pred.write_text("".join(reversed(lines)))
            scores = list(grouped(extract("toy", ref, pred)))
            self.assertEqual(len(scores), 12)
            self.assertEqual(next(s for s in scores if s["group"] == "test")["hit_answers"], 1)
            for invalid in [lines[:1], lines + lines]:
                pred.write_text("".join(invalid))
                with self.assertRaises(ValueError):
                    list(extract("toy", ref, pred))
