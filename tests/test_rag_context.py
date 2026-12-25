"""Small paired context intervention checks. No model or remote data needed."""
import unittest
from scripts.report_rag_context import compare, summarize


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.items = [
            dict(id=str(i), context=s, response="word", meta=dict(source_id=s), labels=[])
            for i, s in enumerate(("a", "a", "b"))
        ]
        self.before = [dict(context=r["context"], g=.25, predicted=[]) for r in self.items]
        self.after = [dict(context=c, g=.75, predicted=[dict(start=0, end=3)])
                      for c in ("b", "b", "a")]

    def test_paired_shifts_and_coverage(self):
        output = summarize(compare(self.items, self.before, self.after), .5)
        self.assertEqual(output["sources"], 2)
        self.assertEqual(output["flips_0_to_1"], 3)
        self.assertEqual(output["changed_mask"], 3)
        self.assertEqual(output["mean_char_coverage"], [0.,.75])
        self.assertEqual(output["paired_delta_interval95"]["gate"], [.5,.5])

    def test_no_fixed_points(self):
        self.after[0]["context"] = "a"
        with self.assertRaises(ValueError):
            compare(self.items, self.before, self.after)
