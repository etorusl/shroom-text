import json
from pathlib import Path
import tempfile
import unittest

from scripts import report_highlight_control as control
from tests.test_mix_comparison import fixture, row, pred


class HighlightControlTest(unittest.TestCase):
    def test_matched_flags_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp))
            result = control.run(*args, datasets=["techqa"])
            data = result["datasets"]["techqa"]
            base, mix = data["all"]["baseline"], data["all"]["mixed"]
            self.assertEqual((base["n"], base["flagged"], base["false_positives"]), (4, 2, 1))
            self.assertEqual(base["clean_sentences_saved"], 2)
            self.assertEqual(base["gold_hits_lost"], 0)
            self.assertEqual(mix["clean_sentences_saved"], 1)
            self.assertEqual((mix["gold_hits_lost"], mix["answer_hits_lost"]), (1, 1))
            self.assertAlmostEqual(mix["whole"]["localization"]["f1"], 2/3)
            self.assertAlmostEqual(mix["localized"]["localization"]["f1"], .5)
            self.assertAlmostEqual(mix["whole"]["char"]["highlighted_fraction"], .5)
            partial = data["partial"]["baseline"]
            self.assertEqual((partial["n"], partial["flagged"], partial["clean_sentences_saved"]), (2, 1, 1))
            self.assertEqual(json.loads((args[-1]/"control.json").read_text()), result)
            for path in args[-1].iterdir():
                self.assertNotIn("PRIVATE_", path.read_text())
                self.assertNotIn("abc.  def.", path.read_text())
                self.assertNotIn("contradiction", path.read_text())

    def test_whole_span_control_is_not_a_boundary_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp), "rushallu")
            data = control.run(*args, datasets=["rushallu"])["datasets"]["rushallu"]
            self.assertNotIn("partial", data)
            mix = data["all"]["mixed"]
            self.assertIsNone(mix["clean_sentences_saved"])
            self.assertEqual(mix["whole"]["localization"]["f1"], 1)
            self.assertAlmostEqual(mix["whole"]["char"]["f1"], 16/28)
            self.assertIn("вырождается", (args[-1]/"control.md").read_text())

    def test_gate_alone_does_not_trigger_whole_answer(self):
        gold = row(0)
        actual = control.rt._measure(gold, pred(0, .9))
        full = control.whole(gold, actual, [50, 42])
        result = control.summarize([actual], [full])
        self.assertEqual(result["flagged"], 0)
        self.assertEqual(result["whole"]["char"]["highlighted_fraction"], 0)
        self.assertEqual(result["gold_hits_lost"], 0)

    def test_independent_filter_counts_and_inclusive_threshold(self):
        gold = {i: row(i) for i in (0, 2, 4)}
        predictions = {0: dict(pred(0, .4), topk=.7), 2: dict(pred(2, .5), topk=.2),
                       4: dict(pred(4, .5, 0), topk=.5)}
        counts = control.filters(gold, predictions)["positive"]
        self.assertEqual(counts, dict(n=3, gate_median=.5, topk_median=.5, gate=2, topk=2,
                                      both=1, short_both=0, final=1))
        gold[4]["response"] = "23"
        predictions[4]["labels"] = []
        short = control.filters(gold, predictions)["positive"]
        self.assertEqual((short["both"], short["short_both"], short["final"]), (1, 1, 0))
