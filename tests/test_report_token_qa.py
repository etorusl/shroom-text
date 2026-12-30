"""Integration with the paired comparison and a frozen development selection."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.compare_token_qa import compare
from scripts.report_token_qa import render


class ReportTokenQA(unittest.TestCase):
    def setUp(self):
        positive = [{"start": 0, "end": 1}]
        items = [dict(id="a", response="abc", labels=positive, meta=dict(source_id="s", model="writer")),
                 dict(id="b", response="abc", labels=[], meta=dict(source_id="s", model="writer"))]
        baseline = [dict(id="a", labels=[]), dict(id="b", labels=positive)]
        self.result = compare(items, baseline, items, repeats=10)
        history = [dict(epoch=i, threshold=.45, dev_iou=.8-.01*abs(i-2), train_loss=.06*i)
                   for i in range(1, 6)]
        self.selection = dict(epoch=2, threshold=.45, dev_iou=.8, history=history)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name, obj in (("comparison", self.result), ("selection", self.selection)):
                (run / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")
            script = Path(__file__).resolve().parents[1] / "scripts/report_token_qa.py"
            subprocess.run([sys.executable, "-B", "-S", str(script), "--run", tmp], check=True)
            text = (run / "RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("Попадание по непробельному символу | 0,00 | 100,00 | +100,00 | +100,00 … +100,00", text)
            self.assertIn("Ложные тревоги среди чистых ответов | 100,00 | 0,00 | -100,00", text)
            self.assertIn("| writer | 2 | 1 | 0 / 1 | 1 / 0 |", text)
            self.assertIn("**эпоха 2**, порог **0,45**", text)
            self.assertIn("| 5 | 0,3000 | 0,45 | 77,00 |", text)
            self.assertFalse((run / "RESULTS.md.tmp").exists())

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "maximize"):
            render(self.result, dict(self.selection, **self.selection["history"][0]))
        with self.assertRaisesRegex(ValueError, "missing"):
            render(self.result, dict(self.selection, threshold=.7))
        self.result["delta"]["response_f1"] = .9
        with self.assertRaisesRegex(ValueError, "delta"):
            render(self.result, self.selection)

    def test_inconclusive_interval(self):
        self.result["bootstrap"]["delta_interval95"]["response_f1"] = [-.1, .2]
        self.assertIn("F1 по ответам — различие не установлено", render(self.result, self.selection))


if __name__ == "__main__":
    unittest.main()
