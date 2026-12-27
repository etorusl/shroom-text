"""Contract and reference parity checks for the standalone v1 scorer."""
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from benchmark.v1.score import score


ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / "benchmark/v1/score.py"


def span(a, b):
    return dict(start=a, end=b)


def gold(key, *labels):
    return dict(id=key, response="A 😄.\n\téx!", labels=list(labels),
                meta=dict(gold=int(bool(labels)), units=[[0, 4], [6, 9]], source="same"))


class BenchmarkScorer(unittest.TestCase):
    def setUp(self):
        self.rows = [gold("a:1", span(0, 4)), gold("a:2"),
                     gold("b:1", span(6, 9)), gold("b:2")]
        self.preds = [
            dict(id="a:1", labels=[span(2, 3), span(2, 4)], g=.9),
            dict(id="a:2", labels=[span(4, 6), span(1, 2)], g=.5),
            dict(id="b:1", labels=[span(3, 7)], g=.5),
            dict(id="b:2", labels=[], g=.2),
        ]

    def test_micro_unicode_union_whitespace_and_ties(self):
        result = score(iter(self.rows), reversed(self.preds))
        combined = result["overall"]
        self.assertEqual(combined["n"], 4)
        self.assertEqual(combined["gate"]["auroc"], .875)
        self.assertEqual(combined["response"]["fp"], 1)
        self.assertEqual(combined["response"]["f1"], .8)
        self.assertEqual(combined["localization"]["predicted"], 3)
        self.assertEqual(combined["localization"]["f1"], .8)
        chars = combined["char"]
        self.assertEqual((chars["tp"], chars["predicted"], chars["gold"]), (3, 9, 7))
        self.assertEqual(chars["f1"], .375)
        groups = result["by_dataset"]
        self.assertEqual(set(groups), {"a", "b"})
        self.assertEqual(groups["a"]["localization"]["f1"], 1.)
        self.assertEqual(groups["a"]["response"]["fp"], 1)
        self.assertEqual(groups["b"]["localization"]["fp"], 1)
        self.assertEqual(groups["b"]["response"]["f1"], 1.)

    def test_clean_predictions_optional_gate_and_single_class(self):
        preds = [dict(id=r["id"], labels=[]) for r in self.rows]
        result = score(self.rows, preds)["overall"]
        self.assertIsNone(result["gate"])
        for field in ("response", "localization", "char"):
            for metric in ("precision", "recall", "f1"):
                self.assertEqual(result[field][metric], 0.)
        clean = score(self.rows[-1:], self.preds[-1:])["overall"]
        self.assertIsNone(clean["gate"]["auroc"])
        self.assertEqual(clean["response"]["accuracy"], 1.)
        tied = score(self.rows, [dict(p, g=1) for p in preds])["overall"]
        self.assertEqual(tied["gate"]["auroc"], .5)
        self.assertEqual(tied["response"], result["response"])

    def test_reject_incomplete_or_duplicate_ids(self):
        row, pred = self.rows[0], self.preds[0]
        for rows, preds in (
            ([], []), ([row], []), ([row], [pred, self.preds[1]]),
            ([row], [pred, pred]), ([row, row], [pred]),
            ([row], [dict(pred, id="a:9")]), ([row], [dict(pred, id="")]),
            ([dict(row, id=None)], [pred]), ([row], [None]),
        ):
            with self.subTest(rows=rows, preds=preds), self.assertRaises(ValueError):
                score(rows, preds)

    def test_reject_invalid_spans_and_scores(self):
        row, pred = self.rows[0], self.preds[0]
        for bad in (span(0, 10), span(-1, 2), span(2, 2), span(2, 1),
                    span(0, 1.0), span(False, 1), {"start": 0}, [0, 1]):
            with self.subTest(span=bad), self.assertRaises(ValueError):
                score([row], [dict(pred, labels=[bad])])
            with self.subTest(gold=bad), self.assertRaises(ValueError):
                score([dict(row, labels=[bad])], [pred])
        for g in (None, True, "0.3", -1, 1.1, float("nan"), float("inf")):
            with self.subTest(g=g), self.assertRaises(ValueError):
                score([row], [dict(pred, g=g)])
        with self.assertRaises(ValueError):
            score(self.rows[:2], [pred, dict(id="a:2", labels=[])])
        with self.assertRaises(ValueError):
            score([row], [dict(pred, truncated=True)])
        with self.assertRaises(ValueError):
            score([row], [dict(id="a:1")])

    def test_reject_inconsistent_gold(self):
        row, pred = self.rows[0], self.preds[0]
        for units in ([], [[0, 2]], [[0, 4], [3, 9]], [[0, 4], [7, 9]], [[0, 4], [6, 10]]):
            with self.subTest(units=units), self.assertRaises(ValueError):
                score([dict(row, meta=dict(gold=1, units=units))], [pred])
        for labels in ([], [span(4, 6)], [dict(span(0, 1), text="z")]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                score([dict(row, labels=labels)], [pred])

    def test_cli_standalone(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            for name, items in (("test", self.rows), ("predictions", self.preds)):
                data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
                (path / f"{name}.jsonl").write_text(data, encoding="utf-8")
            cmd = [sys.executable, "-I", "-S", str(SCORER), "--gold", "test.jsonl",
                   "--predictions", "predictions.jsonl"]
            output = subprocess.check_output(cmd, cwd=work)
            subprocess.check_call([*cmd, "--out", "metrics.json"], cwd=work)
            self.assertEqual(json.loads(output), score(self.rows, self.preds))
            self.assertEqual(output, (path / "metrics.json").read_bytes())
            wrong_split = subprocess.run([*cmd, "--verify-v1"], cwd=work, capture_output=True)
            self.assertNotEqual(wrong_split.returncode, 0)
            self.assertIn(b"does not match SHROOM Text Benchmark v1.0.0", wrong_split.stderr)
            (path / "predictions.jsonl").write_text("{\n", encoding="utf-8")
            failed = subprocess.run(cmd, cwd=work, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(b"predictions.jsonl:1", failed.stderr)
            self.assertFalse(failed.stdout)

    @unittest.skipUnless(
        find_spec("numpy") and all((ROOT / "scripts" / name).is_file() for name in
                                   ("decoder_metrics.py", "report_rag_transfer.py", "report_guardian_gate.py")),
        "optional reference scripts or NumPy unavailable",
    )
    def test_reference_parity(self):
        from scripts.decoder_metrics import aggregate
        from scripts.report_guardian_gate import scorer

        def verify(rows, preds):
            scores = {p["id"]: p["g"] for p in preds}
            paired = [dict(label=r["meta"]["gold"], g=scores[r["id"]]) for r in rows]
            expected = aggregate(rows, preds)
            expected["gate"] = dict(auroc=scorer(paired)()["auroc"])
            self.assertEqual(score(rows, reversed(preds))["overall"], expected)

        verify(self.rows, self.preds)
        # Also compare any locally installed full runs without requiring a data download.
        root = ROOT / ".scratch"
        for dataset in ("techqa", "cuad", "trivia"):
            gold_file = root / "transfer_data" / f"{dataset}.jsonl"
            for model in ("base", "mixed"):
                pred_file = root / "rag-mix-eval" / model / dataset / "predictions.jsonl"
                if gold_file.is_file() and pred_file.is_file():
                    with gold_file.open(encoding="utf-8") as g, pred_file.open(encoding="utf-8") as p:
                        verify(list(map(json.loads, g)), list(map(json.loads, p)))


if __name__ == "__main__":
    unittest.main()
