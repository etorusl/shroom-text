"""Transition checks on synthetic examples and an identity run in a temporary directory."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.token_qa_switches import analyze, BASE, TEST, ROOT, render


def pred(uid, *spans):
    return dict(id=uid, labels=[dict(start=a, end=b) for a,b in spans])


class TokenQASwitches(unittest.TestCase):
    def setUp(self):
        yes, miss = (0, 2), (1, 3)
        self.items = [dict(pred(i, yes), response="д а") for i in range(5)]
        self.items.extend(dict(pred(i), response="д а") for i in (5, 6))
        self.old = [pred(0, yes), pred(1, yes), pred(2), pred(3), pred(4, miss), pred(5, yes), pred(6)]
        self.raw = [dict(id=i, bio=[0,0,0] if i in (2,6) else [1,2,2]) for i in range(7)]
        self.new = [pred(0, yes), pred(1, miss), pred(2, yes), pred(3), pred(4, yes), pred(5), pred(6, miss)]

    def test_transitions(self):
        r = analyze(self.items, self.old, reversed(self.raw), reversed(self.new))
        self.assertEqual((r["retained"], r["lost"], r["recovered"], r["hit_delta"]), (1,1,2,1))
        self.assertEqual(r["dirty"]["hit"], dict(hit=1, miss=1, empty=0))
        self.assertEqual(r["dirty"]["empty_bio"]["hit"], 1)
        self.assertEqual(r["dirty"]["filtered"]["empty"], 1)
        self.assertEqual(r["dirty"]["miss"]["hit"], 1)
        self.assertEqual(r["clean"], dict(fp=dict(fp=0, tn=1), tn=dict(fp=1, tn=0)))
        self.assertEqual(r["fp_delta"], 0)
        self.assertNotIn("д а", render(r))
        self.assertNotIn("д а", json.dumps(r, ensure_ascii=False))

    def test_invalid_inputs(self):
        for raw in (self.raw[:-1], self.raw + [self.raw[-1]], self.raw[:-1]+[dict(id=6, bio=[0])],
                    [dict(id=0, bio=[0,0,0])]+self.raw[1:]):
            with self.assertRaises(ValueError):
                analyze(self.items, self.old, raw, self.new)
        for new in (self.new[:-1], self.new + self.new, [pred(0, (0, 4))] + self.new[1:]):
            with self.assertRaises(ValueError):
                analyze(self.items, self.old, self.raw, new)

    @unittest.skipUnless(TEST.is_file() and (BASE/"raw.jsonl").is_file(), "RAGTruth QA archive required")
    def test_cli_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/"test").mkdir()
            shutil.copyfile(BASE/"predictions.jsonl", run/"test/predictions.jsonl")
            subprocess.run([sys.executable, "-B", "-S", str(ROOT/"scripts/token_qa_switches.py"),
                            "--run", tmp], cwd=tmp, check=True)
            result = json.loads((run/"switches.json").read_text())
            self.assertEqual(result["n"], 875)
            self.assertEqual(result["retained"], 127)
            self.assertEqual(result["dirty"]["empty_bio"]["empty"], 20)
            self.assertEqual(result["dirty"]["filtered"]["empty"], 8)
            self.assertEqual(result["dirty"]["miss"]["miss"], 5)
            self.assertEqual(result["clean"]["fp"]["fp"], 54)
            self.assertEqual(result["clean"]["tn"]["tn"], 661)
            for k in ("lost", "recovered", "hit_delta", "fp_delta"):
                self.assertEqual(result[k], 0)
            self.assertIn("**127 → 127**", (run/"SWITCHES.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
