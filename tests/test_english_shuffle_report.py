"""Paired statistics, group counts, masks and integrity checks for context shuffling."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import report_english_shuffle as report


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")


def pred(i, g, start=None):
    labels = [] if start is None else [dict(start=start, end=start+3)]
    return dict(id=str(i), g=g, topk=.8, labels=labels, context_tokens=10, tokens=34, truncated=False)


def fixture(root):
    data, base, mixed, shuffle, out = [root/d for d in ("input", "base", "mixed", "shuffle", "out")]
    data.mkdir()
    shuffle.mkdir()
    rows = [dict(id=str(i), prompt="PRIVATE_QUESTION", response="abc defghi",
                 context=f"PRIVATE_CONTEXT_{i//2}", labels=[dict(start=0, end=3)] if i==0 else [],
                 meta={"gold": int(i==0), "group": str(i)}) for i in range(4)]
    pairs = [[str(i), str((i+2)%4)] for i in range(4)]
    jsonl(data/"techqa.jsonl", rows)
    (shuffle/"plan.json").write_text(json.dumps(dict(seed=13, datasets=dict(techqa=dict(groups=2, pairs=pairs)))))
    a = [pred(0, .8, 0), pred(1, .2), pred(2, .5, 0), pred(3, .1)]
    b = [pred(0, .6, 3), pred(1, .7, 0), pred(2, .4), pred(3, .4)]
    c = [pred(0, .8, 0), pred(1, .1), pred(2, .2), pred(3, .1)]
    d = [pred(0, .8, 0), pred(1, .5, 0), pred(2, .6, 2), pred(3, .7, 3)]
    for folder, preds in ((base, a), (shuffle/"base", b), (mixed, c), (shuffle/"mixed", d)):
        sub = folder/"techqa"
        sub.mkdir(parents=True)
        jsonl(sub/"predictions.jsonl", reversed(preds))
        info = dict(name="techqa", n=len(preds), smoke=False, sha256=report.sha(sub/"predictions.jsonl"))
        if folder.parent == shuffle:
            info.update(model=folder.name, plan_sha256=report.sha(shuffle/"plan.json"))
        (sub/"complete.json").write_text(json.dumps(info))
    return data, base, mixed, shuffle, out


class ShuffleReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = fixture(Path(tmp.name))

    def test_paired_results(self):
        result = report.run(*self.args, datasets=["techqa"])
        sub = result["datasets"]["techqa"]
        self.assertEqual(result["overall"], sub)
        self.assertEqual((sub["all"]["n"], sub["all"]["groups"]), (4, 2))
        a, b = sub["all"]["base"], sub["all"]["mixed"]
        self.assertEqual(a["transitions"]["flagged"], dict(before=2, after=2, off_to_on=1, on_to_off=1))
        self.assertEqual(a["transitions"]["gate_pass"], a["transitions"]["flagged"])
        self.assertAlmostEqual(a["gate_mean"]["delta"], .125)
        self.assertEqual(a["mask_changed"]["n"], 3)
        self.assertEqual(b["characters"], dict(total=40, before=3, after=12))
        self.assertEqual(sub["all"]["contrast"]["flagged"]["delta"], .75)
        common = sub["clean_unflagged"]
        self.assertEqual((sub["clean"]["n"], common["n"]), (3, 2))
        self.assertEqual(common["base"]["flagged"]["after"], .5)
        self.assertEqual(common["mixed"]["flagged"]["after"], 1.)
        self.assertIsNone(sub["positive"]["contrast"]["gate_mean"]["interval95"])
        output = self.args[-1]
        self.assertEqual(result, report.read(output/"metrics.json"))
        self.assertEqual(report.markdown(result), (output/"report.md").read_text())
        for path in output.iterdir():
            self.assertNotIn("PRIVATE_", path.read_text())
            self.assertNotIn("abc defghi", path.read_text())
        # Context 1 has matching shifts (+1, +1), context 2 opposite shifts (-1, +2).
        self.assertEqual(sub["all"]["contrast"]["flagged"]["interval95"], [0., 1.5])

    def test_cluster_bootstrap_shared_samples_and_variable_group_size(self):
        rows = [dict(dataset="a", group=i) for i in (0, 0, 1)]
        values = np.asarray([[[1], [1]], [[0], [1]], [[0], [0]]])
        n, samples = report.bootstrap(rows, values, draws=15, seed=13)
        self.assertEqual(n, 2)
        rng = np.random.default_rng(13)
        for actual, draw in zip(samples, rng.integers(2, size=(15, 2)), strict=True):
            expanded = [values[i] for j in draw for i, r in enumerate(rows) if r["group"]==j]
            np.testing.assert_allclose(actual, np.mean(expanded, axis=0))

    def test_fail_closed(self):
        path = self.args[-2]/"plan.json"
        plan = report.read(path)
        plan["datasets"]["techqa"]["pairs"][0][1] = "0"
        path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "donor IDs"):
            report.run(*self.args, datasets=["techqa"])

    def test_mismatch_and_threshold(self):
        path = self.args[-2]/"mixed/techqa/complete.json"
        path.write_text(json.dumps(report.read(path) | {"plan_sha256": "wrong"}))
        with self.assertRaisesRegex(ValueError, "checksum"):
            report.run(*self.args, datasets=["techqa"])
        for p in (pred(0, .499, 0), pred(0, 1., -1), pred(0, 1., 8), pred(0, float("nan")),
                  pred(0, .8, 0) | {"topk": .49}, pred(0, .9) | {"truncated": True}):
            with self.assertRaises(ValueError):
                report.measure(p, 10)


if __name__ == "__main__":
    unittest.main()
