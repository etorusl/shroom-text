"""Regression checks for the positive-only Mixed train/dev recall comparison."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import report_train_dev_gap as report


def row(uid="trivia:1", split="train", **updates):
    values = dict(id=uid, dataset=uid.partition(":")[0], split=split,
                  g=.5, topk=.5, raw_bio=True, bio=True, hit=True, n=10, chars=3)
    values.update(updates)
    return values


def sha(data):
    return hashlib.sha256(data).hexdigest()


class RecallGap(unittest.TestCase):
    def test_denominators_and_exclusive_misses(self):
        rows = [row(), row("trivia:2", g=.49), row("trivia:3", topk=.49),
                row("trivia:4", g=.1, topk=.2, raw_bio=False, bio=False, hit=False),
                row("trivia:5", bio=False, hit=False, chars=2), row("trivia:6", hit=False)]
        result = report.compare(rows, partial=True)
        self.assertFalse(result["complete"])
        self.assertFalse(result["train_minus_dev"])
        train = result["splits"]["train"]["micro"]
        self.assertEqual(train["counts"], dict(gate=4, topk=4, both=3, raw_bio=5,
                                              bio=4, bio_hit=3, final=2, hit=1))
        self.assertEqual(train["misses"], dict(all_O=1, cleanup=1, blocked=2))
        self.assertEqual(train["blocked_by"], dict(gate=1, topk=1, both=0))
        self.assertEqual(train["shorter_than_min"], 1)
        self.assertEqual(train["wrong"], 1)
        self.assertEqual(train["recall"]["final"], 2/6)
        self.assertEqual(train["recall"]["hit"], 1/6)
        self.assertIsNone(result["splits"]["dev"]["micro"]["recall"]["final"])

    def test_reject_incomplete_inconsistent_and_duplicate(self):
        with self.assertRaises(ValueError):
            report.compare([row()])
        for bad in ([row(), row(split="dev")], [None], [row(uid="trivia:")], [row(dataset="cuad")],
                    [row(split="test")], [row(g=float("nan"))], [row(topk=1.1)], [row(n=0)],
                    [row(raw_bio=False)], [row(bio=False)], [row(hit=1)], [row(chars=2)],
                    [row(checkpoint="other")], [row(truncated=True)], []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                report.compare(bad, partial=True)

    def test_partial_cli(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            data = folder/"rows.jsonl"
            data.write_text(json.dumps(row())+"\n", encoding="utf-8")
            cmd = [sys.executable, "-B", report.__file__, "--rows", str(data), "--out", str(folder), "--partial"]
            subprocess.run(cmd, check=True, capture_output=True)
            result = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(result["rows_sha256"], sha(data.read_bytes()))
            md = (folder/"REPORT.md").read_text(encoding="utf-8")
            self.assertEqual(report.markdown(result), md)
            self.assertIn("Промежуточный", md)

    def test_grouping_and_masked_ids(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            raw = [("techqa:1", " A   B ", "X", True), ("techqa:2", "a b", "Y", False),
                   ("techqa:3", "C", " y ", True), ("cuad:1", "Q", "T", True),
                   ("cuad:2", "Q", "U", True), ("cuad:3", "R", "U", True)]
            content = "".join(json.dumps(dict(id=uid, prompt=q, context=c, response="foo",
                              labels=[{}] if positive else [], meta=dict(dataset=uid.partition(":")[0])))
                              +"\n" for uid,q,c,positive in raw).encode()
            (folder/"train.jsonl").write_bytes(content)
            (folder/"dev.jsonl").write_bytes(b"")
            rows = [row(uid) for uid,q,c,positive in raw if positive]
            with patch.dict(report.MIX_SHA, {"train":sha(content), "dev":sha(b"")}):
                groups = report.clusters(folder, rows)
                self.assertEqual(groups["techqa:1"], groups["techqa:3"])
                self.assertEqual(groups["cuad:2"], groups["cuad:3"])
                self.assertNotEqual(groups["cuad:1"], groups["cuad:3"])
                for bad in (row("techqa:1", chars=7),row("techqa:1",split="dev"),
                            row("techqa:2"),row("techqa:42")):
                    with self.assertRaises(ValueError):
                        report.clusters(folder, [bad])
                (folder/"dev.jsonl").write_bytes(content)
                with self.assertRaises(ValueError):
                    report.clusters(folder, rows)

    @unittest.skipUnless(find_spec("numpy"), "bootstrap needs numpy")
    def test_unpaired_bootstrap_and_weights(self):
        # The two cohorts have opposite compositions but identical per-source behaviour.
        parts = {"train": [6, 2, 2, 2, 2], "dev": [2, 6, 2, 2, 2]}
        counts = {s:dict(zip(report.NAMES, sizes)) for s,sizes in parts.items()}
        rows, hashes, clusters = [], {}, {}
        for s in parts:
            ids = []
            for name, n in counts[s].items():
                for j in range(n):
                    uid = f"{name}:{s}-{j}"
                    ids.append((uid,3))
                    rows.append(row(uid,split=s, g=float(name=="ragtruth")))
                    clusters[uid] = uid
            hashes[s] = sha(json.dumps(sorted(ids),separators=(",",":")).encode())
        with (patch.dict(report.POSITIVE,counts), patch.dict(report.IDS_SHA,hashes),
              patch.object(report,"clusters",return_value=clusters)):
            result = report.compare(rows,mix=Path("."),draws=100)
            self.assertTrue(result["complete"])
            gap = result["train_minus_dev"]
            self.assertAlmostEqual(gap["micro"]["delta"]["final"],4/14)
            self.assertAlmostEqual(gap["dev_weighted"]["delta"]["final"],0)
            self.assertEqual(result["splits"]["train"]["benchmark"]["n"],6)
            self.assertAlmostEqual(gap["benchmark"]["delta"]["final"],0)
            self.assertEqual(gap["benchmark_dev_weighted"]["interval95"]["final"],[0.,0.])
            self.assertEqual(gap["dev_weighted"]["interval95"]["final"],[0.,0.])
            self.assertEqual(result,report.compare(rows[::-1],mix=Path("."),draws=100))
            rows[0]["id"] = "ragtruth:unknown"
            with self.assertRaisesRegex(ValueError,"IDs"):
                report.compare(rows)

    def test_real_archive_if_present(self):
        folder = Path(__file__).resolve().parents[1]/".scratch/mix01"
        if not all((folder/f"{s}.jsonl").is_file() for s in report.POSITIVE):
            self.skipTest("local Mixed archive unavailable")
        rows = []
        for s in report.POSITIVE:
            with (folder/f"{s}.jsonl").open(encoding="utf-8") as file:
                for r in map(json.loads,file):
                    if r["labels"]:
                        rows.append(row(r["id"],s, chars=len(r["response"]),
                                        raw_bio=False,bio=False,hit=False))
        result = report.compare(rows,mix=folder,draws=0)
        self.assertEqual(result["splits"]["dev"]["micro"]["n"],613)
        self.assertEqual(result["splits"]["train"]["micro"]["n"],4655)


if __name__ == "__main__":
    unittest.main()
