"""Test source-grouped paired evaluation, including the archived character run."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.compare_token_qa import compare

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/ragtruth-qa/test.jsonl"
OLD = ROOT / "runs/ragtruth-echo/test/predictions.jsonl"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def prediction(uid, *spans):
    return dict(id=uid, labels=[dict(start=a, end=b) for a,b in spans])


def item(uid, text, *spans, source="s1", model="m"):
    return dict(prediction(uid, *spans), response=text, meta=dict(source_id=source, model=model))


class CompareTokenQA(unittest.TestCase):
    @unittest.skipUnless(GOLD.is_file(), "prepare the original RAGTruth QA split first")
    def test_baseline_published(self):
        old = rows(OLD)
        results = compare(rows(GOLD), old, old[::-1])
        metrics = json.loads((OLD.parent/"metrics.json").read_text())
        self.assertEqual(results["baseline"], results["token"])
        self.assertEqual(len(results["per_generator"]), 6)
        self.assertEqual(results["bootstrap"]["sources"], 150)
        for k,v in results["delta"].items():
            self.assertEqual(v, 0)
            self.assertEqual(results["bootstrap"]["delta_interval95"][k], [0,0])
        b = results["baseline"]
        for k in ("response","char"):
            self.assertEqual(b[k], metrics["rag"][k])
        for k in ("iou","dirty_iou"):
            self.assertAlmostEqual(b[k], metrics["final"][k])
        self.assertEqual((b["n"], b["n_dirty"], b["response"]["tp"], b["response"]["fp"]), (875,160,132,54))
        self.assertEqual((b["dirty_hits"], b["nonwhite_hits"], b["near_hits"]), (127,127,129))
        self.assertEqual((b["span_overlap"]["gold"], b["span_overlap"]["predicted"]), (232,420))
        self.assertEqual((b["span_overlap"]["matched_gold"], b["span_overlap"]["matched_pred"]), (182,205))
        self.assertEqual((b["span_near"]["matched_gold"], b["span_near"]["matched_pred"]), (187,229))
        json.dumps(results, allow_nan=False)

    def test_unicode_near_and_empty(self):
        data = [item("a","😀 word",(0,2)), item("b","x"*12,(0,1)),
                item("c","x"*13,(0,1)), item("d","clean",source="s2")]
        old = [prediction(r["id"]) for r in data]
        new = [prediction("a",(1,4)), prediction("b",(11,12)),
               prediction("c",(12,13)), prediction("d")]
        results = compare(data, old, new, repeats=100)
        t = results["token"]
        self.assertEqual(t["dirty_hits"], 1)
        self.assertEqual(t["nonwhite_hits"], 0)
        self.assertEqual(t["near_hits"], 2)
        self.assertEqual(t["char"]["tp"], 1)
        self.assertEqual(t["response"]["tp"], 3)
        self.assertAlmostEqual(t["highlighted_fraction"], 5/36)
        self.assertAlmostEqual(t["dirty_iou"], .25/3)
        self.assertAlmostEqual(results["baseline"]["iou"], .25)
        self.assertAlmostEqual(results["delta"]["near_hit_rate"], 2/3)
        self.assertAlmostEqual(results["delta"]["response_recall"], 1)

    def test_overlapping_masks_and_duplicate_spans(self):
        gold = [item("a","abcde",(0,1),(3,5),(3,5))]
        new = [prediction("a",(0,4),(0,4))]
        result = compare(gold,[prediction("a")],new, repeats=10)
        t = result["token"]
        self.assertEqual(t["span_overlap"]["matched_gold"], 2)
        self.assertEqual(t["span_overlap"]["matched_pred"], 1)
        self.assertEqual(t["span_overlap"]["gold"], 2)
        self.assertEqual(t["span_overlap"]["predicted"], 1)
        self.assertEqual(t["char"]["support"], 3)
        self.assertEqual(t["char"]["tp"], 2)
        self.assertEqual(t["char"]["fp"], 2)

    def test_grouped_deltas_keep_shared_responses_together(self):
        data = [item("a","x",(0,1)),item("b","y",(0,1),model="m2")]
        old, new = [prediction("a"),prediction("b")], [prediction("a",(0,1)),prediction("b")]
        result = compare(data, old, new, repeats=10)
        self.assertEqual(result["bootstrap"]["sources"],1)
        self.assertEqual(result["bootstrap"]["delta_interval95"]["response_recall"], [.5,.5])
        self.assertEqual(result["per_generator"]["m2"]["token"]["response"]["fn"], 1)

    def test_bad_input(self):
        gold = [item("a","a")]
        old = [prediction("a")]
        for invalid in [[], old*2, [prediction("bad")], [prediction("a", (0,2))],
                        [prediction("a", (0,True))], [prediction("a",(0,0))]]:
            with self.assertRaises(ValueError):
                compare(gold, old, invalid, repeats=5)
        with self.assertRaises(ValueError):
            compare(gold, old, old, repeats=0)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)/"nested"/"comparison.json"
            gold = Path(work)/"test.jsonl"
            pred = Path(work)/"pred.jsonl"
            gold.write_text(json.dumps(item("a","abc",(0,2)))+"\n")
            pred.write_text(json.dumps(prediction("a",(1,2)))+"\n")
            subprocess.run([sys.executable, "-B", str(ROOT/"scripts/compare_token_qa.py"),
                            "--test", str(gold), "--baseline", str(pred), "--new", str(pred),
                            "--out", str(out), "--repeats", "10"], capture_output=True, check=True)
            data = json.loads(out.read_text())
            self.assertEqual(data["sha256"]["token"], data["sha256"]["baseline"])
            self.assertEqual(data["bootstrap"]["repeats"],10)
            self.assertEqual(data["token"]["response"]["tp"],1)


if __name__ == "__main__":
    unittest.main()
