import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import report_mix_comparison as cmp
from scripts import report_rag_transfer as rt


def row(i, sentence=True):
    label = dict(start=6, end=10, label=None if sentence else "contradiction")
    return dict(id=str(i), context="PRIVATE_DOCUMENT", prompt="PRIVATE_QUESTION",
                response="abc.  def.", labels=[label] if i % 2 == 0 else [],
                meta=dict(group=f"g{i//2}", generator="test-model", source="fixture",
                          gold=int(i % 2 == 0), units=[[0, 4], [6, 10]] if sentence else []))


def pred(i, g, start=None):
    labels = [] if start is None else [dict(start=start, end=start+3, label="contradiction")]
    return dict(id=str(i), g=g, topk=.8, labels=labels, context_tokens=42, tokens=50, truncated=False)


OLD = [pred(0, .4), pred(1, .6, 0), pred(2, .8, 6), pred(3, .2)]
NEW = [pred(0, .9, 6), pred(1, .3), pred(2, .5, 0), pred(3, .5)]


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf-8")


def fixture(root, name="techqa"):
    data, baseline, mixed, out = (root/k for k in ("data", "old", "new", "out"))
    data.mkdir(exist_ok=True)
    rows = [row(i, name != "rushallu") for i in range(4)]
    write_jsonl(data/(name+".jsonl"), rows)
    for folder, predictions in ((baseline/name, OLD), (mixed/name, NEW)):
        folder.mkdir(parents=True)
        write_jsonl(folder/"predictions.jsonl", reversed(predictions))
        rt.save(folder, rt.report(rows, predictions))
        done = dict(name=name, n=4, positive=2, tokens=200, longest=50, smoke=False,
                    sha256=cmp._sha(folder/"predictions.jsonl"), metrics_sha256=cmp._sha(folder/"metrics.json"))
        (folder/"complete.json").write_text(json.dumps(done))
    return data, baseline, mixed, out


class TestComparison(unittest.TestCase):
    def test_paired_resampling_matches_expanded_clusters(self):
        a = [rt._measure(row(i), p) for i, p in enumerate(OLD)]
        b = [rt._measure(row(i), p) for i, p in enumerate(NEW)]
        boot = cmp.paired_bootstrap(a, b)
        self.assertEqual((boot["n_clusters"], boot["draws"]), (2, 2000))
        rng = np.random.default_rng(13)
        # Only three possible cluster multiplicities. Re-score literal duplicated rows.
        deltas = {}
        for indices in ((0, 0), (0, 1), (1, 1)):
            x, y = [cmp._rates(rt._summarize([data[i] for k in indices for i in (2*k, 2*k+1)]))
                    for data in (a, b)]
            deltas[indices] = {k: y[k]-x[k] for k in x}
        samples = [deltas[tuple(sorted(rng.integers(2, size=2)))] for _ in range(2000)]
        for k, item in boot["estimates"].items():
            self.assertEqual(item["valid_draws"], 2000)
            self.assertEqual(item["delta"], deltas[0, 1][k])
            self.assertEqual(item["interval95"], np.quantile([v[k] for v in samples], [.025, .975]).tolist())

    def test_no_spurious_uncertainty(self):
        rows = [rt._measure(row(i), OLD[i]) for i in (0, 2)]
        scores = cmp.paired_bootstrap(rows, rows, draws=15)["estimates"]
        self.assertIsNone(scores["gate.auroc"]["delta"])
        self.assertEqual(scores["gate.auroc"]["valid_draws"], 0)
        self.assertIsNone(scores["response.false_positive_rate"]["interval95"])
        self.assertEqual(scores["localization.f1"]["interval95"], [0, 0])
        self.assertEqual(cmp.paired_bootstrap(rows[:1], rows[:1])["draws"], 0)

    def test_end_to_end_and_no_private_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in cmp.DATASETS:
                args = fixture(Path(tmp), name)
            result = cmp.run(*args, draws=40)
            ds = result["datasets"]["techqa"]
            self.assertEqual(ds["positive_flow"]["miss"]["hit"], 1)
            self.assertEqual(ds["positive_flow"]["hit"]["wrong"], 1)
            self.assertEqual(ds["events"]["answer_hit"], dict(neither=0, both=0, lost=1, gained=1))
            self.assertEqual(ds["events"]["gate_fp"]["both"], 0)
            self.assertEqual(ds["events"]["response_fp"]["lost"], 1)
            self.assertEqual(ds["overall"]["mixed"]["localization"]["answer_hits"], 1)
            self.assertEqual(result["datasets"]["rushallu"]["regime"], "ood")
            out = args[-1]
            self.assertEqual(result, json.loads((out/"comparison.json").read_text()))
            report = (out/"report.md").read_text()
            for title in cmp.DATASETS.values():
                self.assertIn("## "+title, report)
            self.assertIn("Сквозная полнота", report)
            for path in out.iterdir():
                self.assertNotIn("PRIVATE_", path.read_text())
                self.assertNotIn("abc.  def.", path.read_text())

    def test_reject_stale_files_or_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, baseline, mixed, out = fixture(Path(tmp))
            folder = mixed/"techqa"
            f = folder/"metrics.json"
            metrics = json.loads(f.read_text())
            metrics["overall"]["gate"]["f1"] = .01
            f.write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, "checksums"):
                cmp.compare_dataset(data, baseline, mixed, "techqa", 10)
            done = folder/"complete.json"
            done.write_text(json.dumps(dict(json.loads(done.read_text()), metrics_sha256=cmp._sha(f))))
            with self.assertRaisesRegex(ValueError, "inconsistent overall"):
                cmp.compare_dataset(data, baseline, mixed, "techqa", 10)
            write_jsonl(folder/"predictions.jsonl", NEW[:2])
            with self.assertRaisesRegex(ValueError, "unmatched IDs"):
                cmp.compare_dataset(data, baseline, mixed, "techqa", 10)
