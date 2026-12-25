"""Gate-only scoring never consults span labels or the second threshold."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.report_guardian_gate import bootstrap, paired, report, save, scorer


class GuardianGateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name)
        self.gold, self.pred, self.out = path / "labels", path / "pred", path / "out"
        self.labels = [
            dict(id=str(i), label=y, domain=None if i == 1 else "airline", origin="dialogue",
                 cluster=str(i // 2), kind="text" if y else "tool")
            for i, y in enumerate([1, 0, 0, 1])
        ]
        self.scores = [
            dict(id=str(i), g=g, tokens=n, truncated=i == 3, topk=0., labels=[])
            for i, (g,n) in enumerate(zip([.9, .5, .15, .5], [4096, 4097, 8192, 33000]))
        ]

    def read(self):
        for path, records in [(self.gold, self.labels), (self.pred, self.scores[::-1])]:
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return paired(self.gold, self.pred)

    def test_tied_scores_and_threshold(self):
        rows = self.read()
        stats = scorer(rows)()
        self.assertEqual([stats[k] for k in ("tp", "fp", "fn", "tn")], [2, 1, 0, 1])
        self.assertEqual(stats["auroc"], .875)
        self.assertAlmostEqual(stats["average_precision"], (1 + 2/3) / 2)
        self.assertEqual(stats["f1"], .8)
        self.assertEqual(stats["always_one_f1"], 2/3)
        tied = scorer([dict(r, g=.1) for r in rows])()
        self.assertEqual(tied["auroc"], .5)
        self.assertEqual(tied["average_precision"], .5)
        self.assertEqual(tied["f1"], 0)

    def test_alignment_and_input_errors(self):
        original = self.scores
        for bad in [original[:-1], original * 2, original + [dict(original[0], id="missing")]]:
            self.scores = bad
            with self.assertRaises(ValueError):
                self.read()
        for update in (dict(g=float("nan")), dict(tokens=0), dict(truncated=0), dict(g=True)):
            self.scores = [dict(original[0], **update), *original[1:]]
            with self.assertRaises(ValueError):
                self.read()
        self.scores = original
        self.labels[-1]["label"] = None
        with self.assertRaises(ValueError):
            self.read()

    def test_cluster_draws_and_weighted_ties(self):
        rows = self.read()
        weighted = scorer(rows)(np.array([2, 2, 1, 1]))
        self.assertEqual(weighted, scorer(rows + rows[:2])())
        for i, row in enumerate(rows):
            row["cluster"] = str(row["label"])
        info = bootstrap(rows, draws=64)
        self.assertEqual(info, bootstrap(rows, draws=64))
        self.assertEqual(info["n_clusters"], 2)
        auc = info["estimates"]["auroc"]
        self.assertLess(auc["valid_draws"], 64)
        self.assertEqual(auc["interval95"], [.875, .875])
        self.assertIsNone(bootstrap(rows[:1])["estimates"]["auroc"]["interval95"])

    def test_grouped_reports(self):
        result = report(self.read())
        self.assertEqual(result["by_tokens"]["4097-8192"]["n"], 2)
        self.assertEqual(result["by_truncated"]["true"]["n"], 1)
        self.assertEqual(result["by_domain"]["null"]["n"], 1)
        self.assertIsNone(result["by_kind"]["tool"]["auroc"])
        self.assertIsNone(result["by_kind"]["tool"]["average_precision"])
        save(self.out, result)
        self.assertEqual(json.loads((self.out / "metrics.json").read_text()), result)
        with (self.out / "summary.csv").open(encoding="utf-8-sig") as file:
            row = next(csv.DictReader(file))
            self.assertEqual(row["group"], "overall")
            self.assertEqual(int(row["n"]), 4)
