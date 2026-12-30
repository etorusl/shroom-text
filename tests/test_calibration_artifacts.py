"""Check the frozen detector, operating rules and generated report without a GPU."""
import hashlib
import json
from pathlib import Path
import unittest

from scripts import report_calibration as report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/analysis/rag-datasets/calibration"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless((OUT / "diagnostics.json").is_file(), "needs saved control data")
class CalibrationArtifacts(unittest.TestCase):
    def test_published_report(self):
        path = ROOT / "docs/rag-mix/CALIBRATION.md"
        self.assertEqual(report.render(OUT), path.read_text(encoding="utf-8"))

    def test_frozen_decomposition(self):
        diagnostics = read(OUT/"diagnostics.json")
        raw = diagnostics["breakdown"]["english"]
        positives = [counts for key, counts in raw.items() if key != "clean"]
        self.assertEqual(sum(sum(row.values()) for row in positives), 393)
        self.assertEqual(sum(raw["clean"].values()), 1076)
        self.assertEqual(sum(raw["neither"].values()), 101)
        self.assertEqual(raw["both"]["candidate"], 249)
        self.assertEqual(sum(row.get("candidate",0) for row in positives), 291)
        self.assertEqual(sum(row.get("all_O",0) for row in positives), 63)
        self.assertEqual(sum(row.get("short_span",0) for row in positives), 21)
        self.assertEqual(sum(row.get("short_answer",0) for row in positives), 18)
        self.assertEqual(raw["clean"]["candidate"], 164)
        self.assertEqual(diagnostics["dev"]["mixed"]["fixed"]["tp"], 413)
        self.assertEqual(diagnostics["dev"]["mixed"]["no_gates"]["tp"], 476)

    def test_smokes_and_sample_counts(self):
        features = read(OUT/"features/smoke.ok.json")
        self.assertEqual(features["longest"], 62942)
        self.assertEqual(features["n"], 110)
        for folder, size in (("smoke",110), ("benchmark-smoke",66)):
            proof = read(OUT/folder/"complete.json")
            self.assertTrue(proof["smoke"])
            self.assertEqual(proof["checkpoint"], features["checkpoint"])
            self.assertEqual(list(proof["results"]), list(report.METHODS))
            for job in proof["results"].values():
                self.assertEqual(job["status"], "complete")
                self.assertEqual(job["n_dev"], size)

    def test_full_artifacts(self):
        reference = read(ROOT/"benchmark/v1/reference_metrics.json")["mixed"]["overall"]
        checkpoint = read(OUT/"diagnostics.json")["checkpoint"]
        for cohort, n, positives in (("full",2129,613),("benchmark",1122,305)):
            path = OUT/cohort
            status = read(path/"status.json")
            self.assertIn(status["status"], ("running","waiting_full_features","complete"))
            jobs, details = report.read_jobs(path,n)
            self.assertEqual(set(jobs), {k for k,v in status["jobs"].items() if v=="complete"})
            self.assertEqual(set(jobs),set(details))
            if status["status"]=="complete":
                self.assertEqual(set(jobs),set(report.METHODS))
                self.assertEqual(read(path/"complete.json")["results"],jobs)
            baseline = details["baseline"]["english"]
            self.assertEqual(baseline["response"],reference["response"])
            self.assertEqual(baseline["localization"]["answer_hits"],247)
            self.assertAlmostEqual(baseline["diagnostics"]["bio_hit_recall_ceiling"],285/393)
            fold_hashes = set()
            for method, job in jobs.items():
                with self.subTest(cohort=cohort, method=method):
                    model = read(path/method/"model.json")
                    self.assertEqual(model["state"]["n_fit"],n)
                    self.assertEqual(model["checkpoint"],checkpoint)
                    self.assertFalse(model["smoke"])
                    self.assertEqual(job["policy"],model["policy"])
                    for name in ("model.json","metrics.json","selection.json"):
                        self.assertEqual(digest(path/method/name),job["files"][name])
                    selection = read(path/method/"selection.json")
                    self.assertEqual(selection["n_folds"],5)
                    self.assertEqual(sum(f["n"] for f in selection["folds"]),n)
                    self.assertEqual(sum(f["positive"] for f in selection["folds"]),positives)
                    fold_hashes.add(selection["folds_sha256"])
                    self.assertEqual(selection["response"],job["dev"])
                    self.assertEqual(job["policy"]["feasible"],job["dev"]["precision"]>=.7)
                    result = details[method]["english"]
                    self.assertEqual(job["response"],result["response"])
                    self.assertLessEqual(result["response"]["tp"],291)
                    self.assertLessEqual(result["response"]["fp"],164)
                    self.assertEqual(result["diagnostics"]["positive_without_bio"],102)
                    self.assertEqual(result["n"],1469)
                    self.assertEqual(job["natural"]["n"],30)
                    self.assertEqual(job["move"]["n"],50)
            self.assertEqual(len(fold_hashes),1)


if __name__=="__main__":
    unittest.main()
