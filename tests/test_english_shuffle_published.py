"""Integrity checks for the aggregate English context intervention report."""
import json
from pathlib import Path
import unittest

from scripts import report_english_shuffle as report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/analysis/rag-datasets"
SHUFFLE = OUT/"english-shuffle"


class PublishedShuffleTest(unittest.TestCase):
    def test_tables_and_splits(self):
        metrics = report.read(SHUFFLE/"metrics.json")
        tables = ROOT/"docs/rag-mix/SHUFFLE_TABLES.md"
        self.assertEqual(tables.read_text(encoding="utf-8"), report.markdown(metrics))
        self.assertEqual(metrics["overall"]["all"]["n"], 1469)
        self.assertEqual(metrics["overall"]["all"]["groups"], 617)
        self.assertEqual(metrics["overall"]["clean"]["n"], 1076)
        self.assertEqual(metrics["overall"]["clean_unflagged"]["n"], 966)
        for tag in report.MODELS:
            for slc in report.SLICES:
                totals = metrics["overall"][slc][tag]
                for stage in ("gate_pass", "flagged"):
                    switches = totals["transitions"][stage]
                    self.assertEqual(switches["after"]-switches["before"],
                                     switches["off_to_on"]-switches["on_to_off"])
                    for key, n in switches.items():
                        self.assertEqual(n, sum(part[slc][tag]["transitions"][stage][key]
                                                for part in metrics["datasets"].values()))

    def test_run_matches_checkpoints_controls_and_outputs(self):
        metrics = report.read(SHUFFLE/"metrics.json")
        run = report.read(SHUFFLE/"run.json")
        self.assertEqual(run["status"], "complete")
        self.assertEqual(run["spec"]["plan_sha256"], metrics["plan_sha256"])
        self.assertEqual(len(run["completed"]), 6)
        for tag, folder in (("base","baseline"),("mixed","mixed-test")):
            before = report.read(OUT/folder/"run.json")
            self.assertEqual(run["spec"][tag], before["spec"]["checkpoint"])
            for name in report.DATASETS:
                key = tag+"/"+name
                actual = run["completed"][key]
                old = before["completed"][name]
                self.assertEqual(actual["tokens"], old["tokens"])
                self.assertEqual(actual["n"], old["n"])
                self.assertEqual(run["control"][key], dict(n=2, max_delta=0., spans_match=True))
                self.assertEqual(run["smoke"][key]["longest"], actual["longest"])
                self.assertEqual(run["smoke"][key]["n"], 3)
                self.assertEqual(actual["plan_sha256"], metrics["plan_sha256"])
                self.assertEqual(metrics["hashes"][name][tag],
                                 {"original":old["sha256"], "shuffled":actual["sha256"]})
                new_flags = metrics["datasets"][name]["all"][tag]["transitions"]["flagged"]
                self.assertEqual(new_flags["after"],actual["flagged"])
                orig = report.read(OUT/folder/(name+".json"))["overall"]["response"]
                self.assertEqual(new_flags["before"],orig["tp"] + orig["fp"])
