"""Reproduce the published tables using only the aggregate metrics."""
import json
from pathlib import Path
import unittest

from scripts import report_highlight_control as control
from scripts import report_mix_comparison as paired
from scripts import report_rag_mix_dev as development
from scripts import tables_rag_transfer as tables


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/"docs/rag-mix"
DATA = ROOT/"output/analysis/rag-datasets"
EVAL = DATA/"mixed-test"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class MixedReportsTest(unittest.TestCase):
    def test_tables(self):
        for published, content in (
                ("DEV.md", development.render()),
                ("TEST_TABLES.md", tables.render(mixed=True)),
                ("COMPARISON.md", paired.markdown(read(EVAL/"comparison.json"))),
                ("CONTROL.md", control.markdown(read(EVAL/"control.json")))):
            self.assertEqual((DOCS/published).read_text(encoding="utf-8"), content, published)

    def test_checkpoint_and_inputs(self):
        parent = read(DATA/"baseline/run.json")
        run = read(EVAL/"run.json")
        smoke = read(EVAL/"smoke.json")
        self.assertTrue(smoke["smoke"])
        self.assertFalse(run["smoke"])
        self.assertEqual(smoke["status"], "complete")
        self.assertEqual(smoke["spec"], run["spec"])
        self.assertEqual(run["control"], {"n":10, "max_gate_delta":0., "spans_match":True})
        self.assertEqual(run["spec"]["parent"], parent["spec"]["checkpoint"])
        for key in ("order", "data", "lengths", "model", "revision", "thresholds", "cleanup", "echo"):
            self.assertEqual(run["spec"][key], parent["spec"][key])
        for path, digest in parent["spec"]["code"].items():
            self.assertEqual(run["spec"]["code"][path], digest)
        for name, result in run["completed"].items():
            self.assertEqual(smoke["completed"][name]["n"], 3)
            self.assertEqual(smoke["completed"][name]["longest"], result["longest"])
            for key in ("n", "tokens", "positive", "longest"):
                self.assertEqual(result[key], parent["completed"][name][key])

    def test_paired_results(self):
        comparison = read(EVAL/"comparison.json")
        checks = read(EVAL/"control.json")
        self.assertEqual(comparison["thresholds"], {"g_thr": .5, "tau": .5})
        self.assertEqual(set(comparison["datasets"]), set(paired.DATASETS))
        for name, ds in comparison["datasets"].items():
            self.assertEqual(ds["bootstrap"]["draws"], 2000)
            for tag, folder in (("baseline", DATA/"baseline"), ("mixed", EVAL)):
                overall = read(folder/(name+".json"))["overall"]
                self.assertEqual(ds["overall"][tag], overall)
                ctl = checks["datasets"][name]["all"][tag]
                self.assertEqual(ctl["localized"]["localization"], overall["localization"])
                self.assertEqual(ctl["localized"]["char"], overall["char"])
                self.assertEqual(ctl["filters"]["positive"]["final"], overall["response"]["tp"])
                self.assertEqual(ctl["filters"]["clean"]["final"], overall["response"]["fp"])
                for key, value in paired._rates(overall).items():
                    self.assertEqual(ds["bootstrap"]["estimates"][key][tag], value)
                hits = ds["events"]["answer_hit"]
                change = "lost" if tag == "baseline" else "gained"
                self.assertEqual(hits["both"]+hits[change], overall["localization"]["answer_hits"])
