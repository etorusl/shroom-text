"""Recompute published measurements from archived per-character predictions."""
from pathlib import Path
import tempfile
import unittest

from scripts import examples_move, prepare_move, report_move as stats

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/analysis/rag-datasets/move"
DOCS=ROOT/"docs/rag-mix"


class MovePublished(unittest.TestCase):
    def test_inference_contract(self):
        cases=stats.read(OUT/"cases.json")
        self.assertEqual(prepare_move.build(),cases)
        state=stats.read(OUT/"status.json")
        parent=stats.read(OUT.parent/"cf-semantic"/"run.json")
        self.assertEqual(state["status"],"complete")
        for field in ("base","mixed","thresholds","cleanup","step"):
            self.assertEqual(state["spec"][field],parent["spec"][field])
        for m in stats.MODELS:
            self.assertEqual(state["control"][m],dict(n=2,max_delta=0.,spans_match=True))
            self.assertEqual(state["smoke"][m]["n"],8)
            self.assertEqual(state["smoke"][m]["longest"],state["completed"][m]["longest"])
            self.assertEqual(state["completed"][m]["n"],200)
            preds,_=stats.load_predictions(OUT,m,cases,state["completed"][m])
            for c in cases:
                self.assertEqual(len({preds[f"{c['id']}:{v}"]["context_tokens"] for v in range(4)}),1)

    def test_regeneration(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            out=stats.run(OUT/"cases.json",OUT,path)
            examples_move.run(OUT/"cases.json",OUT,path)
            for name in ("cases.csv","coverage.json"):
                self.assertEqual((OUT/name).read_bytes(),(path/name).read_bytes())
            self.assertEqual(stats.markdown(stats.read(OUT/"metrics.json")),stats.markdown(out))
            for source,doc in (("report.md","MOVE_TABLES.md"),("examples.md","MOVE_EXAMPLES.md")):
                self.assertEqual((path/source).read_bytes(),(DOCS/doc).read_bytes())
            for m,coverage in stats.read(path/"coverage.json").items():
                s=out["slices"]["all"][m]
                self.assertLessEqual(coverage["wrong_value_hits"],100-s["miss"]["count"])
                self.assertLessEqual(coverage["correct_value_hits"],s["extra"]["count"])
                self.assertLessEqual(coverage["more_than_half_correct"],s["extra"]["count"])


if __name__=="__main__":
    unittest.main()
