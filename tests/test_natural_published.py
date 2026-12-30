"""Cross-check raw spans and threshold failures without relying on unit scoring code."""
import csv
from pathlib import Path
import tempfile
import unittest

from scripts import prepare_natural as design, report_natural as stats

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/analysis/rag-datasets/natural"
DOCS=ROOT/"docs/rag-mix"


class NaturalPublished(unittest.TestCase):
    def test_decisions(self):
        state=stats.read(OUT/"status.json")
        prev=stats.read(OUT.parent/"move"/"status.json")
        info=stats.read(OUT/"metrics.json")
        self.assertEqual(state["status"],"complete")
        for field in ("base","mixed","thresholds","cleanup","step"):
            self.assertEqual(state["spec"][field],prev["spec"][field])
        self.assertEqual(info["cases_sha256"],state["spec"]["cases_sha256"])
        self.assertEqual(stats.sha(OUT/"lengths.json"),state["lengths_sha256"])
        self.assertEqual(stats.markdown(info),(DOCS/"NATURAL_TABLES.md").read_text())
        with (OUT/"cases.csv").open(newline="",encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),60)
        for m in stats.MODELS:
            self.assertEqual(state["control"][m],dict(n=2,max_delta=0.,spans_match=True))
            self.assertEqual(state["smoke"][m]["n"],16)
            self.assertEqual(state["smoke"][m]["longest"],state["completed"][m]["longest"])
            self.assertEqual(state["completed"][m]["n"],120)
            self.assertEqual(stats.sha(OUT/m/"predictions.jsonl"),info["predictions_sha256"][m])
            self.assertEqual(state["completed"][m],stats.read(OUT/m/"complete.json"))
            decisions=[r for r in rows if r["model"]==m]
            correct=0
            failures=[0,0,0,0]
            for r in decisions:
                moved=True
                for v,block in [("1","first"),("2","second")]:
                    marked=set(r["blocks_"+v].split())
                    moved &= marked=={r[block]}
                    if not marked:
                        failures[int(float(r["g_"+v])>=.5)*2+int(float(r["topk_"+v])>=.5)]+=1
                correct+=int(moved)
            self.assertEqual(info["slices"]["all"][m]["move"]["count"],correct)
            self.assertEqual(failures,[18,1,3,0] if m=="base" else [23,0,4,0])

    def test_rebuild_when_available(self):
        if any(not (ROOT/p).exists() for p,_ in design.FILES.values()):
            self.skipTest("Original test corpora not installed")
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            design.freeze(design.build(),path)
            stats.run(path/"cases.json",OUT,path)
            self.assertEqual((OUT/"cases.csv").read_bytes(),(path/"cases.csv").read_bytes())
            self.assertEqual((DOCS/"NATURAL_TABLES.md").read_bytes(),(path/"report.md").read_bytes())


if __name__=="__main__":
    unittest.main()
