"""Check the reports against the published metrics without a GPU or a full dataset."""
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

from scripts import report_overlap as overlap
from scripts.report_rag_tuning import dev_grid

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class PublishedReportsTest(unittest.TestCase):
    def test_tables_rebuild(self):
        for name in ("rag", "context", "guardian", "rag_transfer"):
            with self.subTest(name=name):
                subprocess.run([sys.executable, str(ROOT/f"scripts/tables_{name}.py"), "--check"],
                               cwd=ROOT, check=True, stdout=subprocess.PIPE)
        records = json.loads((overlap.OUT/"metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(overlap.markdown(records), overlap.DOC.read_text(encoding="utf-8"))

    def test_docs_links_and_table_widths(self):
        index = (DOCS / "README.md").read_text(encoding="utf-8")
        for doc in sorted([*DOCS.rglob("*.md"), *ROOT.glob("*.md")]):
            with self.subTest(doc=doc):
                if doc.is_relative_to(DOCS) and doc != DOCS/"README.md":
                    self.assertIn(f"]({doc.relative_to(DOCS).as_posix()})", index)
                text = doc.read_text(encoding="utf-8")
                for target in re.findall(r"\]\(([^)]+)\)", text):
                    if target.startswith(("https://", "http://", "mailto:")):
                        continue
                    name, _, anchor = target.partition("#")
                    dest = (doc.parent/name).resolve() if name else doc
                    self.assertTrue(dest.is_relative_to(ROOT) and dest.exists(), (doc,target))
                    if anchor:
                        headings = re.findall(r"^#+ (.+)$",dest.read_text(encoding="utf-8"),re.M)
                        self.assertIn(anchor, [re.sub(r"[^\w -]","",h.lower()).replace(" ","-") for h in headings])
                width = None
                for n,line in enumerate(text.splitlines(),1):
                    if not line.startswith("|"):
                        width = None
                        continue
                    size = len(re.findall(r"(?<!\\)\|",line))
                    width = width or size
                    self.assertEqual(size, width, (doc,n))

    def test_dev_grid_selection_and_sanity(self):
        spans = [dict(start=0,end=1)]
        dev = [dict(id="dirty", response="a", labels=spans), dict(id="clean", response="b", labels=[])]
        raw = [dict(id="clean", bio=[1], g=0.25, p=[0.6]), dict(id="dirty", bio=[1], g=0.6, p=[0.6])]
        result = dev_grid(dev,raw)
        self.assertEqual(len(result),80)
        best, = [r for r in result if r["selected"]]
        self.assertEqual((best["g_thr"], best["tau"], best["mean_iou"]), (0.3,0.,1.))
        with (ROOT/"output/ragtruth/dev-grid.csv").open(encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        chosen, = [r for r in saved if int(r["selected"])]
        self.assertEqual(chosen, max(saved,key=lambda r:float(r["mean_iou"])))
        self.assertEqual((float(chosen["g_thr"]),float(chosen["tau"])),(.5,.5))
        self.assertEqual(len(saved),80)

    def test_zero_shot_totals(self):
        base = ROOT / "output/analysis/rag-datasets/baseline"
        overall = [json.loads((base/(k+".json")).read_text())["overall"]
                   for k in ("techqa", "cuad", "trivia", "rushallu")]
        self.assertEqual(sum(r["n"] for r in overall),2285)
        self.assertEqual(sum(r["gate"]["tp"]+r["gate"]["fn"] for r in overall),542)
        self.assertEqual(sum(r["gate"]["tp"] for r in overall),191)
        self.assertEqual(sum(r["response"]["tp"] for r in overall),141)
        self.assertEqual(sum(r["response"]["fp"] for r in overall),62)
        self.assertEqual(sum(r["localization"]["answer_hits"] for r in overall),139)


if __name__ == "__main__":
    unittest.main()
