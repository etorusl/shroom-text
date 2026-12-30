"""Small deterministic tests for both directions and both control variants."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import report_move as mv


def fixture(root):
    cases = []
    for i in (1,2):
        cases.append(dict(id=f"move-{i:02d}", evidence_first=i==1, prompt="Where?",
                          claims=["A B.", "CDE."],
                          contexts=[f"{i} {s}" for s in ("A B C D","B A C D","A B D C","B A D C")]))
    data = root/"cases.json"
    data.write_text(json.dumps(cases))
    status = dict(status="complete",spec=dict(cases_sha256=mv.sha(data)),completed={})
    for model in mv.MODELS:
        folder = root/model
        folder.mkdir()
        rows = []
        for i,c in enumerate(cases):
            for v in range(4):
                # First story has perfect Mixed localization, but a closed Base Gate.
                # Second story gets only the first direction right for both models.
                gate = .25 if not v or (model=="base" and i==0) else .5
                flag = 0 if gate<.5 else (3 if i==1 and v==2 else v)
                a,b = (.875 if v&1 else .125),(.75 if v&2 else .25)
                p = [a,1.,a,a,1.,b,b,b,b]
                topk = sum(sorted(p)[-3:])/3
                labels = [dict(start=k,end=k+3) for bit,k in enumerate((0,5)) if flag & (1<<bit)]
                rows.append(dict(id=f"{c['id']}:{v}",g=gate,topk=topk,p=p,labels=labels,
                                 tokens=43,context_tokens=12,truncated=False))
        path = folder/"predictions.jsonl"
        path.write_text("".join(json.dumps(p)+"\n" for p in reversed(rows)))
        status["completed"][model] = dict(sha256=mv.sha(path),n=len(rows))
    (root/"status.json").write_text(json.dumps(status))
    return dict(cases=data,run=root,out=root/"report",full=False,draws=500)


class MoveTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = fixture(self.root)

    def test_scoring_and_control_slices(self):
        r = mv.run(**self.args)
        d = r["slices"]["all"]
        self.assertEqual(d["n"],2)
        self.assertEqual(d["base"]["gate_both"]["count"],1)
        self.assertEqual(d["base"]["move"]["count"],0)
        self.assertEqual(d["base"]["risk_move"]["count"],2)
        self.assertEqual(d["mixed"]["move"]["count"],1)
        self.assertEqual(d["mixed"]["clean"]["count"],2)
        self.assertEqual(d["mixed"]["dual"]["count"],2)
        self.assertEqual(d["mixed"]["all_four"]["count"],1)
        self.assertEqual(d["mixed"]["exact"]["count"],3)
        self.assertEqual(d["mixed"]["both"]["total"],4)
        self.assertEqual(d["mixed"]["both"]["count"],1)
        self.assertEqual(d["mixed"]["extra"]["count"],1)
        self.assertEqual(d["base"]["miss"]["count"],2)
        self.assertEqual(d["mixed"]["gap"]["value"],.625)
        self.assertEqual(d["confusion"]["mixed"],[[2,0,0,0],[0,2,0,0],[0,0,1,1],[0,0,0,2]])
        self.assertEqual(d["conditional"]["mixed"]["common_gate"],dict(total=1,count=0))
        self.assertEqual(d["overlap"]["move"],dict(both=0,mixed_only=1,base_only=0,neither=1))
        self.assertEqual(d["delta"]["move"]["value"],.5)
        self.assertEqual(d["delta"]["move"]["interval95"],[0,1])
        self.assertEqual(r["slices"]["evidence_first"]["delta"]["move"]["interval95"],[1,1])
        self.assertEqual(r["slices"]["routing_first"]["mixed"]["first_only"]["count"],1)
        self.assertEqual(r["slices"]["evidence_first"]["conditional"]["base"]["gate"]["total"],0)
        self.assertEqual(mv.markdown(r),(self.root/"report/report.md").read_text())
        self.assertEqual(r,mv.read(self.root/"report/metrics.json"))
        with (self.root/"report/cases.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),4)
        self.assertEqual(rows[1]["p1_1"],"0.875")
        self.assertEqual(rows[1]["mask_2"],"2")

    def test_overlap_ignores_spaces_and_uses_half_open_intervals(self):
        for start,end,expected in [(1,2,0),(3,4,0),(2,4,1),(3,5,2),(2,5,3),(0,6,3)]:
            p = dict(labels=[dict(start=start,end=end)],p=[.1,.9,.1,.9,.2,.2])
            self.assertEqual(mv.claim_scores(["A B","CD"],p),(expected,.1,.2))

    def test_ties_and_reversed_directions_fail(self):
        m = np.array([[[0,2,1,3],[0,1,2,0]]])
        g = np.ones_like(m,dtype=float)
        x = mv.measures(m,g,g,g,g)
        self.assertEqual(x["risk_move"].sum(),0)
        self.assertEqual(x["tie"].sum(),4)
        self.assertEqual(x["move"].sum(),1)
        self.assertEqual(x["all_four"].sum(),0)
        self.assertEqual(x["wrong"].sum(),2)
        self.assertEqual(x["miss"].sum(),2)
        self.assertEqual(x["extra"].sum(),2)

    def test_story_bootstrap_keeps_models_together(self):
        r = mv.run(**self.args)
        d = r["slices"]["all"]
        self.assertLess(d["base"]["first_only"]["interval95"][0],d["base"]["first_only"]["interval95"][1])
        self.assertEqual(d["delta"]["first_only"]["interval95"],[0.,0.])

    def test_incomplete_or_corrupt_run(self):
        with self.assertRaisesRegex(ValueError,"50 distinct"):
            mv.run(**(self.args|dict(full=True)))
        src = self.root/"base/predictions.jsonl"
        manifest = self.root/"status.json"
        status = mv.read(manifest)
        rows = list(map(json.loads,src.read_text().splitlines()))
        src.write_text(src.read_text()+"\n")
        with self.assertRaisesRegex(ValueError,"checksum"):
            mv.run(**self.args)
        for patch in ({"p":[]},{"g":.2},{"topk":.8},{"tokens":42},{"truncated":True},
                      {"id":rows[1]["id"]},{"labels":[dict(start=0,end=10)]}):
            src.write_text("".join(json.dumps(p)+"\n" for p in [rows[0]|patch,*rows[1:]]))
            status["completed"]["base"]["sha256"] = mv.sha(src)
            manifest.write_text(json.dumps(status))
            with self.assertRaises(ValueError):
                mv.run(**self.args)


if __name__=="__main__":
    unittest.main()
