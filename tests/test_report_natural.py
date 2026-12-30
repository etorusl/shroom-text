"""Tests for movement among multiple blocks in a fixed benchmark-style answer."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import report_natural as rn
from scripts.prepare_natural import units_from_starts, versions


def setup_run(root):
    cases=[]
    for i,name in enumerate(("cuad","techqa")):
        text=f"Alpha {i} " + "detail "*80 + "Beta"
        units=units_from_starts(text,[0,text.index("detail"),text.index("Beta")])
        changes=[[["aa","zz"]],[["cc dd","dd cc"]]]
        cases.append(dict(id=f"{name}-{i:04}",row=i,dataset=name,group=name,
                          contexts=versions(f"{name} aa bb cc dd",changes),
                          changes=changes,same_words=[True,False,True,False],
                          target=[0,2],anchors=["Alpha","Beta"],response=text,
                          prompt="Who won?",units=units))
    source=root/"cases.json"
    source.write_text(json.dumps(cases))
    status=dict(status="complete",spec=dict(cases_sha256=rn.sha(source)),completed={})
    for model in rn.MODELS:
        folder=root/model
        folder.mkdir()
        entries=[]
        for i,c in enumerate(cases):
            for v in range(4):
                # Both models correctly mark each target. Base sometimes marks
                # unrelated text. Both also mark an unrelated block on control 2.
                marked=[0] if v==1 else [2] if v==2 else [0,2] if v==3 else []
                if (i==1 and v==0) or (model=="base" and i==0 and v==1):
                    marked.append(1)
                spans=[dict(start=c["units"][j][0],end=c["units"][j][0]+2)
                       for j in sorted(marked)]
                p=[1.]*len(c["response"])
                for (a,b),value in zip(c["units"],(.75 if v&1 else .125,.875,.75 if v&2 else .25)):
                    p[a:b]=[value]*(b-a)
                entries.append(dict(id=f"{c['id']}:{v}",g=.5,p=p,topk=sum(sorted(p)[-(len(p)//20):])/(len(p)//20),
                                    labels=spans,truncated=False,tokens=123,context_tokens=68))
        path=folder/"predictions.jsonl"
        path.write_text("".join(json.dumps(x)+"\n" for x in entries[::-1]))
        status["completed"][model]=dict(n=8,sha256=rn.sha(path))
    (root/"status.json").write_text(json.dumps(status))
    return dict(cases=source,run=root,out=root/"analysis",draws=100,full=False)


class TestNatural(unittest.TestCase):
    def test_strict_vs_target_only_and_slices(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            result=rn.run(**setup_run(root))
            s=result["slices"]["all"]
            self.assertEqual(result["slices"]["long"]["n"],2)
            self.assertEqual(result["slices"]["common_clean"]["n"],1)
            self.assertNotIn("same_words",result["slices"])
            self.assertEqual(s["base"]["move"]["count"],1)
            self.assertEqual(s["mixed"]["move"]["count"],2)
            self.assertEqual(s["base"]["target_move"]["count"],2)
            self.assertEqual(s["base"]["hit_both"]["count"],2)
            self.assertEqual(s["base"]["all_four"]["count"],0)
            self.assertEqual(s["mixed"]["all_four"]["count"],1)
            self.assertEqual(s["base"]["extra"]["count"],1)
            self.assertEqual(s["base"]["both"]["count"],1)
            self.assertEqual(s["base"]["exact"]["count"],3)
            self.assertEqual(s["base"]["exact"]["total"],4)
            self.assertEqual(s["base"]["unrelated"]["count"],1)
            self.assertEqual(s["base"]["other_target"]["count"],0)
            self.assertEqual(s["base"]["risk_top"]["count"],0)
            self.assertEqual(s["base"]["risk_move"]["count"],2)
            self.assertEqual(s["base"]["own_rise"]["count"],2)
            self.assertEqual(s["base"]["gate_both"]["count"],2)
            self.assertEqual(s["delta"]["move"]["interval95"],[.5,.5])
            self.assertAlmostEqual(s["base"]["coverage"]["value"],(2/6+2/4)/2)
            self.assertEqual(result,rn.read(root/"analysis/metrics.json"))
            self.assertEqual(rn.markdown(result),(root/"analysis/report.md").read_text())
            with (root/"analysis/cases.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),4)
            self.assertEqual(rows[0]["blocks_1"],"0 1")
            self.assertEqual(rows[0]["move"],"0")
            self.assertEqual(rows[0]["target_move"],"1")

    def test_positions_exclude_internal_and_separator_whitespace(self):
        c=dict(response="A B.\tCD! E",units=[[0,4],[5,8],[9,10]])
        p=dict(labels=[dict(start=1,end=2),dict(start=4,end=6)],
               p=[.1,.9,.1,.1,.8,.2,.2,.2,.9,.3])
        self.assertEqual(rn.blocks(c,p),({1},[.1,.2,.3],[0,1,0],[3,3,1]))

    def test_ties_misses_and_closed_gate(self):
        c=dict(response="AB CD EF",id="case",dataset="cuad",units=[[0,2],[3,5],[6,8]],
               target=[0,2],same_words=[True]*4)
        src={f"case:{v}":dict(labels=[],p=[.1]*8,topk=.1,g=.1,context_tokens=23)
             for v in range(4)}
        src["case:1"].update(g=.8,topk=.8,labels=[dict(start=6,end=8)],p=[.8]*8)
        row,m=rn.score(c,"base",src)
        self.assertEqual(m["wrong"],[True,False])
        self.assertEqual(m["empty"],[False,True])
        self.assertEqual(m["miss"],[True,True])
        self.assertEqual(m["other_target"],[True,False])
        self.assertEqual(row["move"],0)
        self.assertEqual(row["risk_move"],0)
        self.assertEqual(row["risk_top"],0)
        self.assertEqual(row["own_rise"],0)
        self.assertEqual(row["gate_both"],0)

    def test_bootstrap_preserves_sizes_and_pairing(self):
        w=rn.weights(["a","b","a","b","a"],500,13)
        self.assertTrue(np.all(w[:,[0,2,4]].sum(axis=1)==3))
        self.assertTrue(np.all(w[:,[1,3]].sum(axis=1)==2))
        self.assertGreater(w[:,0].std(),0)
        x=np.array([[[1],[1]],[[0],[0]],[[1],[1]]],dtype=bool)
        r=rn.summarize({"move":x},["a"]*3,500,13)
        self.assertEqual(r["delta"]["move"]["interval95"],[0,0])
        self.assertEqual(r["overlap"]["move"],dict(both=2,base_only=0,mixed_only=0,neither=1))

    def test_incomplete_or_corrupt_run(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            args=setup_run(root)
            path=root/"mixed/predictions.jsonl"
            lines=path.read_text().splitlines()
            path.write_text("\n".join(lines[1:]))
            with self.assertRaisesRegex(ValueError,"checksum"):
                rn.run(**args)
            status=rn.read(root/"status.json")
            status["completed"]["mixed"]["sha256"]=rn.sha(path)
            (root/"status.json").write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError,"missing"):
                rn.run(**args)
            args["cases"].write_text(args["cases"].read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"different"):
                rn.run(**args)


if __name__=="__main__":
    unittest.main()
