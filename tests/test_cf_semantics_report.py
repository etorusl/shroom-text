"""Small independent fixtures for the paired English semantic check."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import report_cf_semantics as cf


def case(name, kind):
    return dict(id=name, family=kind, source="synthetic", prompt=f"Who won {name}?",
                paraphrase=f"Who took first in {name}?", answers=["Ada","Ben"],
                contexts=["Ada beat Ben. May won.", "Ben beat Ada. May won.",
                          "May won. Ada beat Ben.", "May won. Ben beat Ada."])


def fixture(root):
    cases=[case("roles-01","roles"),case("numbers-01","numbers"),case(cf.DEMO,"demo")]
    data=root/"cases.json"
    data.write_text(json.dumps(cases))
    lengths={}
    for model in cf.MODELS:
        folder=root/model
        folder.mkdir()
        values=[]
        for i,c in enumerate(cases):
            for v,a in cf.CELLS:
                key=cf.uid(c,v,a)
                error=v%2!=a
                if i==2:  # Both are wrong on every demo cell. It must not affect results.
                    error=not error
                elif i==1 and model=="base":
                    error=False
                elif i==0 and model=="mixed" and (v,a)==(3,0):
                    error=False
                flag=error and not (i==1 and model=="mixed" and (v,a)==(4,1))
                p=dict(id=key,g=.5 if error else .02,topk=.6 if flag else .1,
                       tokens=25,context_tokens=12,truncated=False,
                       labels=[dict(start=0,end=3)] if flag else [])
                values.append(p)
                lengths[key]=[key,25,12,19,21]
        path=folder/"predictions.jsonl"
        path.write_text("".join(json.dumps(p)+"\n" for p in reversed(values)))
        info=dict(name="semantic",n=len(values),model=model,smoke=False,sha256=cf.sha(path),
                  plan_sha256=cf.sha(data),longest=25,tokens=25*len(values))
        (folder/"complete.json").write_text(json.dumps(info))
    (root/"lengths.json").write_text(json.dumps(lengths))
    return dict(cases=data,run=root,out=root/"report",full=False,draws=100)


class SemanticsTest(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.args=fixture(self.root)

    def test_paired_results_include_each_answer_and_exclude_demo(self):
        r=cf.run(**self.args)
        d=r["slices"]["all"]
        self.assertEqual((d["n"],len(r["demo"])),(2,2))
        self.assertEqual(d["final"]["base"]["pairs"]["count"],2)
        self.assertEqual(d["final"]["mixed"]["pairs"]["count"],4)
        self.assertEqual(d["final"]["delta"]["strict"]["value"],.5)
        self.assertEqual(d["final"]["delta"]["strict"]["interval95"],[.5,.5])
        self.assertEqual(d["final"]["overlap"]["pairs"],
                         dict(both=2,mixed_only=2,base_only=0,neither=0))
        self.assertEqual(d["final"]["mixed"]["strict_neutral"]["count"],1)
        self.assertEqual(d["final"]["mixed"]["strict_paraphrase"]["count"],1)
        self.assertEqual(d["gate"]["mixed"]["strict_paraphrase"]["count"],2)
        self.assertEqual(d["final"]["mixed"]["strict_all"]["count"],0)
        self.assertEqual(d["final"]["mixed"]["neutral_flips"]["value"],1/8)
        self.assertEqual(d["final"]["mixed"]["paraphrase_flips"]["value"],1/8)
        self.assertEqual(d["scores"]["base"]["tie"]["count"],2)
        self.assertEqual(d["scores"]["mixed"]["higher"]["value"],1)
        self.assertAlmostEqual(d["scores"]["mixed"]["gap"]["value"],.48)
        self.assertEqual(cf.markdown(r),(self.root/"report/report.md").read_text())
        with (self.root/"report/cases.csv").open() as f:
            data=list(csv.DictReader(f))
        self.assertEqual(len(data),6)
        self.assertFalse(any("Ada" in value or "Ben" in value for row in data for value in row.values()))

    def test_bad_manifest_or_content(self):
        with self.assertRaisesRegex(ValueError,"25 cases"):
            cf.run(**(self.args|dict(full=True)))
        f=self.root/"base/predictions.jsonl"
        f.write_text(f.read_text()+"\n")
        with self.assertRaisesRegex(ValueError,"checksum"):
            cf.run(**self.args)

    def test_preflight_consistency(self):
        f=self.root/"lengths.json"
        lengths=cf.read(f)
        lengths["numbers-01:1:1"][1]=22
        f.write_text(json.dumps(lengths))
        with self.assertRaisesRegex(ValueError,"preflight"):
            cf.run(**self.args)

    def test_truncated_or_duplicate_predictions(self):
        f=self.root/"mixed/predictions.jsonl"
        m=f.parent/"complete.json"
        rows=list(map(json.loads,f.read_text().splitlines()))
        for bad in (rows[0]|dict(truncated=True),rows[1],rows[0]|dict(g=3)):
            f.write_text("".join(json.dumps(p)+"\n" for p in [bad,*rows[1:]]))
            m.write_text(json.dumps(cf.read(m)|dict(sha256=cf.sha(f))))
            with self.assertRaises(ValueError):
                cf.run(**self.args)

    def test_cluster_sampling_preserves_strata_and_models(self):
        w=cf.paired_weights(np.array(["roles","roles","roles","links"]),1000,13)
        np.testing.assert_allclose(w[:,3],.25)
        np.testing.assert_allclose(w.sum(axis=1),1)
        x=np.tile(np.array([1.,0.,1.,0.])[:,None,None],(1,2,2))
        d=cf.summarize({"test":x},w)
        self.assertLess(d["base"]["test"]["interval95"][0],d["base"]["test"]["interval95"][1])
        self.assertEqual(d["delta"]["test"]["interval95"],[0.,0.])

    def test_correct_direction_and_independent_pair_failures(self):
        flags=np.array([[[0,1,1,0],[1,1,0,0]],[[1,1,1,1],[0,0,0,0]]],dtype=bool)
        x=cf.decision_measures(np.tile(flags,(1,1,3)))
        np.testing.assert_array_equal(x["pairs"].sum(axis=2),[[2,1],[0,0]])
        np.testing.assert_array_equal(x["reversed"].sum(axis=2),[[0,1],[0,0]])
        np.testing.assert_array_equal(x["always_flag"].sum(axis=2),[[0,0],[2,0]])
        np.testing.assert_array_equal(x["never_flag"].sum(axis=2),[[0,0],[0,2]])
