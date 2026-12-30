"""Check the frozen Mixed estimator independently of model weights."""
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/analysis/rag-datasets/train-dev"


@unittest.skipUnless(all(find_spec(p) for p in ("torch","transformers","numpy")), "model dependencies")
class GapEstimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import eval_train_dev_gap
        cls.gap=eval_train_dev_gap

    def test_stages_independent(self):
        r=dict(id="techqa:1",dataset="techqa",labels=[dict(start=0,end=4)],n=52,response="a bc next")
        p=dict(g=.50,topk=.50,bio_spans=[dict(start=3,end=7)])
        obs=self.gap.compact("dev",r,p,True)
        self.assertTrue(obs["hit"])
        self.assertTrue(self.gap.passed(obs))
        for key in ("g","topk"):
            self.assertFalse(self.gap.passed(dict(obs,**{key:.499})))
        miss=self.gap.compact("train",r,dict(p,bio_spans=[dict(start=5,end=9)]),True)
        self.assertTrue(self.gap.passed(miss))
        self.assertFalse(miss["hit"])
        whitespace=self.gap.compact("dev",r,dict(p,bio_spans=[dict(start=1,end=2)]),True)
        self.assertFalse(whitespace["hit"])
        with self.assertRaises(ValueError):
            self.gap.compact("dev",r,p,False)
        trimmed=self.gap.compact("train",r,dict(p,bio_spans=[]),True)
        self.assertTrue(trimmed["raw_bio"])
        self.assertFalse(trimmed["bio"])
        self.assertFalse(self.gap.passed(trimmed))

    def test_replay_and_selection(self):
        splits={"train":[],"dev":[]}
        cache={}
        for name in self.gap.d.mix.SOURCES:
            for split in splits:
                for i in range(5):
                    uid=f"{name}:{split}:{i}"
                    r=dict(id=uid,dataset=name,n=i+10,response="abcdef",
                           labels=[dict(start=1,end=3)] if i else [])
                    splits[split].append(r)
                    if split=="dev":
                        cache[uid]=dict(g=.6,topk=.4,bio_spans=[dict(start=0,end=4)] if i%2 else [])
        controls,saved,work=self.gap.plan(splits,cache)
        selected=[r["id"] for _,r in controls+work if r["labels"]]+[r["id"] for r in saved]
        self.assertEqual(len(selected),40)
        self.assertEqual(set(selected),{r["id"] for part in splits.values() for r in part if r["labels"]})
        self.assertEqual(len(controls),11)
        self.assertTrue(saved)
        self.assertTrue(all(x["split"]=="dev" and x["bio"] and not self.gap.passed(x) for x in saved))
        self.assertTrue(all(s=="train" or not cache[r["id"]]["bio_spans"] for s,r in work))
        self.assertEqual(self.gap.plan(splits,cache),(controls,saved,work))


@unittest.skipUnless((OUT/"metrics.json").exists(), "no saved diagnostics")
class ArchivedRecall(unittest.TestCase):
    def test_frozen_parity(self):
        read=lambda p: json.loads(p.read_text(encoding="utf-8"))
        diag=read(OUT/"metrics.json")
        proof=read(OUT/"complete.json")
        from scripts import report_train_dev_gap as report
        self.assertEqual((ROOT/"docs/rag-mix/TRAIN_DEV.md").read_text(encoding="utf-8"),
                         report.markdown(diag))
        self.assertTrue(diag["complete"])
        self.assertEqual(diag["checkpoint"],proof["spec"]["checkpoint"])
        self.assertEqual(diag["rows_sha256"],proof["sha256"])
        hist=read(ROOT/"output/analysis/rag-datasets/mix/history.json")[-1]
        self.assertEqual(proof["spec"]["step"],hist["step"])
        for name,x in hist["dev"]["datasets"].items():
            counts=diag["splits"]["dev"][name]["counts"]
            self.assertEqual(counts["final"],x["response"]["tp"])
            self.assertEqual(counts["gate"],x["gate"]["tp"])
        for split,n in (("train",4655),("dev",613)):
            item=diag["splits"][split]["micro"]
            self.assertEqual(item["n"],n)
            self.assertEqual(item["counts"]["final"],proof["tp_"+split])
            self.assertEqual(sum(item["misses"].values())+item["counts"]["final"],n)
            parts=diag["splits"][split]
            for entry in parts.values():
                if "misses" in entry:
                    self.assertEqual(sum(entry["blocked_by"].values()),entry["misses"]["blocked"])
            for field,value in parts["benchmark"]["counts"].items():
                self.assertEqual(value,sum(parts[name]["counts"][field] for name in report.BENCHMARK))
            self.assertEqual(parts["benchmark"]["n"],1312 if split=="train" else 305)
