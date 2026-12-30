"""Verify continuation steps, partial evaluation recovery and the original dev score."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import train_mixed_curve as curve


def data(n):
    rows = []
    for i in range(n):
        name = curve.mix.SOURCES[i%5]
        rows.append(dict(id=str(i),n=i+1,dataset=name,response="Yes. Nope",labels=(
            [dict(start=5,end=9,label=None)] if i%2 else []),
            units=[[0,4],[5,9]] if name in curve.mix.SENTENCES else []))
    return rows


def perfect(_bb, _head, _ids, r):
    positive = bool(r["labels"])
    return dict(id=r["id"],g=.5 if positive else .1,topk=.5,raw_bio=positive,
                bio_spans=[dict(start=5,end=9)] if positive else [])


class TrainCurve(unittest.TestCase):
    def test_published_launch(self):
        source = curve.ROOT/"output/analysis/rag-datasets"
        proof = curve.read(source/"mixed-curve/launch.json")
        prev = curve.read(source/"mix/complete.json")
        smoke, train = proof["smoke"],proof["train"]
        self.assertEqual(prev["best_sha256"],train["config"]["mixed_sha256"])
        self.assertEqual(prev["tokens"],train["config"]["tokens"])
        self.assertEqual(prev["thresholds"],train["config"]["thresholds"])
        self.assertEqual(train["config"]["evaluation_steps"],list(curve.schedule(False)))
        self.assertEqual(smoke["first"]["longest"],prev["longest_train"])
        self.assertEqual(smoke["parity"]["verified"],10)
        self.assertEqual(smoke["resume"]["step"],smoke["first"]["step"])
        self.assertTrue(smoke["completed"]["resumed"])
        self.assertTrue(smoke["completed"]["smoke"])
        self.assertFalse(train["config"]["smoke"])
        self.assertEqual(train["first"]["step"],prev["steps"]+1)
        self.assertEqual(train["first"]["rates"],list(curve.RATES))
        self.assertGreaterEqual(train["progress"]["step"],train["first"]["step"])
        for key in ("lora","locator"):
            self.assertNotEqual(smoke["first"][key],train["first"][key])
        for key in ("smoke1","smoke2"):
            self.assertEqual(proof["queue"]["jobs"][key]["returncode"],0)

    def test_schedule(self):
        plan = curve.schedule(False)
        self.assertEqual(len(plan),12)
        self.assertEqual(max(plan),4036)
        self.assertEqual({k:v for k,v in plan.items() if v[0]==2},
                         {1262:(2,1),1514:(2,2),1766:(2,3),2018:(2,4)})
        self.assertEqual(curve.schedule(True),{1011:(2,1)})
        original = [{"id":str(k)} for k in range(16141)]
        orders = set()
        for e in range(2,5):
            ordered = curve.order(original,e)
            self.assertEqual(ordered,curve.order(original,e))
            orders.add(curve.keyhash(ordered))
            groups = [ordered[i:i+curve.ACCUM] for i in range(0,len(ordered),curve.ACCUM)]
            self.assertEqual(len(groups),1009)
            self.assertEqual(len(groups[-1]),13)
            self.assertEqual({r["id"] for g in groups for r in g},{r["id"] for r in original})
        self.assertEqual(len(orders),3)

    def test_long_smoke(self):
        train,dev = data(50),data(25)
        train[-1]["n"]=81892
        t,d = curve.smoke_rows(train,dev)
        self.assertEqual(len({r["id"] for r in t}),18)
        self.assertIn(train[-1],t[:16])
        self.assertIn(dev[-1],d)

    def test_optimizer_must_continue(self):
        opt = dict(param_groups=[dict(lr=lr,params=list(range(i*104,i*104+104)))
                                 for i,lr in enumerate(curve.RATES)],
                   state={i:dict(step=torch.tensor(1009.)) for i in range(208)})
        curve.check_optim(opt,1009)
        with self.assertRaises(ValueError):
            curve.check_optim(opt,1010)
        opt["param_groups"][0]["lr"]=.0001
        with self.assertRaises(ValueError):
            curve.check_optim(opt,1009)

    @patch.object(curve,"progress")
    def test_interrupted_eval(self,_):
        def interrupt(bb,head,ids,r):
            if r["id"]=="129":
                raise RuntimeError("interruption")
            return perfect(bb,head,ids,r)

        with tempfile.TemporaryDirectory() as work:
            rows = data(131)
            args = (Path(work),"dev",rows,1262)
            with patch.object(curve,"predict",side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError,"interruption"):
                    curve.score_split(*args,"a",None,None,None)
            with patch.object(curve,"predict",side_effect=perfect) as calls:
                with self.assertRaisesRegex(ValueError,"Cached"):
                    curve.score_split(*args,"b",None,None,None)
                scores,preds=curve.score_split(*args,"a",None,None,None)
                self.assertEqual(calls.call_count,3)
                original,final=curve.dev_scores(rows,preds,scores)
                self.assertEqual(original["macro_localization_f1"],1.)
                self.assertEqual(scores["micro"]["response"]["f1"],1.)
                self.assertEqual(len(final),131)
                scores["datasets"]["cuad"]["response"]["tp"]+=1
                with self.assertRaisesRegex(ValueError,"mismatch"):
                    curve.dev_scores(rows,preds,scores)

    @patch.object(curve,"progress")
    @patch.object(curve,"predict",side_effect=perfect)
    def test_snapshot_and_selection(self,*_):
        class BB:
            def mode(self,training):
                if training:
                    raise RuntimeError("Not in eval mode")
            def weights(self):
                return {"a":torch.ones(1)}
        with tempfile.TemporaryDirectory() as work:
            run=Path(work)
            state=dict(step=1011,history=[],best_score=-1,epoch_count=18,totals={"total":1.8})
            parent=dict(classifier={"a":torch.zeros(1)},recipe={},type_report={})
            curve.evaluate(run,dict(smoke=True,tokens="t"),parent,BB(),torch.nn.Linear(2,1),
                           None,dict(train=data(18),dev=data(10)),state)
            self.assertEqual(state["best_step"],1011)
            best=curve.load(run/"best.pt")
            self.assertEqual(best["metrics"],curve.read(run/"curve.json")[0])
            self.assertEqual(best["metrics"]["curve"]["train"]["micro"]["n"],18)
            self.assertEqual(best["metrics"]["curve"]["dev"]["micro"]["n"],10)
            self.assertEqual(curve.read(run/"best_dev.json")["step"],1011)
