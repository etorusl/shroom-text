"""Tests for the frozen RAGognize transfer protocol."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.ragognize_eval import store_raw, load_raw, for_inference, untyped
from scripts.report_ragognize import (cluster_intervals, context_band, contrasts,
                                      scores, splits, stages)


def example(i, question, answerable, dirty, g, raw_bio=True):
    uid = f"answer-{i}"
    label = dict(start=1,end=4,text="cat",label=None)
    row = dict(id=uid, prompt=str(question), context=f"{question} {answerable}",
               response=" cat.", labels=[label] if dirty else [],
               meta=dict(user_prompt_index=question,model="A",answerable=answerable))
    raw = dict(id=uid, bio=[0,1,2,2,2] if raw_bio else [0]*5, g=g,
               types=[[.6,.4]]*5,p=[.875]*5)
    return row,raw


class TransferTests(unittest.TestCase):
    def setUp(self):
        pairs = [
            example(1,1,True,False,.25),
            example(2,1,False,True,.75),
            example(3,2,True,True,.5,False),
            example(4,2,False,False,.5),
        ]
        self.items,self.raw = map(list,zip(*pairs))
        self.rows = [untyped(r,y) for r,y in pairs]

    def test_blind_pack_and_id_check(self):
        for s in for_inference(self.items).decode().splitlines():
            self.assertEqual(set(json.loads(s)),{"id","response","prompt","context"})
        with tempfile.TemporaryDirectory() as d:
            fp=Path(d)/"scores.npz"
            store_raw(fp,self.raw)
            restored=list(load_raw(fp,self.items))
            self.assertEqual(self.rows,[untyped(i,r) for i,r in zip(self.items,restored)])
            with self.assertRaises(ValueError):
                list(load_raw(fp,self.items[::-1]))
            with self.assertRaises(ValueError):
                list(load_raw(fp,[dict(i,response="cat.") for i in self.items]))

    def test_gate_threshold_and_untyped_decoding(self):
        self.assertEqual([bool(x["labels"]) for x in self.rows],[False,True,False,True])
        self.assertEqual(self.rows[1]["labels"],[dict(start=1,end=4,prob=.875)])
        y=untyped(self.items[1],dict(self.raw[1],p=[.498]*5))
        self.assertFalse(y["labels"])
        result=scores(self.items,self.rows)
        self.assertAlmostEqual(result["gate"]["auroc"],.875)
        self.assertEqual(result["gate_only"]["tp"],2)
        self.assertEqual(result["response"]["tp"],1)
        self.assertEqual(result["char"]["tp"],3)
        self.assertEqual(result["response"]["f1"],.5)
        self.assertEqual(result["iou"],.5)

    def test_stages_and_pairs(self):
        before=[untyped(i,r,clean=False) for i,r in zip(self.items,self.raw)]
        ungated=[untyped(i,r,gated=False) for i,r in zip(self.items,self.raw)]
        result=stages(self.items,self.rows,before,ungated)
        self.assertEqual(result["before_cleanup"]["exact_span"]["tp"],0)
        self.assertEqual(result["positive_outcomes"],dict(overlap=1,no_surviving_candidate=1))
        pairs=contrasts(self.items,self.rows)
        self.assertEqual(pairs["n"],2)
        self.assertEqual(pairs["switch_with_overlap"],1)
        self.assertEqual(pairs["reversed"],1)
        self.assertEqual(pairs["gate_higher_on_dirty"],1)
        sub=pairs["by_dirty_answerability"]
        self.assertEqual(sub["unanswerable"]["correct_switch"],1)
        self.assertEqual(sub["answerable"]["reversed"],1)
        self.assertEqual(result["localization"]["by_gold_chars"]["1-20"],
                         dict(n=2,detected=1,overlapping=1,iou=.5))

    def test_bands_and_resampling(self):
        bands=[context_band(i) for i in [0,255,256,511,512,767,768,2048]]
        self.assertEqual(bands,["0-255"]*2+["256-511"]*2+["512-767"]*2+["768+"]*2)
        rows=splits(self.items,self.rows,["one","one","two","two"])
        self.assertEqual(rows["one"]["response"]["f1"],1)
        info=cluster_intervals(self.items,self.rows,100)
        self.assertEqual(info["n_groups"],2)
        self.assertEqual(info["estimates"]["gate_auroc"]["value"],.875)
        self.assertEqual(info["estimates"]["iou"]["value"],.5)
        self.assertEqual(info["estimates"]["char_f1"]["value"],.5)
        self.assertEqual(info["estimates"]["dirty_iou"]["value"],.5)
        self.assertEqual(info["estimates"]["delta_iou_vs_empty"]["value"],0.)

    def test_source_bootstrap_matches_response_and_char_metrics(self):
        rng=np.random.default_rng(42)
        ys=rng.integers(2,size=300)
        pairs=[example(i,i//5,True,bool(y),float(rng.choice([.1,.2,.6,.75])))
               for i,y in enumerate(ys)]
        items=[i for i,r in pairs]
        rows=[untyped(i,r) for i,r in pairs]
        a=cluster_intervals(items,rows,100)["estimates"]
        b=scores(items,rows)
        for k,v in [("gate_auroc",b["gate"]["auroc"]),("iou",b["iou"]),
                    ("response_f1",b["response"]["f1"]),("char_f1",b["char"]["f1"])]:
            self.assertAlmostEqual(a[k]["value"],v)
