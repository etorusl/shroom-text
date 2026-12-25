"""Parity of the transfer inference path and guards for the smoke queue."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import guardian_gate
from scripts.rag_transfer_queue import (GATES, blind, inputs, predict, select_smoke, check_smoke,
                                        write, ORDER, digest)
from shroom import evaluation
from shroom.backbone import Backbone, prepare
from shroom.guardian_binary import configure_attention
from shroom.locator import Locator
from shroom.span_types import classifier
from tests.tiny import make_fixture


class RagTransferTest(unittest.TestCase):
    def test_long_inference_matches_original(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
            root = Path(temp)
            make_fixture(root)
            torch.manual_seed(13)
            bb = Backbone.load(str(root/"model"),torch.device("cpu"),taps=(0,1,2,3),rank=2)
            loc = Locator(bb.hidden,4,32,2).eval()
            mlp = classifier(bb.hidden,2).eval()
            with torch.no_grad():
                for name,p in bb.weights().items():
                    if name.endswith(".up"):
                        p.uniform_(-.01,.01)
                loc.gate.bias.fill_(5)
                loc.p.bias.fill_(5)
                loc.bio.bias.copy_(torch.tensor([-5.,-5.,5.]))
            w = bb.model.language_model.config.sliding_window
            x = dict(id="test",prompt="what?",context="Example sentence. "*(w//10),response="A red dot.")
            a=prepare(bb.processor,x,None,False,False)
            n=a.inputs["input_ids"].shape[1]
            self.assertGreater(n,w)
            lengths=[x["id"],n,n-10,a.review.start,a.review.stop]
            raw=evaluation.locate(bb,loc,[x],None)
            rows=evaluation.predictions([x],raw,**GATES)
            evaluation.relabel(bb,mlp,[x],None,rows,single=False,no_image=False)
            self.assertTrue(rows[0]["labels"])
            with patch.object(guardian_gate,"WINDOW",w):
                configure_attention(bb)
                pred=predict(bb,loc,mlp,x,lengths,check_type=True)
                self.assertAlmostEqual(pred["g"],raw[0]["g"],places=5)
                for left,right in zip(pred["labels"],rows[0]["labels"],strict=True):
                    for key in ("start","end","label"):
                        self.assertEqual(left[key],right[key])
                self.assertTrue(all(m.enabled for m in bb.adapters.values()))
                with self.assertRaises(ValueError):
                    predict(bb,loc,mlp,dict(x,labels=[]),lengths)
                with self.assertRaises(ValueError):
                    predict(bb,loc,mlp,x,["test",n-1,n-10,a.review.start,a.review.stop])

    def test_select_longest_both_labels_and_no_gold(self):
        rows = [dict(id=str(n),prompt="q",context="c",response="r",meta=dict(gold=n%2),
                     labels=[]) for n in range(10)]
        lens = {r["id"]:[r["id"],int(r["id"])+1] for r in rows}
        keep = select_smoke(rows,lens)
        self.assertEqual([x["id"] for x in keep],["9","0","1"])
        self.assertEqual(set(blind(rows[0])),{"id","prompt","context","response"})

    def test_proof_rejects_shortened_or_different_smoke(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            spec={"version":1}
            state=dict(status="complete",spec=spec,smoke=True,completed={})
            sets={}
            for name in ORDER:
                d=out/name
                d.mkdir()
                sets[name]=([{"id":"ab"}],{"ab":["ab",58060]})
                for f in ("predictions.jsonl","metrics.json"):
                    (d/f).write_text("{}")
                state["completed"][name]=dict(n=3,smoke=True,positive=1,longest=58060,
                    sha256=digest(d/"predictions.jsonl"),metrics_sha256=digest(d/"metrics.json"))
            write(out/"status.json",state)
            check_smoke(out,spec,sets)
            with self.assertRaises(ValueError):
                check_smoke(out,{"version":2},sets)
            state["completed"]["cuad"]["longest"]=1024
            write(out/"status.json",state)
            with self.assertRaises(ValueError):
                check_smoke(out,spec,sets)
