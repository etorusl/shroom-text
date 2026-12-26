"""Small CPU checks of shuffled inference without loading real checkpoint weights."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import eval_english_shuffle as runner, guardian_gate
from scripts.rag_transfer_queue import predict as reference
from shroom.backbone import Backbone
from shroom.guardian_binary import configure_attention
from shroom.locator import Locator
from shroom.span_types import classifier
from tests.tiny import make_fixture


class EvaluationTest(unittest.TestCase):
    def test_exact_context_change_and_decoder_parity(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
            root=Path(temp)
            make_fixture(root)
            bb=Backbone.load(str(root/"model"),torch.device("cpu"), taps=(0,1,2,3), rank=2)
            loc=Locator(bb.hidden,4,32,2).eval()
            mlp=classifier(bb.hidden,2).eval()
            with torch.no_grad():
                loc.gate.bias.fill_(6)
                loc.p.bias.fill_(6)
                loc.bio.bias.copy_(torch.tensor([-5.,-5.,5.]))
            w=bb.model.language_model.config.sliding_window
            rows=[dict(id="a",prompt="Which colour?",context="Red dot.",response="A red dot."),
                  dict(id="b",prompt="What size?",context="An example. "*(w//8),response="A small one.")]
            with patch.object(guardian_gate,"WINDOW",w):
                configure_attention(bb)
                lens={}
                for x in rows:
                    a=runner.prepare_one(bb, x)
                    lens[x["id"]]=[x["id"],a.inputs["input_ids"].shape[1],
                        len(bb.processor.tokenizer(x["context"],add_special_tokens=False)["input_ids"]),
                        a.review.start,a.review.stop]
                annotated=[dict(x,labels=[],meta={"gold":0}) for x in rows]
                cache,lengths=runner.preflight(bb,annotated,lens,[["a","b"],["b","a"]])
                for i,x in enumerate(rows):
                    key=x["id"]
                    expected=x|{"context":rows[1-i]["context"]}
                    direct=reference(bb,loc,mlp,expected,lengths[key])
                    self.assertTrue(direct["labels"])
                    actual=runner.checked(bb,loc,x,cache[key],lengths[key])
                    runner.validate(x,actual,lengths[key])
                    direct["labels"]=[dict(start=r["start"], end=r["end"]) for r in direct["labels"]]
                    self.assertEqual(actual,direct)
                    self.assertEqual(lengths[key][2],lens[rows[1-i]["id"]][2])
                with self.assertRaisesRegex(ValueError,"unchanged"):
                    runner.preflight(bb,rows,lens,[["a","a"],["b","b"]])
                with self.assertRaisesRegex(ValueError,"permutation"):
                    runner.preflight(bb,rows,lens,[["a","b"],["b","b"]])

    def test_invalid_cached_outputs(self):
        x=dict(id="id",response="The answer.")
        length=["id",50,20,45,48]
        pred=dict(id="id", g=.9, topk=.9, labels=[dict(start=0,end=3)],
                  tokens=50,context_tokens=20,truncated=False)
        runner.validate(x,pred,length)
        for changes in (dict(g=.1),dict(topk=.2),dict(g=float("nan")),dict(id="bad"),dict(tokens=40),
                        dict(context_tokens=2),dict(truncated=True),dict(labels=[dict(start=0,end=20)])):
            with self.assertRaises(ValueError):
                runner.validate(x,pred|changes,length)
