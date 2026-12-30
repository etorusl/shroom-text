"""Parity of the instrumented decoder with frozen inference on a tiny CPU model."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import eval_move as new, guardian_gate
from shroom.backbone import Backbone
from shroom.guardian_binary import configure_attention
from shroom.locator import Locator
from tests.tiny import make_fixture


class MoveInference(unittest.TestCase):
    def test_exact_parity_and_scores(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
            root=Path(temp)
            make_fixture(root)
            bb=Backbone.load(str(root/"model"),torch.device("cpu"), taps=(0,1,2,3), rank=2)
            loc=Locator(bb.hidden,4,32,2).eval()
            with torch.no_grad():
                loc.gate.bias.fill_(6)
                loc.p.bias.fill_(6)
                loc.bio.bias.copy_(torch.tensor([-5.,-5.,5.]))
            w=bb.model.language_model.config.sliding_window
            x=dict(id="move-01:1", prompt="Which colour?",context="Red dot. Blue line.",
                   response="The dot is red. The line is red.")
            with patch.object(guardian_gate,"WINDOW",w):
                configure_attention(bb)
                cache,lens=new.cf.preflight(bb,[x])
                args=(bb,loc,x,cache[x["id"]],lens[x["id"]])
                expected=new.ev.checked(*args)
                self.assertTrue(expected["labels"])
                actual=new.predict(*args)
                risk=actual.pop("p")
                self.assertEqual(len(risk),len(x["response"]))
                self.assertEqual(new.ev.topk_confidence(risk),actual["topk"])
                self.assertEqual(actual,expected)


if __name__=="__main__":
    unittest.main()
