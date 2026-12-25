"""Small CPU equivalence checks for the streaming text path and window masks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from shroom.backbone import Backbone
from shroom.evaluation import locate
from shroom.locator import Locator
from tests.tiny import make_fixture
from scripts import guardian_gate as gate


class GateInferenceTest(unittest.TestCase):
    def test_group_matches_unmodified_forward(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        cpu = torch.device('cpu')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            make_fixture(path)
            taps = (0,1,2,3)
            bb = Backbone.load(str(path/'model'),cpu,taps=taps,rank=2)
            head = Locator(bb.hidden,len(taps),32,2).eval()
            lm = bb.model.language_model
            w = lm.config.sliding_window
            items = [dict(id=str(n), prompt='',context='This is a past turn. '*n,
                          response='There are two red dots.') for n in (1, w//12+1)]
            with torch.no_grad():
                for name,p in bb.weights().items():
                    if name.endswith('.up'):
                        p.uniform_(-.015,.015)
            expected = locate(bb,head,items,None)
            group = [(x,gate.prepare_one(bb,x)) for x in items]
            self.assertLess(group[0][1].inputs['input_ids'].shape[1], w)
            self.assertGreater(group[1][1].inputs['input_ids'].shape[1], w)
            with patch.object(gate,'TAPS',taps),patch.object(gate,'WINDOW',w):
                ALL_ATTENTION_FUNCTIONS.register('guardian_test_local',gate.make_attention(cpu))
                lm.config._attn_implementation='guardian_test_local'
                for stream in (False,True):
                    got = gate.run_group(bb,head,group,cpu,stream)
                    for x,y in zip(expected,got,strict=True):
                        self.assertEqual(x['id'],y['id'])
                        self.assertAlmostEqual(x['g'],y['g'],places=5)
                        self.assertFalse(y['truncated'])
            with self.assertRaises(AssertionError):
                gate.prepare_one(bb, dict(items[0],label=1))
