"""Small CPU equivalence and optimizer tests for the encoder-only substitution."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import train_encoder_mix as train, train_rag_mix as mix
from shroom.encoder_locator import CharacterEncoder, build_head
from shroom.locator import Locator
from tests.test_train_rag_mix import examples, Tiny


class TinyBackbone(Tiny):
    def restore(self, state):
        with torch.no_grad():
            self.x.copy_(state["lora"])


class EncoderTest(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(13)

    def test_only_gru_replaced_and_parameter_budget(self):
        old = Locator(8, 4, 768, 2).eval()
        head = build_head(old)
        self.assertFalse(head.training)
        self.assertFalse(any(isinstance(m, torch.nn.GRU) for m in head.modules()))
        self.assertEqual(sum(p.numel() for p in old.gru.parameters()), 2658816)
        self.assertEqual(sum(p.numel() for p in head.encoder.parameters()), 2661312)
        self.assertEqual(head.encoder.n_heads, 12)
        self.assertEqual(head.encoder.ff_dim, 192)
        for k, v in old.state_dict().items():
            if not k.startswith("gru."):
                self.assertTrue(torch.equal(v, head.state_dict()[k]))
                self.assertNotEqual(v.data_ptr(), head.state_dict()[k].data_ptr())
        self.assertFalse(any(p.requires_grad for p in head.types.parameters()))
        self.assertTrue(set(train.code_hashes()) >= {"shroom/encoder_locator.py", "scripts/train_encoder_mix.py"})
        data = train.ROOT/"output/analysis/rag-datasets/mix/config.json"
        cfg = json.loads(data.read_text())
        self.assertEqual(train.REFERENCE_TOKENS, cfg["tokens"])
        self.assertEqual(train.REFERENCE_ORDER, cfg["order"])

    def test_mask_and_bidirectionality(self):
        block = CharacterEncoder(32)
        h = torch.randn(5,32,requires_grad=True)
        valid = torch.tensor([True,False,True,True,False])
        result = block(h, valid)
        self.assertFalse(result[~valid].count_nonzero())
        # Hidden gaps must not contribute to any attention output.
        changed = h.detach().clone()
        changed[~valid] = 100
        torch.testing.assert_close(result, block(changed, valid))
        first = torch.autograd.grad(result[0].sum(), h, retain_graph=True)[0]
        last = torch.autograd.grad(result[3].sum(), h)[0]
        self.assertFalse(first[~valid].count_nonzero())
        self.assertGreater(first[3].norm(),0)
        self.assertGreater(last[0].norm(),0)
        # Uniform inputs still receive position information.
        constant = block(torch.zeros(5,32), valid)
        self.assertFalse(torch.allclose(constant[0],constant[3]))
        with self.assertRaises(ValueError):
            block(h, torch.zeros_like(valid))

    def test_single_residual_and_coordinate_mapping(self):
        old = Locator(8, 4, 32, 2)
        head = build_head(old)
        with torch.no_grad():
            for module in (head.encoder.out,head.encoder.ff[-1]):
                module.weight.zero_()
                module.bias.zero_()
            for p in old.gru.parameters():
                p.zero_()
        offsets = [(1,3),(4,7),(7,8)]
        x = torch.randn(3,4,8)
        out = head(x, offsets, 9)
        baseline = old(x, offsets, 9)
        self.assertEqual(out["valid"].tolist(), [False,True,True,False,True,True,True,True,False])
        for k in ("g","p","q","bio","valid"):
            torch.testing.assert_close(out[k],baseline[k])
        torch.testing.assert_close(out["types"][out["valid"]],baseline["types"][out["valid"]])
        self.assertTrue((out["bio"][~out["valid"]]==0).all())
        self.assertTrue((out["p"][~out["valid"]]==-1000).all())
        with self.assertRaises(ValueError):
            head(x[:2],offsets,9)

    @patch.object(mix,"features",side_effect=lambda bb,x,s:bb.x)
    def test_untyped_gradient_reload_and_frozen_mlp(self,_):
        bb = TinyBackbone()
        old = Locator(8,4,32,2)
        parent = dict(lora=bb.weights(), locator=old.state_dict(), classifier={"w": torch.randn(2,8)})
        head = build_head(old)
        initial = train.initialization(bb,head,parent)
        with self.assertRaises(ValueError):
            train.initialization(bb,head,{**parent,"locator":{**parent["locator"],"mix": torch.ones(4)}})
        group = [dict(r,offset=0) for r in mix.tiny(examples("train"))[:2]]
        opt = torch.optim.AdamW(list(head.parameters())+[bb.x])
        with patch.object(mix,"OFFLOAD_ABOVE",10):
            terms = mix.backward_group(bb,head,np.arange(12),group)
        self.assertTrue(all(np.isfinite(v) for v in terms.values()))
        norms = train.gradient_norms(bb,head)
        self.assertTrue(all(norms[k]>0 for k in ("encoder","mix","gate","lora","bio")))
        self.assertNotIn("gru",norms)
        opt.step()
        self.assertEqual(initial["types"],train.fingerprint(head.types.state_dict()))
        self.assertNotEqual(initial["encoder"],train.fingerprint(head.encoder.state_dict()))
        self.assertNotEqual(initial["lora"],train.fingerprint(bb.weights()))
        with tempfile.TemporaryDirectory() as d:
            chk = Path(d)/"best.pt"
            train.save(chk,dict(lora=bb.weights(),locator=head.state_dict(),classifier=parent["classifier"]))
            restored = build_head(old)
            other = TinyBackbone()
            train.reload_best(other,restored,train.load(chk),initial)
            self.assertEqual(train.fingerprint(restored.state_dict()),train.fingerprint(head.state_dict()))
            self.assertEqual(train.fingerprint(other.weights()),train.fingerprint(bb.weights()))
            with self.assertRaises(RuntimeError):
                train.reload_best(other,restored,parent,initial)


if __name__=="__main__":
    unittest.main()
