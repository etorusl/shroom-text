"""CPU checks for RAGTruth Transformer -> mixed Transformer full transfer."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import train_fresh_mix as train, train_rag_mix as mix
from shroom import fresh_locator as fresh
from shroom.encoder_locator import build_head
from shroom.locator import Locator
from shroom.span_types import classifier
from shroom.train import Recipe
from tests.test_train_rag_mix import examples


class TinyBackbone:
    device = torch.device("cpu")

    def __init__(self):
        self.x = torch.nn.Parameter(torch.randn(3, 4, 8))

    def mode(self, training):
        self.x.requires_grad_(training)

    def weights(self):
        return {"lora": self.x}

    @torch.no_grad()
    def restore(self, state):
        self.x.copy_(state["lora"])


def tiny_model(device, stream=False):
    return TinyBackbone(), build_head(Locator(8, 4, fresh.DIM, 2))


class FullTransferTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(2)
        torch.manual_seed(13)
        self.enterContext(patch.object(fresh, "DIM", 32))
        self.enterContext(patch.object(fresh, "build_transformer", tiny_model))
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.temp/"best.pt"
        bb, head = tiny_model("cpu")
        self.parent = dict(
            architecture=fresh.ARCHITECTURE, epoch=3, thresholds=mix.THRESHOLDS,
            recipe=dict(asdict(Recipe(task="rag", revision=fresh.REVISION, dim=fresh.DIM)),
                        architecture=fresh.ARCHITECTURE),
            locator=head.state_dict(), lora=bb.weights(), classifier=classifier(8,2).state_dict(),
            type_report={"train_spans":42, "validation_spans":7})
        train.save(self.path, self.parent)

    def test_strict_reload_and_complete_transfer(self):
        bb, head = fresh.init_transformer(self.path, "cpu")
        self.assertFalse(head.training)
        self.assertFalse(bb.x.requires_grad)
        self.assertFalse(hasattr(head,"gru"))
        initial = train.initialization(bb, head, self.parent)
        self.assertEqual(set(initial), {"lora","locator","encoder","shared","types","type_mlp"})
        self.assertEqual(initial["encoder"], train.fingerprint(head.encoder.state_dict()))
        self.assertEqual(initial["type_mlp"], train.fingerprint(self.parent["classifier"]))
        self.assertEqual(initial["locator"], train.fingerprint(self.parent["locator"]))
        self.assertEqual(initial["lora"], train.fingerprint(self.parent["lora"]))
        self.assertEqual(set(train.code_hashes())-set(train.encoder_hashes()),
                         {"shroom/fresh_locator.py", "scripts/train_fresh_mix.py"})
        with torch.no_grad():
            head.encoder.qkv.weight[0,0].add_(1)
        with self.assertRaisesRegex(ValueError, "entire RAGTruth"):
            train.initialization(bb, head, self.parent)

    def test_rejects_gru_incompatible_classifier_and_missing_weights(self):
        for invalid in (
            dict(self.parent, architecture="bigru"),
            dict(self.parent, locator=Locator(8,4,32,2).state_dict()),
            dict(self.parent, recipe=dict(self.parent["recipe"], revision="wrong")),
            dict(self.parent, classifier=classifier(8, 1).state_dict()),
            dict(self.parent, classifier=None),
        ):
            with self.assertRaises(ValueError):
                fresh.validate_transformer(invalid)
        del self.parent["locator"]["encoder.qkv.bias"]
        train.save(self.path, self.parent)
        with self.assertRaisesRegex(RuntimeError, "encoder.qkv.bias"):
            fresh.init_transformer(self.path, "cpu")

    @patch.object(mix, "features", side_effect=lambda bb,x,s:bb.x)
    def test_mixed_gradient_update_types_and_reload(self, _):
        bb, head = fresh.init_transformer(self.path, "cpu")
        initial = train.initialization(bb, head, self.parent)
        bb.mode(training=True)
        head.train()
        group = [dict(r,offset=0) for r in mix.tiny(examples("train"))[:2]]
        opt = torch.optim.AdamW([{"params":[p for p in head.parameters() if p.requires_grad],
                                  "lr":mix.LR_HEAD},{"params":[bb.x],"lr":mix.LR_LORA}])
        mix.backward_group(bb,head,np.arange(12),group)
        norms = train.gradient_norms(bb,head)
        for group in ("encoder","mix","gate","lora","bio"):
            self.assertGreater(norms[group],0)
        opt.step()
        updated = dict(self.parent, locator=head.state_dict(), lora=bb.weights())
        trained = self.temp/"updated.pt"
        train.save(trained,updated)
        restored_bb, restored_head = fresh.init_transformer(trained,"cpu")
        train.reload_best(restored_bb,restored_head,train.load(trained),initial)
        result = train.initialization(restored_bb,restored_head,updated)
        for key in ("lora","locator","shared","encoder"):
            self.assertNotEqual(initial[key],result[key])
        for key in ("types","type_mlp"):
            self.assertEqual(initial[key],result[key])
        self.assertEqual(initial["encoder"],train.initialization(
            *fresh.init_transformer(self.path,"cpu"),self.parent)["encoder"])


if __name__ == "__main__":
    unittest.main()
