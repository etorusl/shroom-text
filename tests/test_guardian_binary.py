"""CPU regression tests for the answer-only binary Guardian classifier."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from scripts import guardian_gate
from shroom.backbone import Backbone, prepare
from shroom.guardian_binary import BinaryHead, configure_attention, features
from tests.tiny import make_fixture


class GuardianBinaryTest(unittest.TestCase):
    def test_pool_and_logit(self):
        head = BinaryHead(hidden=8, n_layers=2, dim=4).eval()
        x = torch.randn(5, 2, 8)
        self.assertEqual(head(x).shape, ())
        torch.testing.assert_close(head(x), head.classifier(x.mean((0, 1))).squeeze(-1))
        with torch.no_grad():
            head.mix.copy_(torch.tensor([1., 0.]))
        p = head.mix.softmax(0)
        pooled = (p[0] * x[:, 0] + p[1] * x[:, 1]).mean(0)
        torch.testing.assert_close(head(x), head.classifier(pooled).squeeze(-1))
        with self.assertRaises(ValueError):
            head(x[:0])
        with self.assertRaises(ValueError):
            head(x[:, :1])

    def test_frozen_prefix_and_checkpoint_gradients(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
            root = Path(temp)
            make_fixture(root)
            torch.manual_seed(24)
            bb = Backbone.load(str(root / "model"), torch.device("cpu"), taps=(1, 2, 3), rank=2)
            head = BinaryHead(bb.hidden, len(bb.taps), dim=16)
            w = bb.model.language_model.config.sliding_window
            row = dict(prompt="", context="Previous message. " * (w // 16 + 1),
                       response="There are two red dots.")
            encoded = prepare(bb.processor, row, None, False, False)
            ids = encoded.inputs["input_ids"]
            self.assertGreater(ids.shape[1], w)
            with torch.no_grad():
                # Exercise gradients of both low-rank factors as in a transferred run.
                for name, param in bb.weights().items():
                    if name.endswith(".up"):
                        param.uniform_(-.015, .015)
                expected = bb.features(encoded)
            with patch.object(guardian_gate, "WINDOW", w):
                configure_attention(bb)
                with torch.no_grad():
                    actual = features(bb, ids, encoded.review)
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
                with self.assertRaises(ValueError):
                    features(bb, ids, slice(5, 5))

                bb.mode(training=True)
                params = {**bb.weights(), **dict(head.named_parameters())}

                def train_step(use_checkpoint):
                    for param in params.values():
                        param.grad = None
                    torch.manual_seed(33)  # Match LoRA and classifier dropout masks.
                    hidden = features(bb, ids, encoded.review, checkpointing=use_checkpoint)
                    logit = head(hidden)
                    F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit)).backward()
                    grads = {}
                    for name, param in params.items():
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                        self.assertGreater(param.grad.norm().item(), 0, name)
                        grads[name] = param.grad.clone()
                    return logit.detach(), grads

                logit, grads = train_step(False)
                checked, checked_grads = train_step(True)
                torch.testing.assert_close(checked, logit)
                torch.testing.assert_close(checked_grads, grads)
                self.assertTrue(all(p.grad is None for p in bb.model.parameters()
                                    if not p.requires_grad))
