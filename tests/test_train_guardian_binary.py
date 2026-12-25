"""Small regression checks for the binary trainer and OOM replay."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import train_guardian_binary as trainer


class BinaryTrainerTest(unittest.TestCase):
    def test_oom_replays_whole_batch(self):
        with torch.random.fork_rng(devices=[]):
            weight = torch.nn.Parameter(torch.tensor(1.))
            optimizer = torch.optim.AdamW([weight])
            calls = []
            def compute(bb, head, ids, group):
                self.assertIsNone(weight.grad)
                x = torch.rand(())
                calls.append(x)
                (weight*x).backward()
                if len(calls) == 1:
                    raise torch.cuda.OutOfMemoryError("synthetic")
                return float(x)
            bb = SimpleNamespace(device="cpu")
            with (patch.object(trainer, "backward_group", side_effect=compute),
                  patch.object(torch.cuda, "get_rng_state", return_value="rng"),
                  patch.object(torch.cuda, "set_rng_state") as reset,
                  patch.object(torch.cuda, "empty_cache")):
                loss, retry = trainer.safe_backward(bb, None, None, [0,1], optimizer)
                self.assertTrue(retry)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0], calls[1])
                self.assertEqual(loss, float(weight.grad))
                reset.assert_called_once_with("rng","cpu")
                self.assertEqual(weight.item(),1.)
    def test_long_smoke(self):
        rows = [dict(n=n, label=n%2) for n in range(1,21)]
        selected = trainer.tiny(rows)
        self.assertEqual(4, len(selected))
        self.assertEqual(20, selected[0]['n'])
        self.assertEqual({0,1}, {r["label"] for r in selected})
        self.assertEqual(4, len({r["n"] for r in selected}))
    def test_schedule(self):
        self.assertEqual(1., trainer.factor(1,2))
        self.assertEqual(.1, trainer.factor(2,2))
        self.assertEqual(1., trainer.factor(50,1000))
        self.assertLess(trainer.factor(1,1000), .1)
