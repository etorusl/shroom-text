"""Exercise E4B selection, untruncated transfer inputs, scoring and queue proofs on CPU."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts import e4b_eval as ev
from shroom import e4b
from shroom.backbone import Prepared


def example(name, i, gold, n):
    return dict(id=f"{name}:{i}", prompt="question", context="a"*n, response="one two",
                labels=[dict(start=0, end=3)] if gold else [],
                meta=dict(gold=gold, units=[[0, 3], [4, 7]]))


def prepared(n):
    ids = torch.arange(n).unsqueeze(0)
    return Prepared(dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                         mm_token_type_ids=torch.zeros_like(ids)),
                    slice(n-2, n), [(0, 3), (4, 7)])


def outputs():
    return dict(g=torch.tensor(3.), p=torch.full((7,), 2.), types=torch.zeros(7, 2),
                bio=torch.eye(3)[[1, 2, 2, 0, 0, 0, 0]])


class TestE4BEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(variant="gru", model=self.root/"model", data=self.root,
                                    smoke=True, parent=self.root/"best.pt", run=self.root/"eval")
        self.args.parent.write_bytes(b"selected")
        ready = self.root/"ready.json"
        ready.write_text("{}")
        self.state = dict(model=e4b.MODEL, revision=e4b.REVISION, stage="mixed", smoke=True,
                          variant="gru", step=42, data_hash=ev.digest(ready),
                          thresholds=dict(g_thr=.5, tau=.5))
        lm = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))
        self.bb = SimpleNamespace(device=torch.device("cpu"), mode=Mock(),
                                  model=SimpleNamespace(language_model=lm),
                                  processor=SimpleNamespace(tokenizer=SimpleNamespace(is_fast=True)))
        self.head = Mock(return_value=outputs())
        self.train = SimpleNamespace(init_model=Mock(return_value=(self.bb, self.head)),
                                     load=Mock(return_value=self.state), restore=Mock())
        self.sources = self.root/"data/transfer01"
        self.sources.mkdir(parents=True)
        tests = {}
        for name in ev.TESTS:
            path = self.sources/(name+".jsonl")
            rows = [example(name, i, y, n) for i, (y, n) in enumerate(
                ((0, 8), (1, 11), (0, 7), (1, 9), (0, 12)))]
            ev.write_jsonl(path, rows)
            tests[name] = len(rows), ev.digest(path)
        for p in (patch.dict(sys.modules, {"scripts.e4b_train": self.train}),
                  patch.object(ev, "ROOT", self.root), patch.object(ev, "TESTS", tests)):
            p.start()
            self.addCleanup(p.stop)

    def test_selected_model(self):
        device = torch.device("cpu")
        loaded = ev.load_selected(self.args, device)
        self.assertEqual(loaded, (self.bb, self.head, ev.digest(self.args.parent), 42))
        self.train.restore.assert_called_once_with(self.bb, self.head, self.state)
        self.bb.mode.assert_called_once_with(training=False)
        self.head.eval.assert_called_once()
        for bad in (dict(stage="ragtruth"), dict(smoke=False), dict(variant="encoder"),
                    dict(step=0), dict(data_hash="wrong"), dict(thresholds=dict(g_thr=.7, tau=.5))):
            with self.subTest(bad=bad), patch.dict(self.state, bad), self.assertRaises(ValueError):
                ev.load_selected(self.args, device)

    def test_invalid_inputs(self):
        row = example("test", 0, 1, 12)
        for field in ("mm_token_type_ids", "attention_mask"):
            p = prepared(12)
            p.inputs[field][0, 3] ^= 1
            with patch.object(ev, "prepare", return_value=p), self.assertRaisesRegex(ValueError, "mask"):
                ev.tokenize(self.bb, row)
        for p in (prepared(12), prepared(33)):
            p.offsets[-1] = (5, 7)
            with patch.object(ev, "prepare", return_value=p), self.assertRaises(ValueError):
                ev.tokenize(self.bb, row)
        path = self.sources/"techqa.jsonl"
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "unexpected test data"):
            ev.cohort(self.bb, path, True)

    def test_complete_run(self):
        def fake_prepare(processor, row, images, single, no_image):
            self.assertIs(processor, self.bb.processor)
            self.assertEqual(set(row), {"id", "prompt", "context", "response"})
            self.assertEqual((images, single, no_image), (None, False, False))
            return prepared(len(row["context"]))

        with (patch.object(ev, "prepare", side_effect=fake_prepare),
              patch.object(e4b, "features", return_value=torch.zeros(2, 4, 8)) as features,
              patch.object(torch.cuda, "max_memory_reserved", return_value=2**30)):
            for smoke, variant in ((True, "gru"), (False, "encoder")):
                self.args.smoke, self.args.variant = smoke, variant
                self.args.run = self.root/variant/"eval"
                self.state.update(smoke=smoke, variant=variant)
                ev.evaluate(self.args, "GPU-test")
                out = self.args.run
                proof = json.loads((out/"complete.json").read_text())
                metrics = json.loads((out/"metrics.json").read_text())
                expected = 9 if smoke else 15
                self.assertEqual(features.call_count, expected)
                self.assertTrue(all(c.kwargs == {"checkpointing": False} for c in features.call_args_list))
                features.reset_mock()
                self.assertEqual(proof["n"], expected)
                self.assertEqual(proof["source"], ev.digest(self.args.parent))
                self.assertEqual(proof["metrics_sha256"], ev.digest(out/"metrics.json"))
                self.assertEqual(metrics["english"]["n"], expected)
                self.assertEqual(metrics["english"]["gate_auc"], .5)
                self.assertEqual(metrics["english"]["response"]["tp"], 3 if smoke else 6)
                self.assertEqual(metrics["english"]["localization"]["recall"], 1.)
                self.assertEqual(metrics["english"]["char"]["recall"], 1.)
                for name in ev.TESTS:
                    pred = ev.read_unique(out/(name+".jsonl"))
                    self.assertEqual(metrics[name]["n"], 3 if smoke else 5)
                    if smoke:
                        self.assertEqual([p["tokens"] for p in pred.values()], [12, 7, 9])
                    self.assertTrue(all(p["labels"] == [dict(start=0, end=3)] for p in pred.values()))

    def test_nonfinite_failure(self):
        self.head.return_value["bio"][0, 0] = float("nan")
        sample = prepared(10)
        inputs = sample.inputs["input_ids"], sample.review, sample.offsets
        with patch.object(e4b, "features"), self.assertRaisesRegex(ValueError, "nonfinite"):
            ev.predict(self.bb, self.head, "sample", "one two", inputs)


if __name__ == "__main__":
    unittest.main()
