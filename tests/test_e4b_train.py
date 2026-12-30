"""Paired CPU runs through real tiny Gemma layers, adapters and locator heads."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Gemma4Model

from scripts import e4b_train as train
from tests.test_e4b import config, processor


def tiny_model(model, variant, device):
    torch.manual_seed(train.SEED)
    bb = train.E4BBackbone(Gemma4Model(config()), processor(), taps=(4, 5, 6, 7), rank=2)
    head = train.Locator(bb.hidden, 4, dim=16, n_types=2)
    return bb, train.build_head(head) if variant == "encoder" else head


def qa_data(smoke):
    def split(name):
        return [dict(id=f"{name}-{i}", context="Rome is in Italy.", prompt="Where?",
                     response="In France.", meta=dict(source_id=f"{name}-{i}"),
                     labels=[] if label is None else [dict(start=3, end=9, label=label)])
                for i, label in enumerate((*train.RAG_CATS, None))]
    return split("train"), split("dev"), split("test")


def mix_data(path):
    sets = {}
    offset = 0
    for split in ("train", "dev"):
        rows = sets[split] = []
        for dataset in train.mixed.SOURCES:
            for y in (0, 1):
                rows.append(dict(id=f"{split}-{dataset}-{y}", dataset=dataset, response="one two",
                                 n=8, start=6, end=8, offset=offset, offsets=[[0, 3], [4, 7]],
                                 labels=[dict(start=0, end=3)] if y else [], units=[[0, 3], [4, 7]]))
                offset += 8
    return np.random.default_rng(42).integers(3, 120, size=offset, dtype=np.int32), sets


class E4BTraining(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/"ready.json").write_text("{}")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(2)
        for p in (patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-test"),
                  patch.object(torch.cuda, "device_count", return_value=1),
                  patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(uuid="test")),
                  patch.object(torch.cuda, "mem_get_info", return_value=(75*2**30, 80*2**30)),
                  patch.object(torch.cuda, "set_per_process_memory_fraction"),
                  patch.object(torch.cuda, "max_memory_reserved", return_value=0),
                  patch.object(torch.cuda, "get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8)),
                  patch.object(torch.cuda, "set_rng_state"),
                  patch.object(train, "init_model", tiny_model),
                  patch.object(train, "data_for_qa", qa_data),
                  patch.object(train, "read_data", mix_data)):
            p.start()
            self.addCleanup(p.stop)

    def stage(self, variant, stage, smoke=True):
        path = self.root/variant/stage
        parent = path.parent/"ragtruth"/"best.pt" if stage == "mixed" else None
        train.run(SimpleNamespace(data=self.root, model=self.root, run=path, variant=variant,
                                  parent=parent, stage=stage, smoke=smoke))
        proof = train.read(path/"complete.json")
        self.assertEqual(proof["best_sha256"], train.digest(path/"best.pt"))
        self.assertEqual(proof["status"], "complete")
        return proof

    def test_paired_qa_and_mixed_smokes(self):
        controls = {}
        for variant in ("gru", "encoder"):
            base = self.root/variant
            qa = self.stage(variant, "ragtruth")
            mixed = self.stage(variant, "mixed")
            initial = train.read(base/"ragtruth"/"initial.json")
            qa_weights = qa["transfer"]
            self.assertEqual(qa["best_epoch"], 2)
            self.assertEqual(qa_weights, train.read(base/"mixed"/"initial.json"))
            self.assertEqual(mixed["source"], qa["best_sha256"])
            self.assertEqual(mixed["type_mlp"], qa["type_mlp"])
            for key in ("block", "lora", "shared"):
                self.assertNotEqual(initial[key], qa_weights[key])
                self.assertNotEqual(qa_weights[key], mixed["transfer"][key])
            self.assertEqual(initial["types"], mixed["transfer"]["types"])
            self.assertTrue(all(v > 0 for v in train.read(base/"mixed"/"gradients.json").values()))
            controls[variant] = (initial, [r["order"] for r in train.read(base/"ragtruth"/"history.json")],
                                 mixed["order"], mixed["eval_steps"])
        gru, enc = controls.values()
        self.assertEqual(gru[1:], enc[1:])
        self.assertNotEqual(gru[0]["block"], enc[0]["block"])
        for key in ("shared", "lora", "types"):
            self.assertEqual(gru[0][key], enc[0][key])

        # A mismatched QA parent must fail before Mixed can use its weights.
        proof_path = self.root/"encoder"/"ragtruth"/"complete.json"
        proof = train.read(proof_path)
        proof["transfer"]["lora"] = "changed"
        train.write_json(proof_path, proof)
        with self.assertRaisesRegex(ValueError, "inherit"):
            self.stage("encoder", "mixed")

    def test_selection_and_resume(self):
        # Dev pre-cleanup IoU first peaks at epoch 2, post-cleanup at epoch 5.
        scores = [dict(iou=x) for x in (.1,.1, .7,.2, .7,.3, .5,.4, .4,.9)]
        with patch.object(train, "location_scores", side_effect=scores):
            qa = self.stage("gru", "ragtruth", smoke=False)
        self.assertEqual(qa["best_epoch"], 2)
        parent = train.load(self.root/"gru"/"ragtruth"/"best.pt")
        self.assertEqual(parent["metrics"]["tune"]["iou"], .7)
        self.assertEqual(parent["thresholds"], dict(g_thr=.5, tau=.5))

        def expanded(path):
            ids, sets = mix_data(path)
            sets["train"] = [dict(r, id=f"{r['id']}:{i}") for i in range(4) for r in sets["train"]]
            return ids, sets

        reports = [(dict(macro_localization_f1=s), []) for s in (.1, .8, .3)]
        with patch.object(train, "read_data", expanded), patch.object(train, "validation", side_effect=reports):
            mixed = self.stage("gru", "mixed", smoke=False)
            self.assertEqual(mixed["best_step"], 2)
            self.assertEqual(mixed["eval_steps"], [1, 2, 3])
            self.assertEqual(mixed["best_dev_macro_f1"], .8)
            resumed = self.stage("gru", "mixed", smoke=False)
            self.assertEqual(resumed["best_sha256"], mixed["best_sha256"])
            self.assertEqual(resumed["transfer"], mixed["transfer"])

    def test_reject_unequal_paired_initial_weights(self):
        path = self.root/"gru"/"ragtruth"
        path.mkdir(parents=True)
        bb, head = tiny_model(None, "gru", None)
        initial = train.signatures(bb, head, "gru")
        train.write_json(path/"initial.json", dict(initial, shared="bad"))
        with self.assertRaisesRegex(ValueError, "Unequal shared"):
            self.stage("encoder", "ragtruth")

    def test_oom_replays_whole_group_with_identical_gradients(self):
        bb, head = tiny_model(None, "encoder", None)
        bb.mode(training=True)
        opt = train.optimizer(bb, head, .001, .0001)
        ids, sets = mix_data(None)
        group = sets["train"][:2]
        params = [p for pg in opt.param_groups for p in pg["params"]]
        rng = torch.get_rng_state()
        expected, retried = train.backward_safe(bb, head, ids, group, opt)
        self.assertFalse(retried)
        grads = [p.grad.clone() if p.grad is not None else None for p in params]
        torch.set_rng_state(rng)
        original = train.forward
        seen = []

        def fail_second(bb, head, ids, row):
            seen.append(row["id"])
            if len(seen) == 2:
                raise torch.cuda.OutOfMemoryError("synthetic")
            return original(bb, head, ids, row)

        with patch.object(train, "forward", fail_second), patch.object(torch.cuda, "empty_cache"):
            actual, retried = train.backward_safe(bb, head, ids, group, opt)
        self.assertTrue(retried)
        self.assertEqual(seen, [r["id"] for r in group]*2)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close([p.grad for p in params], grads)


if __name__ == "__main__":
    unittest.main()
