"""A miniature multimodal training run. No external weights, datasets, or network."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from shroom.backbone import Backbone, prepare, prompt
from shroom.data import load_split
from shroom.evaluation import evaluate, image_control
from shroom.train import Recipe, fit, load, restore
from tests.tiny import make_fixture


class PipelineTest(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_fixture(self.root)
        self.data = self.root / "data"
        self.images = self.data / "images"
        self.train = load_split(self.data, "en", "train")
        self.tune = load_split(self.data, "en", "tune")
        self.cfg = Recipe(model=str(self.root / "model"), taps=(0, 1, 2, 3),
                          dim=32, rank=2, accum=2, lr_locator=0.005, lr_lora=0.001)
        self.device = torch.device("cpu")

    def test_alignment_and_gradients(self):
        cfg = self.cfg
        bb = Backbone.load(cfg.model, self.device, taps=cfg.taps, rank=cfg.rank)
        self.assertEqual(len(bb.adapters), 15)
        item = {**self.train[0], "response": "I see two red dots.\n"}
        answer = item["response"].rstrip()
        self.assertEqual(prompt("?", answer).count(answer), 2)
        self.assertEqual(prompt("?", answer, True).count(answer), 1)
        echo = prepare(bb.processor, item, self.images, False, False)
        single = prepare(bb.processor, item, self.images, True, False)
        self.assertEqual(echo.offsets, single.offsets)
        self.assertIn((5, 9), echo.offsets)
        self.assertGreater(echo.review.start, single.review.start)
        ids = echo.inputs["input_ids"][0]
        self.assertTrue(torch.equal(ids[echo.review], single.inputs["input_ids"][0, single.review]))
        bb.mode(training=False, enabled=False)
        frozen = bb.features(echo)
        bb.mode(training=True)
        result = bb.features(echo)
        self.assertTrue(torch.equal(frozen, result))
        result.square().mean().backward()
        self.assertGreater(sum(p.grad.abs().sum() for p in bb.weights().values()), 0)
        self.assertTrue(all(p.grad is None for p in bb.model.parameters() if not p.requires_grad))
        with torch.no_grad():
            for module in bb.adapters.values():
                module.up.normal_(0, 0.02)
        bb.mode(training=False)
        self.assertFalse(torch.allclose(bb.features(echo), frozen))
        bb.mode(training=False, enabled=False)
        self.assertTrue(torch.equal(frozen, bb.features(echo)))

    def test_pipeline(self):
        run = self.root / "run"
        inputs = (self.cfg, self.train, self.tune, self.images, run, self.device)
        fit(*inputs, epochs=1)
        warm = load(run / "last.pt")
        self.assertIsNotNone(warm["classifier"])
        self.assertTrue(all(torch.count_nonzero(v) == 0 for k,v in warm["lora"].items()
                            if k.endswith(".up")))
        fit(*inputs, epochs=5, resume=True)
        latest = load(run / "last.pt")
        self.assertEqual(latest["epoch"], 5)
        losses = [h["train_loss"]["total"] for h in latest["history"]]
        self.assertLess(min(losses[1:]), losses[0])
        self.assertTrue(any(torch.count_nonzero(v) for k,v in latest["lora"].items()
                            if k.endswith(".up")))
        best = load(run / "best.pt")
        self.assertNotIn("optimizer", best)
        self.assertEqual(best["metrics"]["tune"]["iou"], latest["best_iou"])
        self.assertGreater(best["metrics"]["tune"]["dirty_hits"], 0)
        bb, head, types = restore(best, self.device)
        for split, condition in [("tune","correct"), ("heldout","no_image"), ("test","shuffled")]:
            items = load_split(self.data, "en", split)
            out = self.root / split
            report = evaluate(bb, head, types, items, self.images,
                              best["thresholds"], out, condition=condition)
            self.assertEqual("final" in report, split != "test")
            rows = [json.loads(s) for s in (out / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in items])
            cases = [json.loads(s) for s in (out / "examples.jsonl").read_text().splitlines()]
            self.assertEqual(len(cases), len(items))
            for case, row in zip(cases, rows, strict=True):
                self.assertEqual("gold" in case, split != "test")
                self.assertEqual(case["image_name"] is None, condition == "no_image")
                self.assertEqual(len(case["predicted"]), len(row["labels"]))
                for span in case["predicted"] + case["bio_candidates"]:
                    self.assertEqual(span["text"], case["response"][span["start"]:span["end"]])
            if split == "tune":
                self.assertEqual(report["before_cleanup"]["iou"], latest["best_iou"])
                self.assertTrue(any(c["predicted"] for c in cases))
                self.assertTrue(all(m.enabled for m in bb.adapters.values()))
            if condition == "shuffled":
                shuffled = image_control(items, condition)
                self.assertTrue(all(a["image_name"] != b["image_name"] for a,b in zip(items,shuffled)))

    def test_exact_resume(self):
        args = (self.cfg, self.train, self.tune, self.images)
        run = self.root / "resumed"
        ref = self.root / "uninterrupted"
        fit(*args, run, self.device, epochs=2)
        fit(*args, run, self.device, epochs=3, resume=True)
        fit(*args, ref, self.device, epochs=3)
        a, b = [load(p / "last.pt") for p in (run, ref)]
        for key in ["locator", "lora", "classifier"]:
            for name in a[key]:
                torch.testing.assert_close(a[key][name], b[key][name], rtol=0, atol=0)

    def test_bad_subset(self):
        with self.assertRaisesRegex(ValueError, "no-types"):
            fit(self.cfg, self.train[:1], self.tune, self.images, self.root / "small",
                self.device, epochs=1)


def smoke():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PipelineTest)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    unittest.main()
