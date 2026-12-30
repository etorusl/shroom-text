"""CPU checks for the hand-off after the first quarter of Mixed epoch 3."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import resume_mixed_migration as resume
from scripts import smoke_mixed_migration as smoke


class Migration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        saved = Path(__file__).resolve().parents[1]/"output/analysis/rag-datasets/mixed-curve"
        cls.proof = json.loads((saved/"resume-2271.json").read_text())
        cls.cfg = json.loads((saved/"launch.json").read_text())["train"]["config"]

    def test_published_snapshot(self):
        pause, test, job, progress = (self.proof[k] for k in ("pause","smoke","status","progress"))
        self.assertTrue(pause["stopped"] and pause["pending_eval"])
        self.assertEqual(pause["step"],job["start_step"])
        self.assertEqual(pause["checkpoints"]["last.pt"],job["start_sha256"])
        self.assertEqual(pause["checkpoints"]["best.pt"],resume.BEST_SHA)
        self.assertEqual(pause["checkpoints"]["curve.json"],resume.CURVE_SHA)
        self.assertNotEqual(job["spec"]["source_gpu"],job["spec"]["gpu"])
        self.assertEqual(job["spec"]["trainer"],self.cfg["code"]["train_mixed_curve.py"])
        self.assertEqual(progress["step"],smoke.STEP)
        self.assertEqual(progress["phase"],"dev_eval")
        self.assertGreater(progress["count"],0)
        self.assertGreater(progress["timestamp"],job["started"])
        with patch.object(resume.torch,"__version__",job["spec"]["torch"]):
            resume.check_smoke(test,job["spec"]["gpu"])
            for fields in ({"changed":False},{"step":2271},{"checkpoint_sha256":"bad"},
                           {"rng_restored":False},{"saved_weights":True},{"gpu":"wrong"}):
                with self.assertRaises(ValueError):
                    resume.check_smoke(dict(test,**fields),job["spec"]["gpu"])

    def test_real_order_if_present(self):
        path = Path(__file__).resolve().parents[1]/".scratch/mix01/train.jsonl"
        if not path.exists():
            self.skipTest("local Mixed split unavailable")
        with path.open() as f:
            rows = [dict(id=json.loads(line)["id"], n=1) for line in f]
        sets = dict(train=rows,dev=[None]*2129)
        state = dict(config=self.cfg,step=2271,epoch=3,epoch_count=4048,count=20189,
                     history=[dict(step=2018)],best_step=2018,processed=self.cfg["train_tokens"]+4048)
        group = smoke.next_group(state,sets)
        self.assertEqual(len(group),16)
        self.assertEqual(smoke.curve.keyhash(group),self.proof["smoke"]["group_sha256"])
        for updated in (dict(epoch_count=4049),dict(step=2272),dict(processed=0)):
            with self.assertRaises(ValueError):
                smoke.next_group(dict(state,**updated),sets)

    def test_device_check(self):
        with patch.object(resume.subprocess,"check_output",return_value="GPU-demo, NVIDIA H100, 81090, 0\n"):
            self.assertEqual(resume.check_device("GPU-demo"),(81090,0))
            with self.assertRaises(ValueError):
                resume.check_device("GPU-other")
