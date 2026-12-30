"""Small CPU-only end-to-end runs, including the actual CLI and GPU lock."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import decoder_queue as q


CHILD = """
import fcntl, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import scripts.decoder_queue as q
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
with open(f".{gpu}.lock","a") as other:
    try:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("Missing GPU lock")
if "--run" in sys.argv:
    run = Path(sys.argv[sys.argv.index("--run")+1])
    stage, root = run.name, run.parent
    assert (stage == "encoder-smoke") == ("--smoke" in sys.argv)
else:
    stage = sys.argv[sys.argv.index("--stage")+1]
    root = Path(sys.argv[sys.argv.index("--root")+1])
    run = root/stage
run.mkdir(parents=True, exist_ok=True)
with (root/"invocations").open("a") as f:
    print(stage, file=f)
if stage == os.getenv("FAIL"):
    sys.exit(7)
def save(name, value):
    (run/(name+".json")).write_text(json.dumps(value))
if stage.startswith("encoder-"):
    smoke = stage == "encoder-smoke"
    spec = q.read(root/"status.json")["spec"]
    points = [7] if smoke else [253,505,757,1009]
    cfg = dict(architecture="transformer_encoder", smoke=smoke, gpu=gpu, tokens=spec["tokens"],
               source=spec["source"], order=q.ORDERS[smoke], code={k:spec["code"][k] for k in q.TRAIN_FILES},
               n=13 if smoke else 16141, n_dev=13 if smoke else 2129, epochs=1,
               accum=2 if smoke else 16, eval_steps=points, type_loss=False)
    save("config", cfg)
    save("gradients", {"norms":{"encoder":1.}})
    save("history", [dict(step=k,dev=dict(macro_localization_f1=0.4)) for k in points])
    initial = dict.fromkeys(("lora","locator","encoder","types","type_mlp","shared"), "0"*64)
    if os.getenv("BAD_INIT") and not smoke:
        initial["encoder"] = "1"*64
    save("initial", initial)
    (run/"best.pt").write_bytes(b"checkpoint")
    save("complete", dict(**cfg, encoder_updated=True, reload_verified=True, changed=True,
                         type_mlp_unchanged=True, steps=points[-1], best_step=points[0],
                         best_sha256=q.digest(run/"best.pt"), best_dev_macro_f1=0.4))
else:
    save("metrics", {"examples":2})
    models = {"smoke":["base","mixed","encoder"],"learned":["mixed"]}.get(stage,[stage])
    modes = {"smoke":q.FIXED+q.LEARNED,"learned":q.LEARNED,"encoder":["baseline"]}.get(stage,q.FIXED)
    save("complete", dict(stage=stage,status="complete",gpu=gpu,smoke=stage=="smoke",models=models,
                          modes=modes,metrics_sha256=q.digest(run/"metrics.json"),n=2))
"""


class TestQueue(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run_dir = self.root/"runs/test"
        for name in (*q.FILES, "data/mix-tokens01/ready.json", "runs/ragtruth-echo/best.pt"):
            path = self.root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        shutil.copyfile(q.__file__, self.root/"scripts/decoder_queue.py")
        for script in ("run_decoder", "train_encoder_mix"):
            (self.root/f"scripts/{script}.py").write_text(CHILD)
        probe = self.root/"nvidia-smi"
        probe.write_text('#!/bin/sh\necho "GPU-demo, 61440, 4"\n')
        probe.chmod(0o700)

    def launch(self, fail=False, **variables):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-demo", PYTHONPATH=str(self.root),
                   PATH=str(self.root)+os.pathsep+os.environ["PATH"], **variables)
        result = subprocess.run([sys.executable, "-B", "scripts/decoder_queue.py", "--root", "runs/test"],
                                env=env, cwd=self.root, timeout=15, text=True, capture_output=True)
        self.assertEqual(result.returncode != 0, fail, result.stderr)
        return json.loads((self.run_dir/"status.json").read_text())

    def calls(self):
        return (self.run_dir/"invocations").read_text().splitlines()

    def test_verified_restart_and_integrity(self):
        self.assertEqual(self.launch()["status"], "complete")
        self.assertEqual(self.calls(), list(q.STAGES))
        status = self.launch()
        self.assertTrue(all(j["reused"] for j in status["jobs"].values()))
        self.assertEqual(self.calls(), list(q.STAGES))
        (self.run_dir/"mixed/metrics.json").write_text("{}")
        self.assertEqual(self.launch(fail=True)["current"], "mixed")

    def test_smoke_failure_and_resume(self):
        state = self.launch(fail=True, FAIL="smoke")
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["jobs"]["mixed"]["status"], "pending")
        self.assertEqual(self.calls(), ["encoder-smoke","smoke"])
        self.assertEqual(self.launch()["status"], "complete")
        self.assertEqual(self.calls(), ["encoder-smoke", "smoke", *q.STAGES[1:]])

    def test_external_preflight_and_training_integrity(self):
        self.launch(fail=True, FAIL="smoke")
        (self.run_dir/"status.json").unlink()
        status = self.launch(fail=True, BAD_INIT="1")
        self.assertTrue(status["jobs"]["encoder-smoke"]["reused"])
        self.assertEqual(status["current"], "encoder-train")
        self.assertEqual(self.calls()[-1], "encoder-train")

    def test_wait_for_memory_and_utilization(self):
        with patch.object(q, "ROOT", self.root), patch.object(q, "probe") as probe, \
                patch.object(q.time, "sleep") as sleep, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-demo"):
            probe.side_effect = [(42000, 0), (65000, 100)] + [(65000, 0)]*len(q.STAGES)
            with (self.root/".GPU-demo.lock").open("a") as lock:
                q.fcntl.flock(lock, q.fcntl.LOCK_EX)
                q.run(self.run_dir, "GPU-demo", lock)
            self.assertEqual(sleep.call_count, 2)
