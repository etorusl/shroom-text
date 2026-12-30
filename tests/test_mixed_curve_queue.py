"""Use the real three-process queue with a tiny stand-in for GPU training."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


TRAINER = r"""
import argparse, fcntl, json, os
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--smoke", action="store_true")
p.add_argument("--stop-after-first", action="store_true")
a = p.parse_args()
assert a.run.name == ("smoke" if a.smoke else "train")
for path in (a.run.parent / ".queue.lock", Path(".GPU-original.lock")):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("Lock missing")
a.run.mkdir(exist_ok=True)
name = ("smoke1" if a.stop_after_first else "smoke2") if a.smoke else "train"
print(name, os.getpid())
with open("calls", "a") as f:
    print(name, file=f)
if a.stop_after_first:
    (a.run/"last.pt").write_bytes(b"first")
    (a.run/"first.json").write_text(json.dumps(dict(step=1010,changed=True)))
elif a.smoke:
    assert (a.run/"last.pt").read_bytes() == b"first"
    (a.run/"complete.json").write_text(json.dumps(dict(smoke=True, resumed=not Path("bad").exists(),
        evaluations=1, changed=True, source_step=1009)))
else:
    assert (a.run.parent/"smoke/complete.json").exists()
    if Path("fail").exists():
        raise SystemExit(17)
    (a.run/"complete.json").write_text(json.dumps(dict(smoke=False, resumed=False, evaluations=12,
        step=4036, epoch=4, changed=True, source_step=1009)))
"""


class CurveQueueTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        for folder in ("scripts", "runs/rag-mix-01/train"):
            (self.root / folder).mkdir(parents=True)
        script = Path("scripts/mixed_curve_queue.py")
        shutil.copyfile(Path(__file__).resolve().parents[1] / script, self.root / script)
        (self.root / "scripts/train_mixed_curve.py").write_text(TRAINER)
        (self.root / "scripts/mixed_curve_metrics.py").touch()
        (self.root / "runs/rag-mix-01/train/complete.json").write_text('{"gpu":"GPU-original"}')
        smi = self.root / "nvidia-smi"
        smi.write_text('#!/bin/sh\n[ "$1" = -i ] && [ "$2" = 1 ] || exit 9\n'
                       'if [ -e wrong ]; then echo "GPU-other, 70000, 0"\n'
                       'elif [ -e busy ]; then echo "GPU-original, 70000, 16"\n'
                       'elif [ -e full ]; then echo "GPU-original, 61999, 0"\n'
                       'else echo "GPU-original, 62000, 15"; fi\n')
        smi.chmod(0o700)
        self.cmd = [sys.executable, "-B", str(script), "--run", "job", "--poll", ".02"]
        self.options = dict(cwd=self.root, env=dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-original",
                            PATH=str(self.root)+os.pathsep+os.environ["PATH"]))

    def queue(self, success=True):
        result = subprocess.run(self.cmd, **self.options, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode == 0, success, result.stdout+result.stderr)

    def status(self):
        return json.loads((self.root / "job/status.json").read_text())

    def calls(self):
        return (self.root / "calls").read_text().split()

    def wait_for(self, expected, **fields):
        until = time.monotonic()+5
        while time.monotonic() < until:
            if (self.root / "job/status.json").exists():
                state = self.status()
                if state["status"] == expected and fields.items() <= state.items():
                    return
            time.sleep(.025)
        self.fail(f"Did not reach {expected} {fields}")

    def test_wait_for_lock_and_both_limits_then_run_once(self):
        (self.root / "busy").touch()
        (self.root / "full").touch()
        with (self.root / ".GPU-original.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with subprocess.Popen(self.cmd, **self.options, stdout=subprocess.DEVNULL) as proc:
                try:
                    self.wait_for("waiting_lock")
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    self.wait_for("waiting_gpu", utilization=16)
                    self.queue(success=False)
                    (self.root / "busy").unlink()
                    self.wait_for("waiting_gpu", free_mib=61999)
                    self.assertFalse((self.root / "calls").exists())
                    (self.root / "full").unlink()
                    self.assertEqual(proc.wait(timeout=10), 0)
                finally:
                    if proc.poll() is None:
                        proc.kill()
        self.queue()
        self.assertEqual(self.calls(), ["smoke1", "smoke2", "train"])
        state = self.status()
        self.assertEqual(state["status"], "complete")
        prior = state["started"]
        for name, job in state["jobs"].items():
            self.assertLessEqual(prior, job["started"])
            prior = job["finished"]
            self.assertIn(f"{name} {job['pid']}", (self.root / "job" / job["log"]).read_text())
        (self.root / "job/train/complete.json").write_text("{}")
        self.queue(success=False)

    def test_bad_resume_and_failed_trainer_require_explicit_relaunch(self):
        (self.root / "bad").touch()
        self.queue(success=False)
        self.assertEqual(self.calls(), ["smoke1", "smoke2"])
        self.assertEqual(self.status()["jobs"]["train"]["status"], "pending")
        (self.root / "bad").unlink()
        (self.root / "fail").touch()
        self.queue(success=False)
        self.assertEqual(self.calls(), ["smoke1", "smoke2", "smoke2", "train"])
        self.assertEqual(self.status()["jobs"]["train"]["returncode"], 17)
        (self.root / "fail").unlink()
        self.queue()
        self.assertEqual(self.calls(), ["smoke1", "smoke2", "smoke2", "train", "train"])
        (self.root / "scripts/mixed_curve_metrics.py").write_text("changed")
        self.queue(success=False)

    def test_mask_and_index_must_both_match(self):
        self.options["env"]["CUDA_VISIBLE_DEVICES"] = "GPU-other"
        self.queue(success=False)
        self.options["env"]["CUDA_VISIBLE_DEVICES"] = "GPU-original"
        (self.root / "wrong").touch()
        self.queue(success=False)
        self.assertFalse((self.root / "calls").exists())
