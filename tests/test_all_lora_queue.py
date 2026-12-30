"""Exercise the actual queue, subprocess boundaries, locking and failed resume on CPU."""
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
import argparse, fcntl, hashlib, json, os
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--smoke", action="store_true")
p.add_argument("--stop-after-first", action="store_true")
p.add_argument("--parent", type=Path)
a = p.parse_args()
qa = Path(__file__).name.endswith("_qa.py")
if qa:
    assert a.parent is None and not a.stop_after_first
    assert a.run.name == ("qa_smoke" if a.smoke else "qa")
else:
    assert a.run.name == ("smoke" if a.smoke else "train")
    assert a.parent == a.run.parent / ("qa_smoke" if a.smoke else "qa") / "best.pt"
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
if qa:
    name = a.run.name
print(name, os.getpid())
with open("calls", "a") as f:
    print(name, file=f)
if Path("fail-" + name).exists():
    raise SystemExit(17)
if a.stop_after_first:
    (a.run/"last.pt").write_bytes(b"first")
    (a.run/"first.json").write_text(json.dumps(dict(step=1, smoke=True, adapters=328, layers=48,
                                                    parity=not Path("bad-parity").exists())))
else:
    if qa:
        proof = dict(smoke=a.smoke, epochs=2 if a.smoke else 5, adapters=328, layers=48,
                     best_epoch=0 if Path("bad-epoch").exists() else 2)
    elif a.smoke:
        assert (a.run/"last.pt").read_bytes() == b"first"
        proof = dict(smoke=True, resumed=not Path("bad-resume").exists(), steps=3,
                     longest_train=81892, longest_dev=62942)
    else:
        assert (a.run.parent/"smoke/complete.json").exists()
        proof = dict(smoke=False, steps=2018, evaluations=8)
    if a.parent:
        proof["source"] = ("mismatch" if Path("bad-source").exists()
                           else hashlib.sha256(a.parent.read_bytes()).hexdigest())
    data = name.encode()
    (a.run/"best.pt").write_bytes(data)
    proof.update(best_sha256=hashlib.sha256(data).hexdigest(),reload_verified=True)
    (a.run/"complete.json").write_text(json.dumps(proof))
"""


class AllLoraQueueTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        for folder in ("scripts", "shroom"):
            (self.root / folder).mkdir()
        script = Path("scripts/all_lora_queue.py")
        shutil.copyfile(Path(__file__).resolve().parents[1] / script, self.root / script)
        (self.root / "scripts/train_all_lora.py").write_text(TRAINER)
        (self.root / "scripts/train_all_lora_qa.py").write_text(TRAINER)
        for filename in ("scripts/train_rag_mix.py", "shroom/backbone.py", "shroom/expanded_lora.py"):
            (self.root / filename).touch()
        # Make the free-space check deterministic even on low-space developer machines.
        (self.root / "sitecustomize.py").write_text(
            'import os, shutil, types\n'
            'shutil.disk_usage = lambda path: types.SimpleNamespace('
            'free=(11 if os.path.exists("lowdisk") else 12)*2**30)\n')
        smi = self.root / "nvidia-smi"
        smi.write_text('#!/bin/sh\n[ "$1" = -i ] && [ "$2" = 0 ] || exit 9\n'
                       'echo checked >> checks\n'
                       'if [ -e wrong ]; then echo "GPU-other, NVIDIA H100, 81090, 0"\n'
                       'elif [ -e other ]; then echo "GPU-original, NVIDIA A100, 81090, 0"\n'
                       'elif [ -e busy ]; then echo "GPU-original, NVIDIA H100, 81090, 16"\n'
                       'elif [ -e full ]; then echo "GPU-original, NVIDIA H100, 73999, 0"\n'
                       'else echo "GPU-original, NVIDIA H100, 74000, 15"; fi\n')
        smi.chmod(0o700)
        self.cmd = [sys.executable, "-B", str(script), "--run", "job", "--poll", ".02", "--with-qa"]
        self.options = dict(cwd=self.root, env=dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-original",
                            PYTHONPATH=str(self.root), PATH=str(self.root)+os.pathsep+os.environ["PATH"]))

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
                    self.wait_for("waiting_gpu", free_mib=73999)
                    self.assertFalse((self.root / "calls").exists())
                    (self.root / "full").unlink()
                    self.assertEqual(proc.wait(timeout=10), 0)
                finally:
                    if proc.poll() is None:
                        proc.kill()
        self.queue()
        self.assertEqual(self.calls(), ["qa_smoke", "smoke1", "smoke2", "qa", "train"])
        state = self.status()
        self.assertEqual(state["status"], "complete")
        prior = state["started"]
        for name, job in state["jobs"].items():
            self.assertLessEqual(prior, job["started"])
            prior = job["finished"]
            self.assertIn(f"{name} {job['pid']}", (self.root / "job" / job["log"]).read_text())
        (self.root / "job/train/best.pt").write_bytes(b"wrong")
        self.queue(success=False)

    def test_no_training_after_failed_parity_or_restore(self):
        (self.root / "bad-parity").touch()
        (self.root / "bad-resume").touch()
        self.queue(success=False)
        self.assertEqual(self.calls(), ["qa_smoke", "smoke1"])
        self.assertEqual(self.status()["jobs"]["train"]["status"], "pending")
        (self.root / "job/smoke/first.json").unlink()
        (self.root / "bad-parity").unlink()
        self.queue(success=False)
        self.assertEqual(self.calls(), ["qa_smoke", "smoke1", "smoke1", "smoke2"])
        self.assertEqual(self.status()["current"], "smoke2")
        self.assertEqual(self.status()["status"], "failed")

    def test_failed_training_then_recover_and_validate_inputs(self):
        (self.root / "fail-train").touch()
        self.queue(success=False)
        state = self.status()
        self.assertEqual(state["jobs"]["train"]["returncode"], 17)
        self.assertEqual(len((self.root / "checks").read_text().split()), 5)
        (self.root / "fail-train").unlink()
        # Emulate losing a status update after the second child wrote a valid proof.
        state["jobs"]["smoke2"]["status"] = "running"
        (self.root / "job/status.json").write_text(json.dumps(state))
        self.queue()
        self.assertEqual(self.calls(), ["qa_smoke", "smoke1", "smoke2", "qa", "train", "train"])
        (self.root / "shroom/expanded_lora.py").write_text("changed")
        self.queue(success=False)

    def test_gpu_and_disk_requirements(self):
        self.options["env"]["CUDA_VISIBLE_DEVICES"] = "GPU-other,1"
        self.queue(success=False)
        self.options["env"]["CUDA_VISIBLE_DEVICES"] = "GPU-original"
        for name in ("wrong", "other", "lowdisk"):
            with self.subTest(name=name):
                (self.root / name).touch()
                self.queue(success=False)
                (self.root / name).unlink()
        self.assertFalse((self.root / "calls").exists())

    def test_qa_then_mixed_provenance_and_resume(self):
        qa_script = self.root / "scripts/train_all_lora_qa.py"
        (self.root / "fail-qa").touch()
        self.queue(success=False)
        self.assertEqual(self.calls(), ["qa_smoke", "smoke1", "smoke2", "qa"])
        (self.root / "fail-qa").unlink()
        self.queue()
        self.queue()
        self.assertEqual(self.calls(), ["qa_smoke", "smoke1", "smoke2", "qa", "qa", "train"])
        self.assertTrue(self.status()["spec"]["with_qa"])
        self.cmd.pop()
        self.queue(success=False)
        self.cmd.append("--with-qa")
        qa_script.write_text(TRAINER + "\n# changed\n")
        self.queue(success=False)
        qa_script.write_text(TRAINER)
        train = self.root / "job/train/complete.json"
        smoke = json.loads((self.root / "job/qa_smoke/complete.json").read_text())
        train.write_text(json.dumps(dict(json.loads(train.read_text()), source=smoke["best_sha256"])))
        self.queue(success=False)

    def test_qa_bad_epoch_or_parent_stops_before_training(self):
        (self.root / "bad-epoch").touch()
        self.queue(success=False)
        self.assertEqual(self.calls(), ["qa_smoke"])
        (self.root / "bad-epoch").unlink()
        (self.root / "job/qa_smoke/complete.json").unlink()
        (self.root / "bad-source").touch()
        self.queue(success=False)
        self.assertEqual(self.calls(), ["qa_smoke", "qa_smoke", "smoke1", "smoke2"])
        self.assertEqual(self.status()["current"], "smoke2")
        self.assertEqual(self.status()["jobs"]["qa"]["status"], "pending")
