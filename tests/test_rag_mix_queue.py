"""Exercise the actual queue with a tiny subprocess in place of each GPU job."""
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

from scripts.rag_mix_queue import SIZES, sha


TRAINER = r"""
import argparse, fcntl, hashlib, json, os
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--tokens', type=Path, required=True)
p.add_argument('--run', type=Path, required=True)
p.add_argument('--smoke', action='store_true')
a = p.parse_args()
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-example'
with open('.GPU-example.lock', 'a') as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError('missing GPU lock')
assert a.run.name == ('smoke' if a.smoke else 'train')
with open('calls', 'a') as f:
    print(a.run.name, file=f)
print('trainer', a.run.name, os.getpid())
if a.smoke and Path('fail').exists():
    raise SystemExit(17)
if not a.smoke:
    assert (a.run.parent / 'smoke' / 'complete.json').exists()
a.run.mkdir(exist_ok=True)
result = dict(smoke=a.smoke, n=5, steps=1, changed=not Path('bad').exists(),
              peak_reserved_gib=42, retries=0,
              source=hashlib.sha256(Path('runs/ragtruth-echo/best.pt').read_bytes()).hexdigest(),
              tokens=hashlib.sha256((a.tokens/'ready.json').read_bytes()).hexdigest())
(a.run / 'complete.json').write_text(json.dumps(result))
(a.run / 'best.pt').write_bytes(b'trained')
"""


class MixQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder in ("scripts", "runs/ragtruth-echo", "tokens", "after"):
            (self.root / folder).mkdir(parents=True)
        self.script = Path("scripts/rag_mix_queue.py")
        shutil.copyfile(Path(__file__).resolve().parents[1] / self.script, self.root / self.script)
        (self.root / "scripts/train_rag_mix.py").write_text(TRAINER)
        (self.root / "tokens/ready.json").write_text("{}")
        ck = self.root / "runs/ragtruth-echo/best.pt"
        ck.write_bytes(b"init")
        smi = self.root / "nvidia-smi"
        smi.write_text('#!/bin/sh\n[ "$1" = -i ] && [ "$2" = GPU-example ] || exit 9\n'
                       'if [ -e busy ]; then echo "GPU-example, 60000"; else echo "GPU-example, 70000"; fi\n')
        smi.chmod(0o700)
        self.state = dict(smoke=False, status="complete", completed={},
                          spec=dict(order=list(SIZES), gpu="GPU-example", checkpoint=sha(ck)))
        for name, n in SIZES.items():
            path = self.root / "after" / name
            path.mkdir()
            (path / "predictions.jsonl").write_text("predictions")
            (path / "metrics.json").write_text("metrics")
            result = dict(name=name, smoke=False, n=n, sha256=sha(path / "predictions.jsonl"),
                          metrics_sha256=sha(path / "metrics.json"))
            (path / "complete.json").write_text(json.dumps(result))
            self.state["completed"][name] = result
        self.after("complete")
        self.cmd = [sys.executable, "-u", str(self.script), "--after", "after/status.json",
                    "--tokens", "tokens", "--run", "mix", "--poll", "0.025"]
        self.options = dict(cwd=self.root, env=dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-example",
                            PATH=str(self.root) + os.pathsep + os.environ["PATH"]))

    def after(self, status):
        path = self.root / "after/status.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(self.state, status=status)))
        tmp.replace(path)

    def queue(self, success=True):
        result = subprocess.run(self.cmd, **self.options, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)

    def status(self):
        return json.loads((self.root / "mix/status.json").read_text())

    def wait_for(self, expected):
        until = time.monotonic() + 5
        while time.monotonic() < until:
            if (self.root / "mix/status.json").exists() and self.status()["status"] == expected:
                return
            time.sleep(.025)
        self.fail(f"Did not reach {expected}")

    def test_wait_transfer_lock_memory_then_run_once(self):
        self.after("running")
        (self.root / "busy").touch()
        with subprocess.Popen(self.cmd, **self.options, stdout=subprocess.DEVNULL) as proc:
            try:
                with (self.root / ".GPU-example.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.wait_for("waiting_transfer")
                    self.after("complete")
                    self.wait_for("waiting_lock")
                self.wait_for("waiting_memory")
                self.queue(success=False)  # second invocation may not overwrite our state
                self.assertFalse((self.root / "calls").exists())
                (self.root / "busy").unlink()
                self.assertEqual(proc.wait(timeout=10), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
        self.queue()
        self.assertEqual((self.root / "calls").read_text().split(), ["smoke", "train"])
        state = self.status()
        self.assertEqual(state["status"], "complete")
        first, second = state["jobs"].values()
        self.assertLessEqual(first["finished"], second["started"])
        for name, job in state["jobs"].items():
            self.assertIn(f"trainer {name} {job['pid']}", (self.root / "mix" / job["log"]).read_text())

    def test_failed_or_corrupt_predecessor_blocks_both(self):
        self.after("failed")
        self.queue(success=False)
        self.assertEqual(self.status()["status"], "failed")
        self.after("complete")
        (self.root / "after/cuad/metrics.json").write_text("corrupt")
        self.queue(success=False)
        self.assertFalse((self.root / "calls").exists())

    def test_failed_or_invalid_smoke_blocks_full(self):
        (self.root / "fail").touch()
        self.queue(success=False)
        state = self.status()
        self.assertEqual(state["jobs"]["smoke"]["returncode"], 17)
        self.assertEqual(state["jobs"]["train"]["status"], "pending")
        (self.root / "fail").unlink()
        (self.root / "bad").touch()
        self.queue(success=False)
        self.assertEqual((self.root / "calls").read_text().split(), ["smoke", "smoke"])
        self.assertEqual(self.status()["status"], "failed")
