"""Verify the actual two-process runner using an offline standard-library trainer."""
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


TRAINER = r"""
import argparse, hashlib, json, os
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--init', required=True)
p.add_argument('--tokens', type=Path, required=True)
p.add_argument('--run', type=Path, required=True)
p.add_argument('--smoke', action='store_true')
a = p.parse_args()
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-example'
with open('calls', 'a') as f:
    print(a.init, file=f)
print('trainer', a.init, os.getpid())
if a.init == 'transfer' and Path('fail').exists():
    raise SystemExit(17)
if a.init == 'scratch':
    assert (a.run.parent / 'transfer' / 'complete.json').exists()
a.run.mkdir(exist_ok=True)
result = dict(init=a.init, smoke=a.smoke, gpu=os.environ['CUDA_VISIBLE_DEVICES'], steps=1,
              tokens=hashlib.sha256((a.tokens/'ready.json').read_bytes()).hexdigest(),
              model_init=hashlib.sha256(a.init.encode()).hexdigest(), mlp_init='0'*64,
              order='1'*64, changed=True)
if Path('bad').exists():
    result.update(json.loads(Path('bad').read_text()).get(a.init, {}))
(a.run / 'complete.json').write_text(json.dumps(result))
"""


class GuardianQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder in ("scripts", "shroom", "tokens"):
            (self.root / folder).mkdir()
        self.script = Path("scripts/guardian_binary_queue.py")
        shutil.copyfile(Path(__file__).resolve().parents[1] / self.script, self.root / self.script)
        (self.root / "scripts/train_guardian_binary.py").write_text(TRAINER)
        (self.root / "shroom/guardian_binary.py").write_text("# classifier")
        (self.root / "tokens/ready.json").write_text("{}")

    def queue(self, out, *opts, success=True):
        cmd = [sys.executable, "-u", str(self.script), "--out", out,
               "--gpu", "GPU-example", "--tokens", "tokens", *opts]
        result = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)

    def status(self, out):
        return json.loads((self.root / out / "status.json").read_text())

    def test_smoke_then_main_and_replay(self):
        self.queue("smoke", "--smoke")
        self.queue("full", "--smoke-proof", "smoke")
        self.queue("full", "--smoke-proof", "smoke")
        for out in ("smoke", "full"):
            state = self.status(out)
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["smoke"], out == "smoke")
            first, second = state["jobs"]
            self.assertLessEqual(first["finished"], second["started"])
            for job in state["jobs"]:
                log = (self.root / out / job["log"]).read_text()
                self.assertIn(f"trainer {job['init']} {job['pid']}", log)
        self.assertEqual((self.root / "calls").read_text().split(), ["transfer", "scratch"] * 3)

    def test_failure_blocks_scratch_and_allows_resume(self):
        (self.root / "fail").touch()
        self.queue("smoke", "--smoke", success=False)
        self.assertEqual((self.root / "calls").read_text().split(), ["transfer"])
        state = self.status("smoke")
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["jobs"][0]["returncode"], 17)
        self.assertEqual(state["jobs"][1]["status"], "pending")
        self.queue("full", "--smoke-proof", "smoke", success=False)
        self.assertFalse((self.root / "full").exists())
        (self.root / "fail").unlink()
        self.queue("smoke", "--smoke")
        self.assertEqual((self.root / "calls").read_text().split(), ["transfer", "transfer", "scratch"])

    def test_mismatch_and_unverified_weights(self):
        (self.root / "bad").write_text(json.dumps({"transfer": {"changed": False}}))
        self.queue("smoke", "--smoke", success=False)
        self.assertEqual((self.root / "calls").read_text().split(), ["transfer"])
        (self.root / "bad").write_text(json.dumps({"scratch": {"mlp_init": "a" * 64}}))
        self.queue("smoke", "--smoke", success=False)
        self.assertEqual(self.status("smoke")["jobs"][1]["status"], "failed")

    def test_lock_and_stale_proof(self):
        with (self.root / ".GPU-example.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.queue("smoke", "--smoke", success=False)
        self.assertFalse((self.root / "calls").exists())
        self.queue("full", success=False)
        self.queue("smoke", "--smoke")
        for name in ("tokens/ready.json", "scripts/train_guardian_binary.py",
                     "shroom/guardian_binary.py", "smoke/scratch/complete.json", self.script):
            file = self.root / name
            before = file.read_text()
            file.write_text(before + "\n")
            self.queue("full", "--smoke-proof", "smoke", success=False)
            file.write_text(before)
        self.assertEqual((self.root / "calls").read_text().split(), ["transfer", "scratch"])
