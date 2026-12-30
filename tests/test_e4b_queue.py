"""Use small CLI workers to exercise the actual E4B controller with no GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import e4b_queue as q


CHILD = """
import argparse, fcntl, os
from pathlib import Path
from scripts import e4b_queue as q

parser = argparse.ArgumentParser()
for name in ("run", "model", "data"):
    parser.add_argument("--"+name, type=Path, required=True)
parser.add_argument("--variant", choices=("gru", "encoder"), required=True)
parser.add_argument("--smoke", action="store_true")
if Path(__file__).name == "e4b_train.py":
    parser.add_argument("--stage", choices=("ragtruth", "mixed"), required=True)
else:
    parser.set_defaults(stage="eval")
parser.add_argument("--parent", type=Path)
args = parser.parse_args()
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
root = Path.cwd()/"runs/tiny"
mode = "smoke" if args.smoke else "full"
key = f"{mode}/{args.variant}/{args.stage}"
assert args.run == root/key and args.model == Path.cwd()/"model"
assert args.data == Path.cwd()/"data"
for name in (root/".queue.lock", Path(f".{gpu}.lock")):
    with name.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise AssertionError("Missing exclusive lock")
if args.stage == "ragtruth":
    assert args.parent is None
else:
    prev = "ragtruth" if args.stage == "mixed" else "mixed"
    assert args.parent == args.run.parent/prev/"best.pt"
    assert args.parent.read_text() == f"{mode}/{args.variant}/{prev}"
with (root/"calls").open("a") as f:
    print(key, file=f)
if os.getenv("FAIL") == key:
    raise SystemExit(17)
args.run.mkdir(parents=True, exist_ok=True)
source = q.digest(args.parent) if args.parent else None
proof = dict(status="complete", stage=args.stage, variant=args.variant, smoke=args.smoke,
             gpu=gpu, source=source)
if args.stage == "eval":
    sizes = dict.fromkeys(q.TEST_SIZES, 3) if args.smoke else q.TEST_SIZES.copy()
    sizes["english"] = sum(sizes.values())
    if os.getenv("BAD_COUNTS") == key:
        sizes["trivia"] -= 1
    metrics = args.run/"metrics.json"
    q.save(metrics, {k:dict(n=n) for k,n in sizes.items()})
    proof.update(n=sizes["english"], metrics_sha256=q.digest(metrics))
else:
    best = args.run/"best.pt"
    best.write_text(key)
    proof.update(n=16, steps=1, best_sha256=q.digest(best), block_updated=True, reload_verified=True)
if os.getenv("BAD_SOURCE") == key:
    proof["source"] = "0"*64
if os.getenv("BAD_STEPS") == key:
    proof["steps"] = 2
if os.getenv("CHANGE_CODE") == key:
    Path("scripts/e4b_download.py").write_text("# changed")
q.save(args.run/"complete.json", proof)
"""


class E4BQueueTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.run_dir = self.root/"runs/tiny"
        for name in (*q.FILES, "scripts/e4b_download.py", "shroom/e4b.py",
                     "data/ready.json", "model_store/config.json"):
            path = self.root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        (self.root/"model").symlink_to(self.root/"model_store", target_is_directory=True)
        shutil.copyfile(q.__file__, self.root/"scripts/e4b_queue.py")
        for stage in ("train", "eval"):
            (self.root/f"scripts/e4b_{stage}.py").write_text(CHILD)
        probe = self.root/"nvidia-smi"
        probe.write_text('#!/bin/sh\n[ "$1" = "-i" ] && [ "$2" = "GPU-demo" ] || exit 10\n'
                         'echo "${OBSERVED:-GPU-demo}, 61440, 10"\n')
        probe.chmod(0o700)

    def cli(self, smoke=False, error=None, **extra):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-demo", PYTHONPATH=str(self.root),
                   PATH=str(self.root)+os.pathsep+os.environ["PATH"])
        env.update(extra)
        cmd = [sys.executable, "-B", "scripts/e4b_queue.py", "--root", "runs/tiny",
               "--gpu", "GPU-demo", "--model", "model", "--data", "data"]
        result = subprocess.run(cmd+(["--smokes-only"] if smoke else []), cwd=self.root, env=env,
                                text=True, capture_output=True, timeout=15)
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)

    def calls(self):
        return (self.run_dir/"calls").read_text().splitlines()

    def status(self):
        return json.loads((self.run_dir/"status.json").read_text())

    def test_smokes_before_both_full_and_reuse(self):
        self.cli(smoke=True)
        self.assertEqual(self.calls(), list(q.SMOKES))
        self.assertEqual(self.status()["status"], "smokes_complete")
        self.cli()
        self.assertEqual(self.calls(), list(q.STAGES))
        self.assertEqual(self.status()["status"], "complete")
        for key, job in self.status()["jobs"].items():
            self.assertEqual(job["status"], "complete")
            self.assertEqual(job["reused"], key in q.SMOKES)
            self.assertTrue(Path(job["log"]).is_file())
        self.cli()
        self.assertEqual(self.calls(), list(q.STAGES))
        (self.run_dir/"smoke/encoder/mixed/best.pt").write_text("changed")
        self.cli(error="Unexpected best_sha256")

    def test_failed_second_smoke_and_resume(self):
        key = "smoke/encoder/eval"
        self.cli(FAIL=key, error="exited with code 17")
        self.assertEqual(self.calls(), list(q.SMOKES))
        self.assertEqual(self.status()["status"], "failed")
        self.cli()
        self.assertEqual(self.calls(), list(q.SMOKES)+[key]+list(q.STAGES[len(q.SMOKES):]))
        self.assertEqual(len(self.status()["jobs"][key]["attempts"]), 2)
        (self.root/"data/ready.json").write_text("changed")
        self.cli(error="Unexpected spec")

    def test_wrong_device_or_unrelated_source(self):
        self.cli(CUDA_VISIBLE_DEVICES="GPU-other", error="CUDA_VISIBLE_DEVICES")
        self.cli(OBSERVED="GPU-other", error="observed GPU-other")
        self.assertFalse((self.run_dir/"calls").exists())
        self.cli(BAD_SOURCE="smoke/gru/mixed", error="Unexpected source")
        self.assertEqual(self.calls(), list(q.SMOKES[:2]))

    def test_incomplete_eval(self):
        self.cli(BAD_COUNTS="smoke/gru/eval", error="Incomplete English evaluation")
        self.assertEqual(self.calls(), list(q.SMOKES[:3]))

    def test_wait_for_idle_device_and_free_memory(self):
        self.run_dir.mkdir(parents=True)
        args = SimpleNamespace(root=self.run_dir, gpu="GPU-demo", model=self.root/"model",
                               data=self.root/"data", smokes_only=True)
        readings = [(61439, 0), (61440, 11), (61440, 10)]
        observed = []

        def wait(_):
            s = self.status()
            self.assertEqual(s["status"], "waiting_gpu")
            observed.append((s["free_mib"], s["utilization"]))

        with patch.object(q, "ROOT", self.root), patch.object(q, "probe", side_effect=readings), \
                patch.object(q.time, "sleep", side_effect=wait), \
                patch.object(q.subprocess, "Popen", side_effect=RuntimeError("ready")) as start:
            with self.assertRaisesRegex(RuntimeError, "ready"):
                q.run(args, ())
        self.assertEqual(observed, readings[:2])
        start.assert_called_once()

    def test_comparable_steps(self):
        self.cli(BAD_STEPS="smoke/encoder/ragtruth", error="Unexpected steps")
        self.assertEqual(self.calls(), list(q.SMOKES[:4]))

    def test_code_change_between_stages(self):
        self.cli(CHANGE_CODE=q.SMOKES[0], error="inputs or code changed")
        self.assertEqual(self.calls(), [q.SMOKES[0]])
        self.cli(error="Unexpected spec")


if __name__ == "__main__":
    unittest.main()
