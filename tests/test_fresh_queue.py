"""CLI smoke-to-full handoff, checkpoint integrity and inherited lock tests."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import fresh_queue as queue
from tests.test_decoder_queue import CHILD as DECODER_CHILD


CHILD = """
import fcntl, os, sys
from pathlib import Path
from scripts import fresh_queue as q
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
with open(f".{gpu}.lock","a") as other:
    try:
        fcntl.flock(other,fcntl.LOCK_SH|fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("Missing exclusive lock")
smoke = "--smoke" in sys.argv
prefix = "smoke-" if smoke else ""
def arg(name):
    return Path(sys.argv[sys.argv.index(name)+1])
if "--run" in sys.argv:
    run = arg("--run")
    root = run.parent
else:
    root = arg("--root")
    run = root/(prefix+"eval")
stage = run.name
assert stage.startswith("smoke-") == smoke
run.mkdir(parents=True,exist_ok=True)
with (root/"calls").open("a") as f:
    print(stage,file=f)
if os.getenv("FAIL") == stage:
    sys.exit(9)
spec = q.read(root/"status.json")["spec"]
proof = dict(smoke=smoke,gpu=gpu)
src = root/(prefix+"ragtruth")
if stage==prefix+"eval":
    train=root/(prefix+"train")
    ck=q.digest(train/"best.pt")
    q.save(run/"metrics.json",dict(acc=.5))
    proof.update(n=2,status="complete",checkpoint=ck,source=q.digest(src/"best.pt"),
                 step=q.read(train/"complete.json")["best_step"],metrics_sha256=q.digest(run/"metrics.json"))
else:
    (run/"best.pt").write_text(stage)
    proof.update(encoder_updated=True,reload_verified=True,best_sha256=q.digest(run/"best.pt"),
                 architecture="transformer_encoder")
    if run==src:
        proof.update(steps=1,status="complete",transfer=dict.fromkeys(q.TRANSFER,proof["best_sha256"]))
    else:
        assert arg("--parent")==src/"best.pt" and arg("--tokens")==Path("data/mix-tokens01")
        points = [7] if smoke else [253,505,757,1009]
        cfg = dict(smoke=smoke,gpu=gpu,architecture="transformer_encoder",full_transfer=True,
                   source=q.digest(src/"best.pt"),tokens=spec["tokens"],order=q.decoder.ORDERS[smoke],
                   code={k:spec["code"][k] for k in q.MIX_FILES},n=13 if smoke else 16141,
                   n_dev=13 if smoke else 2129,epochs=1,accum=2 if smoke else 16,
                   eval_steps=points,type_loss=False)
        q.save(run/"config.json",cfg)
        initial = q.read(src/"complete.json")["transfer"]
        if os.getenv("BAD_ENCODER") == stage:
            initial["encoder"] = "0"*64
        q.save(run/"initial.json",initial)
        q.save(run/"gradients.json",dict(norms=dict(encoder=.2)))
        q.save(run/"history.json",[dict(step=i,dev=dict(macro_localization_f1=.4)) for i in points])
        proof.update(cfg)
        proof.update(changed=True,type_mlp_unchanged=True,steps=points[-1],
                     best_step=points[0],best_dev_macro_f1=.4,initial_sha256=q.digest(run/"initial.json"))
q.save(run/"complete.json",proof)
"""


class FreshQueueTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fresh,self.parent = self.root/"fresh",self.root/"parent"
        self.parent.mkdir()
        self.parent_status("running")
        self.gpu = "GPU-demo"
        for name in (*queue.FILES,"data/mix-tokens01/ready.json","runs/ragtruth-echo/best.pt"):
            path = self.root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.touch()
        for module in (queue,queue.decoder):
            shutil.copyfile(module.__file__,self.root/"scripts"/Path(module.__file__).name)
        for script in ("run_decoder","train_encoder_mix"):
            (self.root/f"scripts/{script}.py").write_text(DECODER_CHILD)
        for script in ("train_fresh_ragtruth","train_fresh_mix","eval_fresh"):
            (self.root/f"scripts/{script}.py").write_text(CHILD)
        probe = self.root/"nvidia-smi"
        probe.write_text('#!/bin/sh\necho "GPU-demo, 61440, 4"\n')
        probe.chmod(0o700)

    def parent_status(self,status):
        queue.save(self.parent/"status.json",dict(status=status,gpu="GPU-demo"))

    def invoke(self,script,*args,fail=False,fd=None,**env):
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=self.gpu,PYTHONPATH=str(self.root),
                   PATH=str(self.root)+os.pathsep+os.environ["PATH"],**env)
        result = subprocess.run([sys.executable,"-B",f"scripts/{script}.py",*args],
                                env=env,cwd=self.root,pass_fds=() if fd is None else (fd,),
                                timeout=15,text=True,capture_output=True)
        self.assertEqual(result.returncode!=0,fail,result.stderr)

    def launch(self,*args,**kwargs):
        self.invoke("fresh_queue","--root","fresh","--parent","parent",*args,**kwargs)

    def complete_parent(self):
        (self.parent/"status.json").unlink()
        self.invoke("decoder_queue","--root","parent")

    def calls(self):
        return (self.fresh/"calls").read_text().splitlines()

    def test_inherited_lock_to_full(self):
        with (self.root/".GPU-demo.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self.launch("--smokes-only","--lock-fd",str(lock.fileno()),fd=lock.fileno())
            with (self.root/".GPU-demo.lock").open("a") as other:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.assertEqual(self.calls(),list(queue.SMOKES))
        self.assertEqual(queue.read(self.fresh/"status.json")["status"],"smokes_complete")
        self.complete_parent()
        self.launch()
        state = queue.read(self.fresh/"status.json")
        self.assertEqual(state["status"],"complete")
        self.assertEqual(self.calls(),list(queue.STAGES))
        for stage,job in state["jobs"].items():
            self.assertEqual(job["reused"],stage in queue.SMOKES)
        self.launch()
        self.assertEqual(self.calls(),list(queue.STAGES))
        (self.fresh/"smoke-eval/metrics.json").write_text("{}")
        self.launch(fail=True)
        self.assertEqual(queue.read(self.fresh/"status.json")["current"],"smoke-eval")

    def test_fail_closed_and_retry(self):
        self.launch("--smokes-only",FAIL="smoke-train",fail=True)
        self.assertEqual(self.calls(),["smoke-ragtruth","smoke-train"])
        self.launch("--smokes-only")
        self.assertEqual(self.calls(),["smoke-ragtruth","smoke-train","smoke-train","smoke-eval"])
        self.parent_status("failed")
        self.launch(fail=True)
        self.assertEqual(queue.read(self.fresh/"wait.json")["status"],"failed")
        self.assertEqual(len(self.calls()),4)

    def test_bad_transfer_or_parent(self):
        self.launch("--smokes-only",BAD_ENCODER="smoke-train",fail=True)
        self.assertEqual(self.calls(),["smoke-ragtruth","smoke-train"])
        self.assertIn("Unexpected encoder",queue.read(self.fresh/"status.json")["error"])
        self.complete_parent()
        (self.parent/"mixed/metrics.json").write_text("{}")
        self.launch(fail=True)
        self.assertIn("metrics_sha256",queue.read(self.fresh/"status.json")["error"])

    def test_unowned_lock(self):
        with patch.object(queue,"ROOT",self.root):
            with (self.root/".GPU-demo.lock").open("a") as wrong:
                with self.assertRaises(ValueError):
                    with queue.gpu_lock(self.gpu,wrong.fileno()):
                        self.fail("unlocked descriptor accepted")
                with queue.gpu_lock(self.gpu):
                    with self.assertRaises(BlockingIOError):
                        with queue.gpu_lock(self.gpu,wrong.fileno()):
                            self.fail("different open file description accepted")
            with (self.root/"wrong.lock").open("a") as other:
                with self.assertRaises(ValueError):
                    with queue.gpu_lock(self.gpu,other.fileno()):
                        self.fail("wrong GPU descriptor accepted")


if __name__=="__main__":
    unittest.main()
