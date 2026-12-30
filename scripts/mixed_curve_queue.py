"""Verify a one-step save and a fresh-process resume before continuing Mixed."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/rag-mix-01/train/complete.json"
TRAINER = ROOT / "scripts/train_mixed_curve.py"
METRICS = ROOT / "scripts/mixed_curve_metrics.py"
PHASES = {
    "smoke1": ("smoke", "--smoke", "--stop-after-first"),
    "smoke2": ("smoke", "--smoke"),
    "train": ("train",),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signature():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", gpu) or read(SOURCE)["gpu"] != gpu:
        raise ValueError("Select the original Mixed GPU by UUID")
    files = (SOURCE, TRAINER, METRICS, Path(__file__))
    return dict(gpu=gpu, hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def gpu_status(gpu):
    result = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=30)
    uuid, free, util = (v.strip() for v in result.split(","))
    if uuid != gpu:
        raise RuntimeError("Physical GPU 1 differs from the original Mixed GPU")
    return int(free), int(util)


def verify(run, name):
    folder = run / PHASES[name][0]
    if name == "smoke1":
        proof = read(folder / "first.json")
        valid = proof.get("step") == 1010 and (folder / "last.pt").stat().st_size > 0
    else:
        proof = read(folder / "complete.json")
        smoke = name == "smoke2"
        valid = (proof.get("smoke") is smoke and proof.get("source_step") == 1009
                 and proof.get("evaluations") == (1 if smoke else 12)
                 and type(proof.get("resumed")) is bool
                 and (proof["resumed"] if smoke else
                      proof.get("step") == 4036 and proof.get("epoch") == 4))
    if not valid or proof.get("changed") is not True:
        raise ValueError(f"Invalid proof for {name} in {folder}")


def run(folder, poll, queue_lock):
    spec = signature()
    path = folder / "status.json"
    jobs = {name: dict(status="pending", log=name+".log") for name in PHASES}
    if path.exists():
        old = read(path)
        if old["spec"] != spec:
            raise ValueError("Inputs or code changed, use a separate run directory")
        jobs = old["jobs"]
        if old["status"] == "complete":
            for name in PHASES:
                verify(folder, name)
            print("Already completed", flush=True)
            return
    elif any((folder / name).exists() for name in ("smoke", "train")):
        raise ValueError("Missing queue metadata for an existing run")
    state = dict(pid=os.getpid(), started=time.time(), spec=spec, jobs=jobs, current=None)

    def update(status, current=None, **fields):
        now = time.time()
        if state.get("status") != status or state["current"] != current:
            print(status, current, fields, flush=True)
        state.update(status=status, current=current, updated=now,
                     elapsed=round(now-state["started"], 2), **fields)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, allow_nan=False, indent=2)+"\n", encoding="utf-8")
        tmp.replace(path)

    try:
        update("waiting_lock")
        with (ROOT / f".{spec['gpu']}.lock").open("a") as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            for name, (directory, *flags) in PHASES.items():
                if jobs[name]["status"] == "complete":
                    verify(folder, name)
                    continue
                job = jobs[name] = dict(status="waiting", log=name+".log")
                update("checking", name)
                while True:
                    free, util = gpu_status(spec["gpu"])
                    if free >= 62000 and util <= 15:
                        break
                    update("waiting_gpu", name, free_mib=free, utilization=util)
                    time.sleep(poll)
                if shutil.disk_usage(folder).free < 5 * 2**30:
                    raise RuntimeError("Less than 5 GiB available for Mixed checkpoints")
                if signature() != spec:
                    raise ValueError("Trainer or inputs changed during queue execution")
                cmd = [sys.executable, "-u", str(TRAINER), "--run", str(folder / directory), *flags]
                with (folder / job["log"]).open("ab") as log:
                    # The child retains both locks if the detached supervisor exits.
                    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT, cwd=ROOT,
                                          pass_fds=(gpu_lock.fileno(), queue_lock.fileno())) as proc:
                        job.update(pid=proc.pid, started=time.time(), status="running")
                        update("running", name, free_mib=free, utilization=util)
                        job["returncode"] = proc.wait()
                if job["returncode"]:
                    raise RuntimeError(f"{name} exited with {job['returncode']}, see {job['log']}")
                verify(folder, name)
                job.update(status="complete", finished=time.time(),
                           seconds=round(time.time()-job["started"], 2))
                update("verified", name)
        update("complete", finished=time.time())
    except BaseException as exc:
        name = state["current"]
        if name:
            jobs[name].update(status="failed", finished=time.time())
        update("failed", name, error=str(exc)[:500], finished=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--poll", type=float, default=15)
    args = parser.parse_args()
    if not math.isfinite(args.poll) or args.poll <= 0:
        parser.error("--poll must be positive and finite")
    os.umask(0o077)
    folder = args.run.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(folder, args.poll, lock)


if __name__ == "__main__":
    main()
