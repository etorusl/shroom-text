"""Smoke-test the complete all-layer LoRA cycle, then train RAGTruth and Mixed."""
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
TRAINER = ROOT / "scripts/train_all_lora.py"
QA_TRAINER = ROOT / "scripts/train_all_lora_qa.py"
FILES = (Path(__file__).resolve(), TRAINER, QA_TRAINER, ROOT / "shroom/expanded_lora.py",
         ROOT / "shroom/backbone.py", ROOT / "scripts/train_rag_mix.py")
PHASES = {
    "qa_smoke": ("qa_smoke", "--smoke"),
    "smoke1": ("smoke", "--smoke", "--stop-after-first"),
    "smoke2": ("smoke", "--smoke"),
    "qa": ("qa",),
    "train": ("train",),
}
PARENTS = {"smoke1": "qa_smoke", "smoke2": "qa_smoke", "train": "qa"}


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signature():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", gpu):
        raise ValueError("Select exactly one H100 by UUID")
    return dict(gpu=gpu, with_qa=True,
                hashes={str(p.relative_to(ROOT)): digest(p) for p in FILES})


def gpu_status(gpu):
    result = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid,name,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=30)
    uuid, model, free, util = (v.strip() for v in result.split(","))
    if uuid != gpu or "H100" not in model:
        raise RuntimeError("Physical device 0 must be the selected H100")
    return int(free), int(util)


def proof_file(folder, name):
    return folder / PHASES[name][0] / ("first.json" if name == "smoke1" else "complete.json")


def verify(folder, name):
    path = proof_file(folder, name)
    proof = read(path)
    if name == "smoke1":
        expected = dict(smoke=True, step=1, adapters=328, layers=48, parity=True)
        if not (path.parent / "last.pt").stat().st_size:
            raise ValueError("Empty smoke checkpoint")
    else:
        if name in ("qa_smoke", "qa"):
            smoke = name == "qa_smoke"
            expected = dict(smoke=smoke, epochs=2 if smoke else 5, adapters=328, layers=48)
            epoch = proof.get("best_epoch")
            if type(epoch) is not int or not 1 <= epoch <= expected["epochs"]:
                raise ValueError(f"Bad QA checkpoint epoch in {path}")
        else:
            expected = (dict(smoke=True, resumed=True, steps=3, longest_train=81892, longest_dev=62942)
                        if name == "smoke2" else dict(smoke=False, steps=2018, evaluations=8))
            expected["source"] = read(proof_file(folder, PARENTS[name]))["best_sha256"]
        best = path.parent / "best.pt"
        if not best.stat().st_size:
            raise ValueError(f"Empty best checkpoint for {name}")
        expected.update(reload_verified=True, best_sha256=digest(best))
    for key, value in expected.items():
        if type(proof.get(key)) is not type(value) or proof[key] != value:
            raise ValueError(f"Invalid {key} for {name} in {path}")


def run(folder, poll, queue_lock):
    spec = signature()
    path = folder / "status.json"
    jobs = {name: dict(status="pending", log=name+".log") for name in PHASES}
    if path.exists():
        old = read(path)
        if old.get("spec") != spec or set(old["jobs"]) != set(PHASES):
            raise ValueError("Queue inputs changed, use a separate run directory")
        jobs = old["jobs"]
        if old["status"] == "complete":
            for name in PHASES:
                verify(folder, name)
            print("Already completed", flush=True)
            return
    elif any((folder / PHASES[n][0]).exists() or (folder / (n+".log")).exists() for n in PHASES):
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
        update("starting")
        with (ROOT / f".{spec['gpu']}.lock").open("a") as gpu_lock:
            update("waiting_lock")
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            for name in PHASES:
                directory, *flags = PHASES[name]
                update("checking", name)
                # A child can outlive its supervisor. Its atomic proof lets the
                # next invocation advance without repeating the completed work.
                if jobs[name]["status"] == "complete" or proof_file(folder, name).exists():
                    verify(folder, name)
                    jobs[name].update(status="complete")
                    update("verified", name)
                    continue
                job = jobs[name] = dict(status="waiting", log=name+".log")
                while True:
                    free, util = gpu_status(spec["gpu"])
                    if free >= 74000 and util <= 15:
                        break
                    update("waiting_gpu", name, free_mib=free, utilization=util)
                    time.sleep(poll)
                if shutil.disk_usage(folder).free < 12 * 2**30:
                    raise RuntimeError("Less than 12 GiB available for all-layer LoRA")
                if signature() != spec:
                    raise ValueError("Code changed during queue execution")
                trainer = TRAINER if name in PARENTS else QA_TRAINER
                cmd = [sys.executable, "-u", str(trainer), "--run", str(folder / directory), *flags]
                if name in PARENTS:
                    parent = PARENTS[name]
                    verify(folder, parent)
                    cmd.extend(["--parent", str(folder / parent / "best.pt")])
                with (folder / job["log"]).open("ab") as log:
                    # Keep both locks while a detached child is running.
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
    parser.add_argument("--poll", type=float, default=10)
    parser.add_argument("--with-qa", action="store_true", required=True,
                        help="Run RAGTruth then Mixed, including both smoke stages")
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
