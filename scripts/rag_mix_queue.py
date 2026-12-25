"""Wait for the frozen RAG benchmark, smoke-test mixed training, then train once."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SIZES = {"techqa": 314, "rushallu": 816, "cuad": 510, "trivia": 645}
TRAINER = ROOT / "scripts/train_rag_mix.py"
CHECKPOINT = ROOT / "runs/ragtruth-echo/best.pt"
MIN_FREE_MIB = 60 * 1024


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def signature(args):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", gpu):
        raise ValueError("Mask exactly one GPU by UUID")
    return dict(gpu=gpu, after=str(args.after.resolve()), source=sha(CHECKPOINT),
                tokens=sha(args.tokens / "ready.json"), trainer=sha(TRAINER),
                runner=sha(Path(__file__)))


def predecessor(path, spec):
    status = read(path)
    if (status["smoke"] is not False or status["spec"]["gpu"] != spec["gpu"]
            or status["spec"]["checkpoint"] != spec["source"]
            or status["spec"]["order"] != list(SIZES)):
        raise ValueError("Expected the full RAG transfer queue on the same GPU and checkpoint")
    if status["status"] in ("starting", "running"):
        return False
    if status["status"] != "complete" or set(status["completed"]) != set(SIZES):
        raise RuntimeError(f"Transfer queue incomplete or failed, check {path}")
    for name, n in SIZES.items():
        p = path.parent / name
        job = status["completed"][name]
        if (job["smoke"] is not False or job["n"] != n or job != read(p / "complete.json")
                or job["sha256"] != sha(p / "predictions.jsonl")
                or job["metrics_sha256"] != sha(p / "metrics.json")):
            raise ValueError(f"Invalid transfer benchmark result for {name}")
    return True


def free_mib(gpu):
    result = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=uuid,memory.free",
         "--format=csv,noheader,nounits"], text=True, timeout=30)
    uuid, free = result.strip().split(",")
    if uuid.strip() != gpu:
        raise ValueError("GPU UUID mismatch")
    return int(free)


def verify(directory, smoke, spec):
    result = read(directory / "complete.json")
    if (result["smoke"] is not smoke or result["tokens"] != spec["tokens"]
            or result["source"] != spec["source"] or result["changed"] is not True
            or any(type(result[k]) is not int or result[k] < 1 for k in ("steps", "n"))
            or not (directory / "best.pt").stat().st_size):
        raise ValueError(f"Invalid training proof in {directory}")
    return result


def run(args, queue_lock):
    spec = signature(args)
    path = args.run / "status.json"
    if path.exists():
        old = read(path)
        if old["spec"] != spec:
            raise ValueError("Use a new run directory after changing inputs or code")
        if old["status"] == "complete":
            for name in ("smoke", "train"):
                verify(args.run / name, name == "smoke", spec)
            print("Already completed", flush=True)
            return
    jobs = {name: dict(status="pending", log=f"{name}.log") for name in ("smoke", "train")}
    state = dict(pid=os.getpid(), started=time.time(), spec=spec, jobs=jobs, current=None)

    def update(status, **fields):
        now = time.time()
        if state.get("status") != status or state.get("current") != fields.get("current"):
            print(status, fields, flush=True)
        state.update(status=status, updated=now, elapsed=round(now - state["started"], 2), **fields)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)

    try:
        update("waiting_transfer")
        while not predecessor(args.after, spec):
            time.sleep(args.poll)
        update("waiting_lock", transfer_finished=time.time())
        with (ROOT / f".{spec['gpu']}.lock").open("a") as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            if not predecessor(args.after, spec):
                raise RuntimeError("Predecessor changed while acquiring the GPU lock")
            for name, job in jobs.items():
                while (free := free_mib(spec["gpu"])) < MIN_FREE_MIB:
                    update("waiting_memory", current=name, free_mib=free)
                    time.sleep(args.poll)
                if signature(args) != spec:
                    raise ValueError("Inputs or trainer changed while queued")
                cmd = [sys.executable, "-u", str(TRAINER), "--tokens", str(args.tokens),
                       "--run", str(args.run / name)]
                if name == "smoke":
                    cmd.append("--smoke")
                with (args.run / job["log"]).open("ab") as log:
                    # Preserve both locks if the parent exits before the trainer.
                    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT,
                                          pass_fds=(gpu_lock.fileno(), queue_lock.fileno())) as child:
                        job.update(pid=child.pid, status="running", started=time.time())
                        update("running", current=name, free_mib=free)
                        job["returncode"] = child.wait()
                if job["returncode"]:
                    raise RuntimeError(f"{name} exited with {job['returncode']}, see {job['log']}")
                proof = verify(args.run / name, name == "smoke", spec)
                job.update(status="complete", finished=time.time(), steps=proof["steps"], n=proof["n"],
                           peak_reserved_gib=proof["peak_reserved_gib"], retries=proof["retries"],
                           seconds=round(time.time() - job["started"], 2))
                update("running", current=None)
        update("complete", current=None, finished=time.time())
    except BaseException as exc:
        if state["current"]:
            jobs[state["current"]].update(status="failed", finished=time.time())
        update("failed", error=str(exc)[:500], finished=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("after", "tokens", "run"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--poll", type=float, default=10)
    args = parser.parse_args()
    if args.poll <= 0:
        parser.error("--poll must be positive")
    os.umask(0o077)
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, lock)


if __name__ == "__main__":
    main()
