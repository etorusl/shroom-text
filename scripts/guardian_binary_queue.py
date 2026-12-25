"""Run transfer then scratch on one GPU. A full queue requires a matching smoke queue."""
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


ORDER = ("transfer", "scratch")
TRAINER = Path("scripts/train_guardian_binary.py")
HEAD = Path("shroom/guardian_binary.py")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(args):
    return dict(gpu=args.gpu, order=list(ORDER), tokens=sha(args.tokens / "ready.json"),
                trainer=sha(TRAINER), runner=sha(Path(__file__)), head=sha(HEAD))


def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)


def verify(directory, name, spec, smoke, first):
    path = directory / name / "complete.json"
    result = json.loads(path.read_text())
    if (result.get("init") != name or result.get("smoke") is not smoke
            or result.get("tokens") != spec["tokens"] or result.get("gpu") != spec["gpu"]
            or type(result.get("steps")) is not int or result["steps"] < 1
            or result.get("changed") is not True):
        raise ValueError(f"{path} does not confirm the requested training run")
    for key in ("model_init", "mlp_init", "order"):
        if not re.fullmatch(r"[a-f0-9]{64}", result.get(key, "")):
            raise ValueError(f"Invalid {key} in {path}")
    if first is not None:
        if (result["model_init"] == first["model_init"] or result["mlp_init"] != first["mlp_init"]
                or result["order"] != first["order"]):
            raise ValueError("Expected distinct initial adapters, identical MLP and training order")
    return result


def verify_smoke(directory, spec):
    proof = json.loads((directory / "status.json").read_text())
    if (proof["status"] != "complete" or proof["spec"] != spec or proof["smoke"] is not True
            or [job["init"] for job in proof["jobs"]] != list(ORDER)):
        raise ValueError("Smoke queue incomplete or code, GPU, tokens or order changed")
    first = None
    for job in proof["jobs"]:
        name = job["init"]
        if (job["status"] != "complete" or job["returncode"] != 0
                or job["complete_sha256"] != sha(directory / name / "complete.json")):
            raise ValueError(f"Invalid smoke record for {name}")
        first = verify(directory, name, spec, True, first)


def run(args, lock):
    spec = signature(args)
    if not args.smoke:
        verify_smoke(args.smoke_proof, spec)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / "status.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["spec"] != spec or old["smoke"] is not args.smoke:
            raise ValueError("Refusing to reuse a directory with different queue settings")
    jobs = [dict(init=name, status="pending", log=f"{name}.log") for name in ORDER]
    state = dict(status="running", pid=os.getpid(), spec=spec, smoke=args.smoke,
                 smoke_proof=str(args.smoke_proof) if args.smoke_proof else None,
                 started=time.time(), jobs=jobs)
    save(path, state)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu)
    first = None
    try:
        for job in jobs:
            name = job["init"]
            if signature(args) != spec:
                raise ValueError("Code or token manifest changed during execution")
            cmd = [sys.executable, "-u", str(TRAINER), "--tokens", str(args.tokens),
                   "--run", str(args.out / name), "--init", name]
            if args.smoke:
                cmd.append("--smoke")
            with (args.out / job["log"]).open("ab") as log:
                # The child keeps the exclusive GPU lock if the parent is interrupted.
                with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      env=env, pass_fds=(lock.fileno(),)) as child:
                    job.update(status="running", started=time.time(), pid=child.pid)
                    save(path, state)
                    print(f"{name} started pid={child.pid}", flush=True)
                    job["returncode"] = child.wait()
            if job["returncode"]:
                raise RuntimeError(f"{name} exited with {job['returncode']}, see {job['log']}")
            result = verify(args.out, name, spec, args.smoke, first)
            if name == ORDER[0]:
                first = result
            job.update(status="complete", finished=time.time(), steps=result["steps"],
                       complete_sha256=sha(args.out / name / "complete.json"))
            save(path, state)
            print(f"{name} completed steps={result['steps']}", flush=True)
    except BaseException as exc:
        job.update(status="failed", finished=time.time())
        state.update(status="failed", finished=time.time(), error=str(exc))
        save(path, state)
        raise
    state.update(status="complete", finished=time.time())
    save(path, state)
    print("Queue complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--smoke-proof", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", args.gpu):
        parser.error("Expected a single GPU UUID")
    os.umask(0o077)
    with Path(f".{args.gpu}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"{args.gpu} already has an active queue")
        run(args, lock)


if __name__ == "__main__":
    main()
