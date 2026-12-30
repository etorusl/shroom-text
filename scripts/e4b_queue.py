"""One-GPU E4B comparison. Verify both smoke pipelines before any full training."""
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
FILES = ("scripts/e4b_queue.py", "scripts/e4b_tokens.py", "scripts/e4b_train.py",
         "scripts/e4b_eval.py", "scripts/train_rag_mix.py", "shroom/backbone.py",
         "shroom/locator.py", "shroom/scoring.py", "shroom/encoder_locator.py",
         "shroom/train.py", "shroom/evaluation.py", "shroom/span_types.py", "shroom/rag_data.py")
DEPENDENCIES = ("scripts/decoder_metrics.py", "scripts/report_rag_transfer.py",
                "scripts/report_guardian_gate.py", "scripts/train_guardian_binary.py",
                "scripts/guardian_gate.py", "scripts/rag_mix_tokens.py",
                "shroom/guardian_binary.py", "shroom/rag_metrics.py")
VARIANTS = ("gru", "encoder")
PARENTS = {"ragtruth": None, "mixed": "ragtruth", "eval": "mixed"}
STAGES = tuple(f"{mode}/{variant}/{stage}" for mode in ("smoke", "full")
               for variant in VARIANTS for stage in PARENTS)
SMOKES = tuple(key for key in STAGES if key.startswith("smoke/"))
TEST_SIZES = {"techqa": 314, "cuad": 510, "trivia": 645}
MIN_FREE_MIB = 60 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, state):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check(record, **expected):
    for k, v in expected.items():
        if k not in record or type(record[k]) is not type(v) or record[k] != v:
            raise ValueError(f"Unexpected {k}: {record.get(k)!r}, expected {v!r}")


def signature(args):
    names = set(FILES)
    names.update(name for name in DEPENDENCIES if (ROOT/name).is_file())
    for folder in ("scripts", "shroom"):
        names.update(str(p.relative_to(ROOT)) for p in (ROOT/folder).glob("e4b*.py"))
    return dict(gpu=args.gpu, root=str(args.root), data=str(args.data), model=str(args.model),
                tokens=digest(args.data/"ready.json"), config=digest(args.model/"config.json"),
                code={name: digest(ROOT/name) for name in sorted(names)})


def probe(gpu):
    output = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=uuid,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=30)
    uuid, free, util = map(str.strip, output.split(","))
    if uuid != gpu:
        raise RuntimeError(f"Expected {gpu}, observed {uuid}")
    return int(free), int(util)


def command(args, key):
    mode, variant, stage = key.split("/")
    script = "scripts/e4b_eval.py" if stage == "eval" else "scripts/e4b_train.py"
    run = args.root/key
    cmd = [script, "--run", str(run), "--model", str(args.model), "--data", str(args.data),
           "--variant", variant]
    if stage != "eval":
        cmd.extend(["--stage", stage])
    if PARENTS[stage]:
        cmd.extend(["--parent", str(run.parent/PARENTS[stage]/"best.pt")])
    if mode == "smoke":
        cmd.append("--smoke")
    return cmd


def verify_eval(run, proof, smoke):
    path = run/"metrics.json"
    metrics = read(path)
    expected = 9 if smoke else sum(TEST_SIZES.values())
    check(proof, n=expected, metrics_sha256=digest(path))
    check(metrics["english"], n=expected)
    counts = {name: metrics[name]["n"] for name in TEST_SIZES}
    if (any(type(n) is not int or n <= 0 for n in counts.values())
            or sum(counts.values()) != expected or (not smoke and counts != TEST_SIZES)):
        raise ValueError(f"Incomplete English evaluation: {counts}")
    return dict(metrics_sha256=proof["metrics_sha256"], counts=counts)


def verify(args, key, jobs):
    mode, variant, stage = key.split("/")
    smoke = mode == "smoke"
    run = args.root/key
    path = run/"complete.json"
    proof = read(path)
    source = None
    if PARENTS[stage]:
        parent = f"{mode}/{variant}/{PARENTS[stage]}"
        job = jobs[parent]
        check(job, status="complete")
        source = digest(args.root/parent/"best.pt")
        check(job["proof"], best_sha256=source,
              complete_sha256=digest(args.root/parent/"complete.json"))
    check(proof, status="complete", stage=stage, variant=variant, smoke=smoke,
          gpu=args.gpu, source=source)
    result = dict(complete_sha256=digest(path), source=source, n=proof["n"])
    if stage == "eval":
        result.update(verify_eval(run, proof, smoke))
    else:
        best = run/"best.pt"
        if not best.stat().st_size or any(type(proof[k]) is not int or proof[k] < 1
                                          for k in ("steps", "n")):
            raise ValueError(f"Empty training result in {run}")
        check(proof, best_sha256=digest(best), reload_verified=True, block_updated=True)
        result.update(best_sha256=proof["best_sha256"], steps=proof["steps"])
    # Both variants must process the same number of examples and optimizer steps.
    if variant == "encoder":
        reference = jobs[f"{mode}/gru/{stage}"]["proof"]
        fields = ("n", "counts") if stage == "eval" else ("n", "steps")
        check(result, **{k: reference[k] for k in fields})
    return result


def run(args, locks):
    spec = signature(args)
    path = args.root/"status.json"
    if path.exists():
        state = read(path)
        check(state, spec=spec)
    else:
        jobs = {k: dict(status="pending", attempts=[], log=str(args.root/(k+".log")))
                for k in STAGES}
        state = dict(spec=spec, gpu=args.gpu, jobs=jobs, created=time.time())
    jobs = state["jobs"]
    state.update(pid=os.getpid(), started=time.time(), smokes_only=args.smokes_only,
                 current=None, error=None, finished=None)

    def update(status, **fields):
        state.update(status=status, updated=time.time(), **fields)
        save(path, state)

    def guard():
        if signature(args) != spec:
            raise RuntimeError("Experiment inputs or code changed")

    def launch(key, job):
        job.update(status="waiting_gpu")
        while True:
            free, util = probe(args.gpu)
            guard()
            if free >= MIN_FREE_MIB and util <= 10:
                break
            update("waiting_gpu", free_mib=free, utilization=util)
            time.sleep(15)
        attempt = dict(started=time.time(), command=command(args, key))
        job["attempts"].append(attempt)
        job.update(status="running")
        update("running", free_mib=free, utilization=util)
        print("START", key, flush=True)
        log = Path(job["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as out:
            print("START", json.dumps(attempt), file=out, flush=True)
            # If the controller is interrupted, the worker still holds both locks.
            child = subprocess.Popen([sys.executable, "-B", "-u", *attempt["command"]],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                                     stderr=subprocess.STDOUT, pass_fds=locks)
            attempt.update(pid=child.pid)
            update("running")
            rc = child.wait()
        attempt.update(finished=time.time(), returncode=rc)
        if rc:
            raise RuntimeError(f"{key} exited with code {rc}, see {log}")

    job = None
    try:
        for key in (SMOKES if args.smokes_only else STAGES):
            job = jobs[key]
            update("checking", current=key)
            guard()
            existing = (args.root/key/"complete.json").exists()
            if existing and not job["attempts"]:
                raise ValueError(f"{key}: completion from outside this queue")
            if not existing:
                if "proof" in job:
                    raise ValueError(f"{key}: completion disappeared")
                launch(key, job)
            proof = verify(args, key, jobs)
            guard()
            if job.get("proof", proof) != proof:
                raise ValueError(f"{key}: verified artifacts changed")
            job.update(status="complete", proof=proof, reused=existing, verified=time.time())
            update("running")
            print("VERIFIED", key, "existing" if existing else "new", flush=True)
        status = "complete" if all(jobs[k]["status"] == "complete" for k in STAGES) else "smokes_complete"
        update(status, current=None, finished=time.time())
        print(status.upper(), flush=True)
    except BaseException as exc:
        if job is not None:
            job.update(status="failed")
        update("failed", error=repr(exc), finished=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--smokes-only", action="store_true")
    args = parser.parse_args()
    if (not re.fullmatch(r"GPU-[A-Za-z0-9-]+", args.gpu)
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu):
        parser.error("CUDA_VISIBLE_DEVICES must match the single GPU UUID supplied with --gpu")
    os.umask(0o077)
    args.root = (ROOT/args.root).resolve()
    args.data = (ROOT/args.data).resolve()
    args.model = ROOT/args.model  # Keep the local model directory and its symlinks intact.
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/".queue.lock").open("a") as queue, (ROOT/f".{args.gpu}.lock").open("a") as gpu:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu, fcntl.LOCK_EX)
        run(args, (queue.fileno(), gpu.fileno()))


if __name__ == "__main__":
    main()
