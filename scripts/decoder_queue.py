"""Run preflights and decoder experiments sequentially on the selected GPU."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("encoder-smoke", "smoke", "mixed", "learned", "base", "encoder-train", "encoder")
FIXED = ["baseline", "gate", "topk", "bio"]
LEARNED = ["learned", "calibrated_5pct"]
TRAIN_FILES = ("scripts/train_encoder_mix.py", "shroom/encoder_locator.py", "scripts/train_rag_mix.py",
               "scripts/train_guardian_binary.py", "scripts/guardian_gate.py", "scripts/rag_mix_tokens.py",
               "scripts/report_guardian_gate.py", "scripts/report_rag_transfer.py", "shroom/locator.py",
               "shroom/scoring.py", "shroom/guardian_binary.py", "shroom/backbone.py", "shroom/train.py")
FILES = TRAIN_FILES + ("scripts/decoder_queue.py", "scripts/run_decoder.py", "scripts/learn_topk.py",
                       "scripts/decoder_inputs.py", "scripts/decoder_metrics.py", "scripts/eval_rag_mix.py",
                       "scripts/rag_transfer_queue.py", "scripts/eval_english_shuffle.py")
ORDERS = {True: "764c81f1511a2cd486123b526569d44ae774e87913235adea3989ba8bf56a9c7",
          False: "6f9be21520dcce18863af258781d8f810adb2f0747c164048d64efe42f16b97d"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(record, **expected):
    for k, v in expected.items():
        if type(record.get(k)) is not type(v) or record[k] != v:
            raise ValueError(f"Unexpected {k}: {record.get(k)!r}, expected {v!r}")


def code():
    return {name: digest(ROOT/name) for name in FILES}


def verify_encoder(root, stage, proof, spec):
    smoke = stage == "encoder-smoke"
    run = root/stage
    points = [7] if smoke else [253, 505, 757, 1009]
    cfg = read(run/"config.json")
    check(cfg, architecture="transformer_encoder", smoke=smoke, gpu=spec["gpu"],
          tokens=spec["tokens"], source=spec["source"], order=ORDERS[smoke],
          code={name:spec["code"][name] for name in TRAIN_FILES},
          n=13 if smoke else 16141, n_dev=13 if smoke else 2129, epochs=1,
          accum=2 if smoke else 16, eval_steps=points, type_loss=False)
    check(proof, **cfg)
    check(proof, encoder_updated=True, reload_verified=True, changed=True, type_mlp_unchanged=True,
          steps=points[-1], best_sha256=digest(run/"best.pt"))
    history = read(run/"history.json")
    if [r["step"] for r in history] != points:
        raise ValueError("Missing validation point")
    best = max(history, key=lambda r: r["dev"]["macro_localization_f1"])
    check(proof, best_step=best["step"], best_dev_macro_f1=best["dev"]["macro_localization_f1"])
    grad = read(run/"gradients.json")["norms"]["encoder"]
    if not (math.isfinite(grad) and grad > 0):
        raise ValueError("Invalid encoder gradient")
    initial = read(run/"initial.json")
    for group in ("lora", "locator", "shared", "encoder", "types", "type_mlp"):
        if not re.fullmatch("[a-f0-9]{64}", initial[group]):
            raise ValueError(f"Invalid initial fingerprint for {group}")
    if not smoke and initial != read(root/"encoder-smoke"/"initial.json"):
        raise ValueError("Different initial weights in encoder train and smoke")
    return {"initial_sha256":digest(run/"initial.json"), "best_sha256":proof["best_sha256"]}


def verify(root, stage, spec):
    path = root/stage/"complete.json"
    proof = read(path)
    if stage.startswith("encoder-"):
        result = verify_encoder(root, stage, proof, spec)
    else:
        modes = {"smoke":FIXED+LEARNED, "encoder":["baseline"], "learned":LEARNED}.get(stage, FIXED)
        models = {"smoke":["base", "mixed", "encoder"], "learned":["mixed"]}.get(stage, [stage])
        metrics = root/stage/"metrics.json"
        check(proof, stage=stage, status="complete", smoke=stage=="smoke", gpu=spec["gpu"],
              modes=modes, models=models, metrics_sha256=digest(metrics))
        if type(proof["n"]) != int or proof["n"] <= 0 or not read(metrics):
            raise ValueError(f"{stage}: empty output")
        result = {"n":proof["n"], "metrics_sha256":proof["metrics_sha256"]}
    return dict(result, complete_sha256=digest(path))


def command(root, stage):
    if stage.startswith("encoder-"):
        return ["scripts/train_encoder_mix.py", "--run", str(root/stage), "--tokens",
                "data/mix-tokens01"] + (["--smoke"] if stage=="encoder-smoke" else [])
    return ["scripts/run_decoder.py", "--root", str(root), "--stage", stage]


def probe(gpu):
    line = subprocess.check_output(["nvidia-smi", "-i", "1",
        "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=30)
    uuid, free, util = map(str.strip, line.split(","))
    if uuid != gpu:
        raise RuntimeError(f"GPU 1 is {uuid}, mask is {gpu}")
    return int(free), int(util)


def run(root, gpu, lock):
    root.mkdir(exist_ok=True, parents=True)
    path = root/"status.json"
    spec = dict(gpu=gpu, code=code(), tokens=digest(ROOT/"data/mix-tokens01/ready.json"),
                source=digest(ROOT/"runs/ragtruth-echo/best.pt"))
    if path.exists():
        state = read(path)
        check(state, spec=spec)
    else:
        jobs = {k:dict(status="pending", attempts=[], log=str(root/f"{k}.log")) for k in STAGES}
        state = dict(spec=spec, gpu=gpu, jobs=jobs, created=time.time())
    state.update(pid=os.getpid(), started=time.time(), error=None, finished=None)

    def update(status, **fields):
        state.update(status=status, updated=time.time(), **fields)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2, allow_nan=False)+"\n")
        temp.replace(path)

    try:
        for stage in STAGES:
            state["current"] = stage
            job = state["jobs"][stage]
            if code() != spec["code"]:
                raise RuntimeError("Code changed during queue")
            existing = (root/stage/"complete.json").exists()
            if "proof" in job and not existing:
                raise ValueError(f"{stage}: completion record disappeared")
            if existing and stage != "encoder-smoke" and not job["attempts"]:
                raise ValueError(f"{stage}: completion record from an unrelated run")
            if not existing:
                job.update(status="waiting_gpu")
                while True:
                    free, util = probe(gpu)
                    if free >= 60*1024 and util <= 10:
                        break
                    update("waiting_gpu", free_mib=free, utilization=util)
                    time.sleep(15)
                if code() != spec["code"]:
                    raise RuntimeError("Code changed while waiting for GPU")
                attempt = dict(started=time.time(), command=command(root, stage))
                job["attempts"].append(attempt)
                job.update(status="running")
                update("running", free_mib=free, utilization=util)
                print("START", stage, flush=True)
                with (root/f"{stage}.log").open("a") as out:
                    print("START", json.dumps(attempt), file=out, flush=True)
                    child = subprocess.Popen([sys.executable, "-B", "-u", *attempt["command"]],
                        stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                        cwd=ROOT, pass_fds=(lock.fileno(),))
                    attempt.update(pid=child.pid)
                    update("running")
                    rc = child.wait()
                attempt.update(finished=time.time(), returncode=rc)
                if rc:
                    raise RuntimeError(f"{stage} exited with code {rc}")
            proof = verify(root, stage, spec)
            if code() != spec["code"] or job.get("proof", proof) != proof:
                raise ValueError(f"{stage}: code or verified artifacts changed")
            job.update(status="complete", proof=proof, reused=existing, verified=time.time())
            update("running")
            print("VERIFIED", stage, "existing" if existing else "new", flush=True)
        update("complete", current=None, finished=time.time())
    except BaseException as e:
        job.update(status="failed")
        update("failed", error=repr(e), finished=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", gpu):
        raise ValueError("Expected one explicit GPU UUID")
    os.umask(0o077)
    with (ROOT/f".{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run((ROOT/args.root).resolve(), gpu, lock)


if __name__ == "__main__":
    main()
