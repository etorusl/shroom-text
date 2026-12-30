"""Continue the pinned Mixed run at its first unfinished validation on a new H100.

Keep config.json and the optimizer checkpoint byte-identical on arrival. The gpu
in the source config records the original run. status.json records the actual
execution device. The unmodified trainer still checks the visible CUDA device.
"""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_mixed_curve as curve
from scripts.smoke_mixed_migration import LAST_SHA, NEXT_SHA, STEP

TRAINER_SHA = "8aa7ba2c9f1153fbd1a72c6d85c651e8b96a26c9b733c6f31676a50dbf892fc5"
CURVE_SHA = "1c7e6f26df71a9c3cfe94cfc33bb29c03ce56a4415b308d4857841607877dea5"
BEST_SHA = "522d94fe884f10aa0629e60ce917dc7b4f44822d762d5efb8c7ab455d9b31a90"
digest, read = curve.mix.digest, curve.read


def check_smoke(proof, target):
    expected = dict(source_step=STEP, step=STEP+1, checkpoint_sha256=LAST_SHA,
                    group_sha256=NEXT_SHA, gpu=target, changed=True, saved_weights=False,
                    rng_restored=True, n=16, epoch=3, epoch_count_before=4048, adamw_states=208,
                    dev_verified=10, rates=list(curve.RATES), torch=str(torch.__version__))
    if any(proof.get(k) != v for k,v in expected.items()):
        raise ValueError("Unexpected smoke result or different environment")


def check_device(target):
    fields = subprocess.check_output(["nvidia-smi", "-i", "0",
        "--query-gpu=uuid,name,memory.free,utilization.gpu","--format=csv,noheader,nounits"],
        text=True, timeout=30).strip().split(", ")
    if fields[0] != target or "H100" not in fields[1]:
        raise ValueError("Expected the selected physical H100 at index 0")
    return int(fields[2]), int(fields[3])


def check_origin(folder,source,target):
    config = read(folder/"train/config.json")
    smoke = read(folder/"restore-smoke-2271.json")
    check_smoke(smoke,target)
    if (source == target or config["gpu"] != source or config["smoke"]
            or config["code"]["train_mixed_curve.py"] != TRAINER_SHA
            or digest(Path(curve.__file__)) != TRAINER_SHA
            or config["evaluation_steps"] != list(curve.schedule(False))):
        raise ValueError("Different source trainer, GPU or evaluation plan")
    checkpoint = folder/"train/last.pt"
    archive = folder/"origin-2271"
    if not archive.exists():
        archive.mkdir(mode=0o700)
    for name,expected in [("last.pt",LAST_SHA),("curve.json",CURVE_SHA),("best.pt",BEST_SHA)]:
        path = archive/name
        if not path.exists():
            if digest(folder/"train"/name) != expected:
                raise ValueError(f"Bad migration input {name}")
            # The trainer replaces weights/metrics atomically, retaining this snapshot.
            os.link(folder/"train"/name, path)
        if digest(path) != expected:
            raise ValueError(f"Unexpected original {name}")
    if not checkpoint.is_file():
        raise ValueError("Missing resume checkpoint")
    checkpoint_sha = digest(checkpoint)
    if checkpoint_sha != LAST_SHA and not (folder/"migration.json").is_file():
        raise ValueError("No previous run on this GPU")
    state = curve.load(checkpoint)
    if (state["config"] != config or not STEP <= state["step"] <= curve.END
            or [x["step"] for x in state["history"] if "curve" in x][:4] != list(curve.schedule(False))[:4]):
        raise ValueError("Bad resume state")
    curve.check_optim(state["optimizer"],state["step"])
    return state["step"],checkpoint_sha


def run(folder, target):
    source = read(curve.d.MIX/"config.json")["gpu"]
    step,checkpoint_sha = check_origin(folder,source,target)
    stamp = dict(source_step=STEP,source_sha256=LAST_SHA,source_gpu=source,gpu=target,
                 trainer=TRAINER_SHA,torch=str(torch.__version__),launcher=digest(Path(__file__)))
    marker = folder/"migration.json"
    if marker.is_file() and read(marker) != stamp:
        raise ValueError("Migration configuration changed")
    curve.write(marker,stamp)
    status = dict(spec=stamp,pid=os.getpid(),start_step=step,start_sha256=checkpoint_sha,
                  started=time.time(),current="train",end=curve.END)
    def update(phase, **fields):
        status.update(status=phase,updated=time.time(),**fields)
        curve.write(folder/"status.json",status)
        print(phase,fields,flush=True)
    try:
        if shutil.disk_usage(folder).free < 5*2**30:
            raise RuntimeError("Less than 5 GiB free")
        while True:
            free, busy = check_device(target)
            if free >= 62000 and busy <= 15:
                break
            update("waiting_gpu",free_mib=free,busy=busy)
            time.sleep(20)
        update("running",free_mib=free)
        # The legacy function verifies the epoch-1 snapshot against its producing GPU.
        # Only adapt that provenance lookup, leaving allocation, optimizer, RNG,
        # input hashes, evaluation, weights and all device checks in main unchanged.
        original = curve.input_state
        def verified_origin(active):
            if active != target:
                raise ValueError("Execution GPU changed")
            return original(source)
        curve.input_state = verified_origin
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
                curve.main(folder/"train",False,False)
        finally:
            curve.input_state = original
        proof = read(folder/"train/complete.json")
        if not (proof["resumed"] and proof["step"]==curve.END and proof["evaluations"]==12
                and proof["epoch"]==4 and proof["best_sha256"]==digest(folder/"train/best.pt")):
            raise RuntimeError("Incomplete continuation")
        update("complete",current=None,best_step=proof["best_step"],finished=time.time())
    except BaseException as e:
        update("failed",reason=str(e)[:320])
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True,help="Directory containing train/ and the smoke proof")
    args=parser.parse_args()
    folder=args.run.resolve()
    target=os.environ["CUDA_VISIBLE_DEVICES"]
    if not (target.startswith("GPU-") and all(c.isalnum() or c=="-" for c in target)):
        parser.error("Select exactly one GPU by UUID")
    os.umask(0o077)
    with (folder/".queue.lock").open("a") as job,(ROOT/f".{target}.lock").open("a") as device:
        for fp in (job,device):
            fcntl.flock(fp,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(folder,target)
