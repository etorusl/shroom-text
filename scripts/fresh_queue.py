"""Fresh Transformer on RAGTruth -> mixed fine-tuning -> held-out evaluation."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import decoder_queue as decoder
from scripts.decoder_queue import check, digest, probe, read

FULL = ("ragtruth","train","eval")
SMOKES = tuple("smoke-"+name for name in FULL)
STAGES = SMOKES + FULL
MIX_FILES = (*decoder.TRAIN_FILES,"scripts/train_fresh_mix.py","shroom/fresh_locator.py")
FILES = (*decoder.FILES,"scripts/train_fresh_ragtruth.py","scripts/train_fresh_mix.py",
         "scripts/eval_fresh.py","scripts/fresh_queue.py","shroom/fresh_locator.py","shroom/span_types.py")
TRANSFER = ("lora","locator","shared","encoder","type_mlp","types")


def code():
    return {name:digest(ROOT/name) for name in FILES}


def save(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def command(root, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage}")
    prefix = "smoke-" if stage in SMOKES else ""
    kind = stage.removeprefix(prefix)
    if kind=="ragtruth":
        cmd = ["scripts/train_fresh_ragtruth.py","--run",str(root/stage)]
    elif kind=="train":
        cmd = ["scripts/train_fresh_mix.py","--run",str(root/stage),
               "--parent",str(root/(prefix+"ragtruth")/"best.pt"),"--tokens","data/mix-tokens01"]
    else:
        cmd = ["scripts/eval_fresh.py","--root",str(root)]
    return cmd+(["--smoke"] if prefix else [])


def verify(root, stage, spec):
    run = root/stage
    smoke = stage in SMOKES
    prefix = "smoke-" if smoke else ""
    path = run/"complete.json"
    proof = read(path)
    check(proof,smoke=smoke,gpu=spec["gpu"])
    verified = dict(complete_sha256=digest(path))
    if stage==prefix+"eval":
        metrics = run/"metrics.json"
        train = root/(prefix+"train")
        ck = digest(train/"best.pt")
        origin = digest(root/(prefix+"ragtruth")/"best.pt")
        trained = read(train/"complete.json")
        check(trained,best_sha256=ck,source=origin)
        check(proof,checkpoint=ck,status="complete",metrics_sha256=digest(metrics),
              source=origin,step=trained["best_step"])
        if type(proof["n"]) is not int or proof["n"]<=0 or not read(metrics):
            raise ValueError("Empty evaluation")
        return dict(verified,metrics_sha256=proof["metrics_sha256"],n=proof["n"],checkpoint=ck)

    check(proof,architecture="transformer_encoder",encoder_updated=True,
          reload_verified=True,best_sha256=digest(run/"best.pt"))
    verified.update(best_sha256=proof["best_sha256"])
    if stage==prefix+"ragtruth":
        check(proof,status="complete")
        if type(proof["steps"]) is not int or proof["steps"]<1:
            raise ValueError("No RAGTruth update")
        for key in TRANSFER:
            if not re.fullmatch("[0-9a-f]{64}",proof["transfer"][key]):
                raise ValueError(f"Missing transfer fingerprint for {key}")
        return verified

    source = root/(prefix+"ragtruth")
    parent = read(source/"complete.json")
    check(parent,smoke=smoke,best_sha256=digest(source/"best.pt"))
    points = [7] if smoke else [253,505,757,1009]
    cfg = read(run/"config.json")
    check(cfg,smoke=smoke,gpu=spec["gpu"],tokens=spec["tokens"],source=parent["best_sha256"],
          architecture="transformer_encoder",full_transfer=True,order=decoder.ORDERS[smoke],
          code={k:spec["code"][k] for k in MIX_FILES},n=13 if smoke else 16141,
          n_dev=13 if smoke else 2129,epochs=1,accum=2 if smoke else 16,
          eval_steps=points,type_loss=False)
    check(proof,**cfg)
    check(proof,changed=True,type_mlp_unchanged=True,steps=points[-1],
          initial_sha256=digest(run/"initial.json"))
    history = read(run/"history.json")
    if [r["step"] for r in history]!=points:
        raise ValueError("Incomplete mixed validation")
    best = max(history,key=lambda r:r["dev"]["macro_localization_f1"])
    check(proof,best_step=best["step"],best_dev_macro_f1=best["dev"]["macro_localization_f1"])
    grad = read(run/"gradients.json")["norms"]["encoder"]
    if not math.isfinite(grad) or grad<=0:
        raise ValueError("No mixed encoder gradient")
    # Compare each run to its own selected RAGTruth checkpoint, including the encoder.
    check(read(run/"initial.json"),**{k:parent["transfer"][k] for k in TRANSFER})
    return dict(verified,initial_sha256=digest(run/"initial.json"),source=parent["best_sha256"])


def parent_state(parent, gpu):
    state = read(parent/"status.json")
    check(state,gpu=gpu)
    if state["status"] not in ("running","waiting_gpu","paused","complete"):
        raise RuntimeError(f"Decoder queue is not healthy: {state['status']}")
    return state


def verify_parent(parent, gpu):
    state = parent_state(parent,gpu)
    check(state,status="complete")
    check(state["spec"],gpu=gpu,code=decoder.code())
    for name in decoder.STAGES:
        check(state["jobs"][name],status="complete",proof=decoder.verify(parent,name,state["spec"]))
    return digest(parent/"status.json")


def wait_parent(root,parent,gpu):
    # This file is separate so a queued full invocation cannot clobber running smoke proofs.
    path = root/"wait.json"
    while True:
        try:
            state = parent_state(parent,gpu)
        except Exception as exc:
            save(path,dict(status="failed",pid=os.getpid(),error=repr(exc),updated=time.time()))
            raise
        done = state["status"]=="complete"
        save(path,dict(status="waiting_lock" if done else "waiting_parent",pid=os.getpid(),
                       parent=str(parent),parent_status=state["status"],
                       current=state.get("current"),updated=time.time()))
        if done:
            return
        time.sleep(15)


@contextmanager
def gpu_lock(gpu, fd=None):
    """Use a normal flock or borrow the controller's already exclusive open file description."""
    path = ROOT/f".{gpu}.lock"
    if fd is None:
        with path.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            yield lock
        return
    if not os.path.samestat(path.stat(),os.fstat(fd)):
        raise ValueError("Inherited lock is for a different GPU")
    with path.open("a") as other:
        try:
            fcntl.flock(other,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError("Expected an existing exclusive GPU lock")
    # A separate open of an already locked file cannot obtain the exclusive lock.
    # Do not unlock on exit. The controller retains its copy.
    with os.fdopen(os.dup(fd),"a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield lock


def run(root, parent, gpu, lock, smokes_only=False):
    root.mkdir(exist_ok=True,parents=True)
    spec = dict(gpu=gpu,parent=str(parent),code=code(),
                tokens=digest(ROOT/"data/mix-tokens01/ready.json"))
    path = root/"status.json"
    if path.exists():
        state = read(path)
        check(state,spec=spec)
    else:
        jobs = {k:dict(status="pending",attempts=[],log=str(root/(k+".log"))) for k in STAGES}
        state = dict(spec=spec,gpu=gpu,jobs=jobs,created=time.time())
    state.update(pid=os.getpid(),started=time.time(),current=None,smokes_only=smokes_only,
                 error=None,finished=None)

    def update(status, **fields):
        state.update(status=status,updated=time.time(),**fields)
        save(path,state)

    def guard():
        if code()!=spec["code"] or digest(ROOT/"data/mix-tokens01/ready.json")!=spec["tokens"]:
            raise RuntimeError("Experiment inputs changed while queued")
        if smokes_only:
            parent_state(parent,gpu)
        elif digest(parent/"status.json")!=state["parent_sha256"]:
            raise RuntimeError("Decoder queue changed after verification")

    job = None
    try:
        if not smokes_only:
            parent_sha = verify_parent(parent,gpu)
            if state.get("parent_sha256",parent_sha)!=parent_sha:
                raise RuntimeError("Parent completion proof changed")
            state["parent_sha256"] = parent_sha
        for stage in (SMOKES if smokes_only else STAGES):
            job = state["jobs"][stage]
            update("checking",current=stage)
            guard()
            existing = (root/stage/"complete.json").exists()
            if "proof" in job and not existing:
                raise ValueError(f"{stage}: completion record disappeared")
            if existing and not job["attempts"]:
                raise ValueError(f"{stage}: completion from outside this queue")
            if not existing:
                job.update(status="waiting_gpu")
                while True:
                    free,util = probe(gpu)
                    if free>=60*1024 and util<=10:
                        break
                    update("waiting_gpu",free_mib=free,utilization=util)
                    time.sleep(15)
                    guard()
                guard()
                attempt = dict(started=time.time(),command=command(root,stage))
                job["attempts"].append(attempt)
                job.update(status="running")
                update("running",free_mib=free,utilization=util)
                print("START",stage,flush=True)
                with Path(job["log"]).open("a") as out:
                    print("START",json.dumps(attempt),file=out,flush=True)
                    child = subprocess.Popen([sys.executable,"-B","-u",*attempt["command"]],
                        stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                        cwd=ROOT,pass_fds=(lock.fileno(),))
                    attempt.update(pid=child.pid)
                    update("running")
                    rc = child.wait()
                attempt.update(finished=time.time(),returncode=rc)
                if rc:
                    raise RuntimeError(f"{stage} exited with code {rc}")
            proof = verify(root,stage,spec)
            guard()
            if job.get("proof",proof)!=proof:
                raise ValueError(f"{stage}: verified artifacts changed")
            job.update(status="complete",proof=proof,reused=existing,verified=time.time())
            update("running")
            print("VERIFIED",stage,"existing" if existing else "new",flush=True)
        status = "complete" if all(state["jobs"][k]["status"]=="complete" for k in STAGES) else "smokes_complete"
        update(status,current=None,finished=time.time())
        print(status.upper(),flush=True)
    except BaseException as exc:
        if job is not None:
            job.update(status="failed")
        update("failed",error=repr(exc),finished=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--smokes-only",action="store_true")
    parser.add_argument("--lock-fd",type=int)
    args = parser.parse_args()
    if args.lock_fd is not None and (not args.smokes_only or args.lock_fd<3):
        parser.error("--lock-fd requires --smokes-only and an inherited descriptor >= 3")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not re.fullmatch(r"GPU-[A-Za-z0-9-]+",gpu):
        raise ValueError("Expected one explicit GPU UUID")
    os.umask(0o077)
    root,parent = (ROOT/args.root).resolve(),(ROOT/args.parent).resolve()
    if root==parent:
        raise ValueError("Use a separate fresh run directory")
    root.mkdir(exist_ok=True,parents=True)
    if not args.smokes_only:
        wait_parent(root,parent,gpu)
    with gpu_lock(gpu,args.lock_fd) as lock:
        if not args.smokes_only:
            save(root/"wait.json",dict(status="acquired",pid=os.getpid(),updated=time.time()))
        run(root,parent,gpu,lock,args.smokes_only)


if __name__=="__main__":
    main()
