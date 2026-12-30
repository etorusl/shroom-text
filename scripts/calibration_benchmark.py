"""Sensitivity check with the same methods but only the three v1.1 validation sources."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import calibration_queue as q

VALIDATION_IDS = "cd4ae02926ced88e5fa57854693bbb8ea55f97dbe2b9f080ffdf68536c5d9063"


def subset(dev):
    rows = [r for r in dev if r["dataset"] in q.inp.ENGLISH]
    fingerprint = hashlib.sha256("\n".join(sorted(r["id"] for r in rows)).encode()).hexdigest()
    if len(rows)!=1122 or sum(r["gold"] for r in rows)!=305 or fingerprint!=VALIDATION_IDS:
        raise ValueError("Incompatible benchmark validation cohort")
    return rows


def run(root):
    features = root/"features"
    scripts = {**q.code(), "calibration_benchmark":q.sha(Path(__file__))}
    proof = q.read(root/"smoke/complete.json")
    if proof["code"]!=q.code() or not proof["smoke"] or list(proof["results"])!=list(q.methods.METHODS):
        raise ValueError("Missing or incompatible primary smoke")
    full_dev = q.dev_rows()
    dev = subset(full_dev)
    sets, test = q.test_data()
    if set(r["id"] for r in dev).intersection(r["id"] for rows in sets.values() for r in rows):
        raise ValueError("Overlapping answers")
    for smoke in (True, False):
        out = root/("benchmark-smoke" if smoke else "benchmark")
        out.mkdir(exist_ok=True,parents=True)
        status = dict(status="starting",start=time.time(),pid=os.getpid(),smoke=smoke,
                      cohort="v1.1 validation sensitivity",code=scripts,validation_ids_sha256=VALIDATION_IDS,
                      jobs={name:"pending" for name in q.methods.METHODS})
        def save(phase):
            status.update(status=phase,updated=time.time())
            q.dump(out/"status.json",status)
        save("preflight")
        results = {}
        try:
            extra = None
            rows = dev
            if smoke:
                extra = q.extra_features(features,"smoke",full_dev)
                rows = [r for r in dev if r["id"] in extra]
            for m in q.methods.METHODS:
                status["current"] = m
                if m.startswith("mlp") and extra is None:
                    while not (features/"full.ok.json").exists():
                        if (features/"failed.json").exists() or time.time()-status["start"]>10800:
                            raise RuntimeError("Feature recovery failed or timed out")
                        save("waiting_full_features")
                        time.sleep(5)
                    extra = q.extra_features(features,"full",full_dev)
                if q.code()!=proof["code"] or q.sha(Path(__file__))!=scripts["calibration_benchmark"]:
                    raise ValueError("Changed scripts")
                status["jobs"][m] = "running"
                save("running")
                results[m] = q.job(m, rows, extra, sets, test, out/m, smoke)
                print("VERIFIED", "smoke" if smoke else "validation",len(rows),m,
                      results[m]["response"]["tp"],results[m]["response"]["fp"],flush=True)
                status["jobs"][m] = "complete"
            q.dump(out/"complete.json",dict(code=scripts,smoke=smoke,results=results,
                   checkpoint=q.CHECKPOINT,validation_ids_sha256=VALIDATION_IDS,elapsed=time.time()-status["start"]))
            save("complete")
        except Exception as exc:
            status["error"] = repr(exc)
            save("failed")
            raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    args=p.parse_args()
    q.torch.set_num_threads(1)
    with (args.root/".benchmark.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.root)
