"""Fit nine operating rules on grouped Mixed dev only, then replay frozen English predictions."""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import calibration_methods as methods
from scripts import calibration_report as metrics
from scripts import calibration_selection as selection
from scripts import decoder_inputs as inp
from scripts import learn_topk

MIXED = ROOT/"runs/decoder-01/mixed"
DEV = ROOT/"runs/decoder-01/learned/dev_features.json"
DEV_SHA = "661b291a96f85a71bf9fbd7f736b9cac0b7f8cabf4eb7c0037748d08723011fa"
CHECKPOINT = "d85849cae8341648778f3fa8f6885db6045def3fbbaf5f6442c62a524aa32984"
SIZES = dict(techqa=314,cuad=510,trivia=645,move=200,natural=120)
FILES = ("calibration_features", "calibration_queue", "calibration_methods", "calibration_selection",
         "calibration_report", "decoder_metrics", "decoder_inputs", "learn_topk", "run_decoder",
         "report_guardian_gate", "report_rag_transfer")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def vector(p, extra=None):
    f = p["features"]
    if len(f)!=8 or abs(f[6]-p["topk"])>1e-8:
        raise ValueError("Invalid cached top-k scores")
    row = [p["g"], p["topk"], f[5], f[7], f[0]]
    # The first seven rules consume only g and top-k. Never fit the MLP on a partial cache.
    if extra is None:
        return row + [0.]*4
    if extra["chars"] <= 0 or extra["context_tokens"] <= 0:
        raise ValueError("Invalid lengths")
    return row + [extra["mean_p"],extra["std_p"],math.log1p(extra["chars"]),
                  math.log1p(extra["context_tokens"])]


def dev_rows():
    if sha(DEV)!=DEV_SHA:
        raise ValueError("Changed mixed dev feature cache")
    rows = read(DEV)
    groups = inp.group_ids(ROOT/"data/mix01/dev.jsonl",ROOT/"data/mix-tokens01/ready.json")
    with (ROOT/"data/mix01/dev.jsonl").open(encoding="utf-8") as f:
        targets = {r["id"]:bool(r["labels"]) for r in map(json.loads,f)}
    if (len(rows)!=2129 or len(set(r["id"] for r in rows))!=len(rows)
            or sum(r["gold"] for r in rows)!=613 or len(groups)!=len(rows)):
        raise ValueError("Incorrect dev cohort")
    for r in rows:
        if (r["split"]!="dev" or r["group"]!=groups[r["id"]] or targets[r["id"]]!=r["gold"]
                or r["id"].partition(":")[0]!=r["dataset"]):
            raise ValueError("Inconsistent dev row")
    return rows


def extra_features(folder, stage, dev):
    file = folder/(stage+".json")
    proof = read(folder/(stage+".ok.json"))
    if (proof["checkpoint"]!=CHECKPOINT or proof["sha256"]!=sha(file)
            or proof["cached_sha256"]!=DEV_SHA or proof["longest"]!=62942):
        raise ValueError("Incomplete feature extraction")
    extra = {r["id"]:r for r in read(file)}
    if (proof["n"]!=len(extra) or len(extra)!=(110 if stage=="smoke" else 2129)
            or not set(extra).issubset({r["id"] for r in dev})):
        raise ValueError("Wrong dev feature membership")
    for r in dev:
        x = extra.get(r["id"])
        if x and (x["checkpoint"]!=CHECKPOINT or bool(x["bio_spans"])!=r["has_bio"]):
            raise ValueError("Unmatched dev predictions")
    return extra


def test_data():
    proof = read(MIXED/"complete.json")
    if (proof["checkpoints"]["mixed"]!=CHECKPOINT or proof["status"]!="complete"
            or proof["smoke"] or proof["n"]!=sum(SIZES.values())
            or proof["metrics_sha256"]!=sha(MIXED/"metrics.json")):
        raise ValueError("Incomplete test cache")
    sets, features = {}, {}
    for name,(rows,lens) in inp.datasets(ROOT/"data/transfer01",False).items():
        folder = MIXED/"mixed"
        stamp = read(folder/(name+".json"))
        clean, raw = folder/(name+".jsonl"), folder/(name+".raw.jsonl.gz")
        if (stamp["checkpoint"]!=CHECKPOINT or not stamp["replay"] or sha(raw)!=stamp["raw_sha256"]
                or sha(clean)!=stamp["sha256"] or stamp["sha256"]!=proof["files"]["mixed"][name]
                or len(rows)!=SIZES[name]):
            raise ValueError(f"{name} cache mismatch")
        feats = []
        with clean.open(encoding="utf-8") as f, gzip.open(raw,"rt",encoding="utf-8") as z:
            for r, c, data in zip(rows,map(json.loads,f),map(json.loads,z),strict=True):
                key = r["id"]
                p = np.asarray(data["p"],dtype=float)
                if (key!=c["id"] or key!=data["id"] or len(p)!=len(r["response"])
                        or data["g"]!=c["g"] or lens[key][1]!=c["tokens"]
                        or not np.allclose(learn_topk.features(p),c["features"],rtol=0,atol=1e-8)):
                    raise ValueError("Feature alignment error for "+key)
                r["bio_spans"] = c["bio_spans"]
                feats.append(vector(c,dict(mean_p=float(p.mean()),std_p=float(p.std()),
                                           chars=len(p),context_tokens=lens[key][2])))
        features[name] = np.asarray(feats)
        sets[name] = rows
    if set(sets)!=set(SIZES):
        raise ValueError("Missing tests")
    return sets,features


def verify_baseline(results):
    ref = read(MIXED/"metrics.json")["mixed"]["baseline"]
    for name in (*SIZES, "english"):
        for metric in ("response","localization","char","relocation"):
            if metric in ref[name]:
                for field,v in ref[name][metric].items():
                    got = results[name][metric][field]
                    if (not math.isclose(got,v,abs_tol=1e-10) if type(v) is float else got!=v):
                        raise ValueError(f"Different baseline {name}/{metric}/{field}")
    e = results["english"]
    if (e["response"]["tp"], e["response"]["fp"], e["localization"]["answer_hits"])!=(249,94,247):
        raise ValueError("Frozen benchmark mismatch")


def job(method, dev, extra, sets, test, out, smoke):
    out.mkdir(exist_ok=True,parents=True)
    if method.startswith("mlp") and (extra is None or any(r["id"] not in extra for r in dev)):
        raise ValueError("MLP requires complete dev features")
    X = np.asarray([vector(r,extra[r["id"]] if extra is not None else None) for r in dev])
    y = np.asarray([r["gold"] for r in dev],dtype=int)
    eligible = np.asarray([r["has_bio"] for r in dev],dtype=bool)
    groups = np.asarray([r["group"] for r in dev])
    sources = np.asarray([r["dataset"] for r in dev])
    state, policy, diagnostics = selection.select(method,X,y,eligible,groups,sources,smoke=smoke)
    artifact = dict(state=state, policy=policy, features=list(methods.FEATURES),
                    diagnostic_score="min(g,topk)" if method in ("baseline","grid") else "fitted",
                    checkpoint=CHECKPOINT,smoke=smoke,n_dev=len(y),dev_sha256=DEV_SHA)
    dump(out/"model.json",artifact)
    restored = read(out/"model.json")
    if (restored!=artifact or state["n_fit"]!=len(y)
            or not np.array_equal(methods.predict(state,X),methods.predict(restored["state"],X))):
        raise ValueError("Calibration parameter reload failed")
    dump(out/"selection.json",diagnostics)
    probabilities = {name:methods.predict(restored["state"],x) for name,x in test.items()}
    accepted = {name:selection.decide(restored["policy"],x,probabilities[name]) for name,x in test.items()}
    report = metrics.report(sets, probabilities, accepted)
    if method=="baseline":
        verify_baseline(report)
    dump(out/"metrics.json",report)
    dest = out/"decisions.jsonl"
    with dest.with_suffix(".tmp").open("w") as f:
        for name,rows in sets.items():
            for r,s,yes in zip(rows,probabilities[name],accepted[name],strict=True):
                print(json.dumps(dict(id=r["id"],suite=name,score=float(s),accepted=bool(yes),
                      flagged=bool(yes and r["bio_spans"])),allow_nan=False),file=f)
    dest.with_suffix(".tmp").replace(dest)
    if sum(1 for _ in dest.open())!=sum(SIZES.values()):
        raise ValueError("Incomplete results")
    files = ("model.json", "selection.json", "metrics.json", "decisions.jsonl")
    e = report["english"]
    result = dict(method=method,status="complete",smoke=smoke,n_dev=len(dev),policy=policy,
        dev=diagnostics["response"],response=e["response"],sentence_f1=e["localization"]["f1"],
        hit_recall=e["hit_recall"],calibration={k:e["calibration"][k] for k in ("brier","nll","ece","auroc")},
        bio_ceiling=e["diagnostics"]["bio_recall_ceiling"],
        natural=report["natural"]["relocation"],move=report["move"]["relocation"],
        files={name:sha(out/name) for name in files})
    dump(out/"complete.json",result)
    return result


def code():
    return {f:sha(ROOT/"scripts"/(f+".py")) for f in FILES}


def run(root, smoke):
    out = root/("smoke" if smoke else "full")
    out.mkdir(exist_ok=True,parents=True)
    features = root/"features"
    status = dict(status="preflight",pid=os.getpid(),start=time.time(),smoke=smoke,
                  checkpoint=CHECKPOINT,code=code(),jobs={m:"pending" for m in methods.METHODS})
    def save(phase):
        status.update(status=phase,updated=time.time())
        dump(out/"status.json",status)
    def wait_for(stage):
        start = time.monotonic()
        while not (features/(stage+".ok.json")).exists():
            if (features/"failed.json").exists():
                raise RuntimeError(read(features/"failed.json"))
            if time.monotonic()-start>3*3600:
                raise TimeoutError("Feature extraction did not finish")
            save("waiting_"+stage+"_features")
            time.sleep(5)
    try:
        save("preflight")
        if not smoke:
            proof = read(root/"smoke/complete.json")
            if (proof["code"]!=status["code"] or not proof["smoke"]
                    or list(proof["results"])!=list(methods.METHODS)
                    or any(j["status"]!="complete" for j in proof["results"].values())):
                raise ValueError("Run all nine smokes with matching code first")
        dev = dev_rows()
        sets,test = test_data()
        dev_ids = {r["id"] for r in dev}
        if any(dev_ids.intersection(r["id"] for r in sets[s]) for s in sets):
            raise ValueError("Test leakage")
        extra = None
        if smoke:
            wait_for("smoke")
            extra = extra_features(features,"smoke",dev)
            dev = [r for r in dev if r["id"] in extra]
        print("PREFLIGHT_OK", len(dev), dict(Counter(r["dataset"] for r in dev)),SIZES,flush=True)
        results = {}
        for method in methods.METHODS:
            status["current"] = method
            if method.startswith("mlp") and extra is None:
                wait_for("full")
                extra = extra_features(features,"full",dev)
            if code()!=status["code"]:
                raise RuntimeError("Code changed since preflight")
            status["jobs"][method] = "running"
            save("running")
            result = job(method,dev,extra,sets,test,out/method,smoke)
            results[method] = result
            print("VERIFIED",method,"responses",result["response"]["tp"],result["response"]["fp"],flush=True)
            status["jobs"][method] = "complete"
            save("running")
        dump(out/"complete.json",dict(code=status["code"],smoke=smoke,results=results,
                                      checkpoint=CHECKPOINT,elapsed=time.time()-status["start"]))
        save("complete")
        print("DONE",len(results),flush=True)
    except Exception as exc:
        status["error"] = repr(exc)
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with (args.root/".queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.root,args.smoke)
