"""Frozen RAGTruth Echo inference on the pinned RAGognize test, without the type MLP."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shroom.rag_data import validate_rag
from shroom.scoring import RAG_CATS, decode, topk_confidence

N = 11124
STEP = 256
WEIGHTS = "a809850c0554009d689df7d6ec6895dccf6d5d38728da4762c4771506fd1afd1"
INPUTS = "97b0c8f1994074c09b844c625f7b8cd113fb6556c96f2f43e7cc8160ca736a58"
FIELDS = ("id", "prompt", "context", "response")
GATES = dict(g_thr=0.5, tau=0.5)
CLEANUP = dict(min_len=3, merge_gap=2)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def for_inference(items):
    return "".join(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False,
                              separators=(",", ":")) + "\n" for r in items).encode()


def store_raw(file, rows):
    # Concatenate without padding. Each id and its character count are checked on read.
    lengths = np.array([len(r["bio"]) for r in rows], dtype=np.int64)
    data = {"ids":np.array([r["id"] for r in rows]), "bounds":np.r_[0, lengths.cumsum()],
            "g":np.array([r["g"] for r in rows], dtype=np.float32)}
    for k in ("p", "bio", "types"):
        dtype = np.uint8 if k == "bio" else np.float32
        data[k] = np.concatenate([np.asarray(r[k], dtype=dtype) for r in rows])
    tmp = file.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(file)


def load_raw(file, items):
    with np.load(file, allow_pickle=False) as archive:
        data = dict(archive)
    expected = np.r_[0, np.cumsum([len(x["response"]) for x in items])]
    if data["ids"].tolist() != [x["id"] for x in items] or not np.array_equal(data["bounds"],expected):
        raise ValueError(f"Bad ID or length in {file}")
    for k, shape in (("p",(expected[-1],)),("bio",(expected[-1],)),("types",(expected[-1],2)),("g",(len(items),))):
        if data[k].shape != shape or not np.isfinite(data[k]).all():
            raise ValueError(f"Invalid {k} in {file}")
    for i, item in enumerate(items):
        a,b = expected[i:i+2]
        yield dict(id=item["id"],g=float(data["g"][i]),
                   **{k:data[k][a:b] for k in ("p","bio","types")})


def untyped(item, raw, *, gated=True, clean=True):
    # Provisional types remain inside decode for the original merge rule only.
    gates = GATES if gated else dict(g_thr=0., tau=0.)
    spans = decode(raw,item["response"],categories=RAG_CATS,postprocess=clean,**gates,**CLEANUP)
    return dict(id=item["id"], g=float(raw["g"]), topk=topk_confidence(raw["p"]),
                labels=[{k:s[k] for k in ("start","end","prob")} for s in spans])


def infer(run, data):
    import torch
    from shroom.evaluation import locate, write_jsonl
    from shroom.train import load, restore
    weights = run/"best.pt"
    if sha(weights)!=WEIGHTS or sha(data)!=INPUTS:
        raise ValueError("Unexpected checkpoint or inference inputs")
    items = validate_rag([json.loads(s) for s in data.read_text().splitlines()],labeled=False)
    if len(items)!=N or any(tuple(r)!=FIELDS for r in items):
        raise ValueError("Expected complete test inputs without gold labels or metadata")
    ck = load(weights)
    cfg = ck["recipe"]
    if cfg["task"]!="rag" or cfg["single"] or ck["epoch"]!=4 or ck["thresholds"]!=GATES:
        raise ValueError("Expected the frozen RAGTruth Echo checkpoint, epoch 4")
    out = run/"ragognize-test"
    shards = out/"parts"
    shards.mkdir(exist_ok=True,parents=True)
    spec = dict(checkpoint=WEIGHTS,inputs=INPUTS,epoch=ck["epoch"],model=cfg["model"],revision=cfg["revision"],
                thresholds=GATES,postprocessing=CLEANUP,mlp=False,n=N,step=STEP)
    specfile = out/"protocol.json"
    if (out/"complete.json").exists():
        raise FileExistsError("Run already complete")
    if specfile.exists():
        if json.loads(specfile.read_text())!=spec:
            raise ValueError("Different partially completed run")
    else:
        if list(shards.glob("*.npz")):
            raise ValueError("Missing protocol for existing shards")
        specfile.write_text(json.dumps(spec,indent=2)+"\n")
    device=torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"])
    ck["classifier"]=None
    bb, head, _ = restore(ck,device)
    t0 = time.monotonic()
    print("Beginning RAGognize test", spec, flush=True)
    for start in range(0,N,STEP):
        batch=items[start:start+STEP]
        part=shards/f"{start:05d}.npz"
        if part.exists():
            list(load_raw(part,batch))
        else:
            rows=locate(bb,head,batch,None,single=False)
            store_raw(part,rows)
        print(f"processed {start+len(batch)}/{N}, elapsed {time.monotonic()-t0:.1f}s",flush=True)
    peak = torch.cuda.max_memory_allocated()/2**30
    del bb, head
    torch.cuda.empty_cache()

    def raws():
        for start in range(0,N,STEP):
            yield from load_raw(shards/f"{start:05d}.npz",items[start:start+STEP])

    # Exact float32 outputs in one file for independent replay.
    pred = out/"predictions.jsonl"
    raw = out/"raw.npz"
    store_raw(raw,list(raws()))
    write_jsonl(pred,(untyped(item,r) for item,r in zip(items,load_raw(raw,items),strict=True)))
    info = dict(**spec, predictions_sha256=sha(pred),raw_sha256=sha(raw),
                gpu=torch.cuda.get_device_name(device),peak_gib=peak,seconds=time.monotonic()-t0)
    (out/"complete.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Completed",info,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data"/"ragognize")
    parser.add_argument("--run",type=Path,default=ROOT/"runs"/"ragtruth-echo")
    parser.add_argument("--prepare",action="store_true",help="Strip all supervision before inference")
    args=parser.parse_args()
    file=args.data/"test-input.jsonl"
    if args.prepare:
        with (args.data/"test.jsonl").open(encoding="utf-8") as f:
            blob=for_inference(map(json.loads,f))
        if hashlib.sha256(blob).hexdigest()!=INPUTS:
            raise ValueError("Unexpected RAGognize test inputs")
        if file.exists() and file.read_bytes()!=blob:
            raise FileExistsError(file)
        file.write_bytes(blob)
        print(file,INPUTS)
        return
    infer(args.run,file)


if __name__=="__main__":
    main()
