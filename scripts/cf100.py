"""Validate the fixed 100 synthetic pairs, add same-meaning controls and run inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shroom.rag_data import validate_rag

KINDS = ("dates", "quantities", "places", "people", "polarity")
VARIANTS = ("supported", "edited", "paraphrase")
KEYS = set("question answer target lead evidence paraphrase tail replacement".split())
WEIGHTS_SHA256 = "a809850c0554009d689df7d6ec6895dccf6d5d38728da4762c4771506fd1afd1"


def check(r, number):
    if set(r) != KEYS or any(not isinstance(s, str) or s.strip()!=s or "\n" in s for s in r.values()):
        raise ValueError("Invalid fixture fields")
    if any(not r[k] for k in KEYS-{"replacement"}):
        raise ValueError("Missing input")
    t, e, p, new = (r[k] for k in ("target", "evidence", "paraphrase", "replacement"))
    if e == p or len(t)<3:
        raise ValueError("Need distinct paraphrase and a span of at least three characters")
    for field,n in (("answer",1),("evidence",1),("paraphrase",1),("question",0),
                    ("lead",0),("tail",number%2),("replacement",0)):
        if r[field].casefold().count(t.casefold()) != n or r[field].count(t) != n:
            raise ValueError(f"{field} should contain {t!r} {n} times")
    if bool(new) != (number<=10):
        raise ValueError("Expected 10 replacements followed by 10 removals")
    if new:
        left,right=e.split(t)
        if not (new.startswith(left) and new.endswith(right) and len(new)>len(left)+len(right)):
            raise ValueError("Only the target may change in a contradiction")


def build(folder=ROOT/"fixtures"/"counterfactual"):
    records=[]
    for kind in KINDS:
        lines=(folder/f"{kind}.jsonl").read_text(encoding="utf-8").splitlines()
        if len(lines)!=20:
            raise ValueError(f"Expected 20 items for {kind}")
        for number,line in enumerate(lines,1):
            source=f"{kind}-{number:02d}"
            r=json.loads(line)
            try:
                check(r,number)
            except ValueError as exc:
                raise ValueError(f"{source}: {exc}") from exc
            t=r["target"]
            a=r["answer"].index(t)
            cat="contradiction" if r["replacement"] else "unsupported"
            gold=dict(start=a,end=a+len(t),text=t,label=cat,prob=1.0)
            for variant,field in zip(VARIANTS,("evidence","replacement","paraphrase"),strict=True):
                text=" ".join(part for part in (r["lead"],r[field],r["tail"]) if part)
                # Same passage format as the RAGTruth preparation. Never send variant metadata.
                records.append(dict(id=source+"-"+variant,context="passage 1:"+text,
                    prompt=r["question"],response=r["answer"],labels=[gold] if variant=="edited" else [],
                    meta=dict(source_id=source,kind=kind,variant=variant,edit=cat,
                              other_mention=bool(number%2))))
    for field,n in (("prompt",100),("response",100),("context",300)):
        if len(set(r[field] for r in records))!=n:
            raise ValueError("Unexpected duplicates in "+field)
    return validate_rag(records)


def pack(rows):
    return "".join(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n" for row in rows).encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=ROOT/"runs"/"ragtruth-echo")
    parser.add_argument("--evaluate", action="store_true")
    args=parser.parse_args()
    items=build()
    dataset=pack(items)
    print("Validated",len(items),"rows. SHA-256",hashlib.sha256(dataset).hexdigest())
    if not args.evaluate:
        return
    import torch
    from shroom.evaluation import evaluate
    from shroom.train import load, restore

    checkpoint=args.run/"best.pt"
    with checkpoint.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=WEIGHTS_SHA256:
        raise ValueError("Expected the original RAGTruth checkpoint")
    ck=load(checkpoint)
    cfg=ck["recipe"]
    if cfg["task"]!="rag" or cfg["single"] or ck["epoch"]!=4 or ck["thresholds"]!={"tau":.5,"g_thr":.5}:
        raise ValueError("Wrong checkpoint")
    out=args.run/"cf100"
    out.mkdir(exist_ok=False)
    (out/"items.jsonl").write_bytes(dataset)
    device=torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"])
    backbone,head,mlp=restore(ck,device)
    if mlp is None:
        raise ValueError("Missing MLP")
    print("Beginning inference on 300 inputs",flush=True)
    info=evaluate(backbone,head,mlp,items,None,ck["thresholds"],out,seed=cfg["seed"])
    print("Completed",info["n"],"rows. Gold span type check",info["types_on_gold_spans"]["confusion"])


if __name__=="__main__":
    main()
