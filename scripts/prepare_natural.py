"""Freeze counterfactual contexts around unedited, long benchmark responses."""
import argparse
from collections import Counter
import gzip
import hashlib
from importlib import import_module
import json
from pathlib import Path
import random
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SEED=13
FILES={
    "ragtruth":("data/ragtruth-qa/test.jsonl","7c4ef27c1dd036332d531b884fba9b1cc476e4f151ceeb4edc10315b5f358e61"),
    "ragognize":("data/ragognize/test.jsonl","5e712c848df2e08dea6e26a0a38ee4d5eeb899abaa214196eeeeced81c75e190"),
    "cuad":(".scratch/transfer_data/cuad.jsonl","fa2a5457c5ba12abfe077fa2a1d461df975bbe1082e41f8e6ad237bee44e7f5f"),
    "techqa":(".scratch/transfer_data/techqa.jsonl","0ba6b5cff4eb64c4bccf45471663675f9a5068390c2ab656b0c2143fc03026a8"),
}
WORD=re.compile(r"\w+|[^\w\s]")


def edit(text,changes):
    for old,new in changes:
        if not old or not new or old==new or text.count(old)!=1:
            raise ValueError(f"Ambiguous or absent context anchor {old!r}")
        text=text.replace(old,new)
    return text


def versions(text,changes):
    a,b=changes
    x,y=edit(text,a),edit(text,b)
    both=edit(x,b)
    if both!=edit(y,a) or len({text,x,y,both})!=4:
        raise ValueError("Overlapping edits")
    return [text,x,y,both]


def units_from_starts(response, starts):
    if starts!=sorted(set(starts)) or starts[0]!=0 or starts[-1]>=len(response):
        raise ValueError("Bad unit starts")
    result=[]
    for lo,hi in zip(starts,[*starts[1:],len(response)]):
        part=response[lo:hi]
        if not part.strip():
            raise ValueError("Empty sentence")
        result.append([lo+len(part)-len(part.lstrip()),lo+len(part.rstrip())])
    return result


def locate(text,units,anchor):
    if not anchor.strip() or text.count(anchor)!=1:
        raise ValueError(f"Bad answer anchor {anchor!r}")
    i=text.index(anchor)
    matches=[j for j,(a,b) in enumerate(units) if a<=i and i+len(anchor)<=b]
    if len(matches)!=1:
        raise ValueError(f"Anchor outside sentence {anchor!r}")
    return matches[0]


def validate(cases,full=True):
    if not cases or (full and {c["dataset"] for c in cases}!=set(FILES)):
        raise ValueError("Incomplete datasets")
    if any(len({c[k] for c in cases})!=len(cases) for k in ("id","group","response")):
        raise ValueError("Repeated source or answer")
    if len({c["contexts"][0] for c in cases})!=len(cases):
        raise ValueError("Repeated context")
    for c in cases:
        key=c["id"]
        text,u=c["response"],c["units"]
        if (len(text.split())<80 or len(u)<3 or not c["prompt"].strip()
            or c["contexts"]!=versions(c["contexts"][0],c["changes"])
            or key!=f"{c['dataset']}-{c['row']:04}"):
            raise ValueError(f"{key}: bad fields or changed answer design")
        end=0
        for a,b in u:
            if not end<=a<b<=len(text) or not text[a:b].strip() or text[end:a].strip():
                raise ValueError(f"{key}: invalid unit bounds")
            end=b
        tgt=[locate(text,u,h) for h in c["anchors"]]
        if text[end:].strip() or tgt!=c["target"] or len(tgt)!=2 or tgt[0]>=tgt[1]:
            raise ValueError(f"{key}: target labels disagree")
        bag=Counter(WORD.findall(c["contexts"][0]))
        if c["same_words"]!=[Counter(WORD.findall(s))==bag for s in c["contexts"]]:
            raise ValueError(f"{key}: changed word count flags")
    return cases


def dataset(name):
    rel,digest=FILES[name]
    data=(ROOT/rel).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError("Benchmark hash mismatch")
    rows=list(map(json.loads,data.splitlines()))
    out=[]
    for i,a,b,first,second,why,*starts in import_module("scripts.natural_"+name).CASES:
        r=rows[i]
        m=r["meta"]
        if r["labels"] or m.get("gold",0) or not m.get("answerable",True):
            raise ValueError(f"{name}-{i}: baseline not clean")
        group=m.get("group",m.get("user_prompt_index",m.get("source_id")))
        if group is None:
            raise ValueError("Missing source")
        answer=r["response"]
        units=units_from_starts(answer,starts[0]) if starts else m["units"]
        anchors=[first,second]
        contexts=versions(r["context"],[a,b])
        bag=Counter(WORD.findall(r["context"]))
        out.append(dict(id=f"{name}-{i:04}",row=i,dataset=name,group=f"{name}/{group}",
                        original_id=r["id"],generator=m.get("generator",m.get("model")),
                        response=answer,prompt=r["prompt"],units=units,contexts=contexts,
                        changes=[a,b],anchors=anchors,reason=why,
                        target=[locate(answer,units,h) for h in anchors],
                        same_words=[Counter(WORD.findall(s))==bag for s in contexts]))
    return validate(out,False)


def build():
    return validate([c for name in FILES for c in dataset(name)])


def inputs(cases):
    rows=[dict(id=f"{c['id']}:{v}",prompt=c["prompt"],response=c["response"],context=t)
          for c in cases for v,t in enumerate(c["contexts"])]
    random.Random(SEED).shuffle(rows)
    return rows


def freeze(cases,out):
    out.mkdir(exist_ok=True,parents=True)
    data=(json.dumps(validate(cases),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    file=out/"cases.json"
    if file.exists() and file.read_bytes()!=data:
        raise ValueError("Already frozen, choose a new directory")
    file.write_bytes(data)
    (out/"cases.json.gz").write_bytes(gzip.compress(data,compresslevel=9,mtime=0))
    print("Freeze",len(cases),len(inputs(cases)),hashlib.sha256(data).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    freeze(build(),p.parse_args().out)
