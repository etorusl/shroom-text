"""Frozen test suites, controls and grouping for decoder experiments."""
import hashlib
from pathlib import Path

from scripts import rag_transfer_queue as transfer
from scripts.eval_rag_mix import read
from scripts.guardian_gate import digest, read as read_jsonl

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("natural","move","trivia","techqa","cuad")
ENGLISH = ("trivia","techqa","cuad")
TESTS = {"natural":("158700bc3b4dedd44a6bf34bb1aa40bbb2925d4eb5d7c913a5dd02dea8339fef",30),
         "move":("98af104f4300653b0000965ff43d349a7f620822926819fd9750bc0b845157d0",50)}


def contrast_rows(name,cases):
    rows = []
    for c in cases:
        if name=="natural":
            response,units,targets = c["response"],c["units"],c["target"]
        else:
            a,b = c["claims"]
            response = a+" "+b
            units,targets = [[0,len(a)],[len(a)+1,len(response)]],[0,1]
        if len(c["contexts"])!=4 or len(set(c["contexts"]))!=4:
            raise ValueError(f"{name}: incomplete contrast")
        for v,ctx in enumerate(c["contexts"]):
            labels = [dict(start=units[t][0],end=units[t][1])
                      for j,t in enumerate(targets) if v & (1<<j)]
            rows.append(dict(id=f"{c['id']}:{v}",prompt=c["prompt"],context=ctx,response=response,
                             labels=labels,meta=dict(units=units,gold=int(bool(labels)),
                                                     source=c.get("dataset",name))))
    return rows


def datasets(data,smoke):
    sets = transfer.inputs(data,False)
    result = {}
    for name in SUITES:
        if name in ENGLISH:
            rows,lens = sets[name]
            if smoke:
                rows = transfer.select_smoke(rows,lens)
        else:
            d = ROOT/"runs"/(name+"-01")
            info = read(d/"status.json")
            sha,n = TESTS[name]
            if (info["status"]!="complete" or digest(d/"cases.json")!=sha
                    or info["spec"]["cases_sha256"]!=sha or digest(d/"lengths.json")!=info["lengths_sha256"]):
                raise ValueError(f"{name}: incorrect reference run")
            rows = contrast_rows(name,read(d/"cases.json"))
            lens = read(d/"lengths.json")
            if len(rows)!=4*n or set(lens)!={r["id"] for r in rows}:
                raise ValueError(f"{name}: incomplete cohort")
            if smoke:
                longest = max(lens,key=lambda k:lens[k][1]).rsplit(":",1)[0]
                rows = [r for r in rows if r["id"].rsplit(":",1)[0]==longest]
        result[name] = rows,lens
    return result


def add_controls(refs,model,checkpoint):
    for name in TESTS:
        d=ROOT/"runs"/(name+"-01")
        info=read(d/"status.json")
        file=d/model/"predictions.jsonl"
        if info["spec"][model]!=checkpoint or digest(file)!=info["completed"][model]["sha256"]:
            raise ValueError("Incompatible relocation controls")
        refs[name]={p["id"]:p for p in read_jsonl(file)}
        if len(refs[name])!=4*TESTS[name][1]:
            raise ValueError("Missing relocation controls")
    return refs


def group_ids(dev_file,ready_file):
    """Connected components keep duplicate documents, questions and sources together."""
    if digest(dev_file)!=read(ready_file)["splits"]["dev"]["source_sha256"]:
        raise ValueError("Original dev source differs from token cache")
    first,parent={},{}
    def find(uid):
        while parent[uid]!=uid:
            parent[uid]=parent[parent[uid]]
            uid=parent[uid]
        return uid
    def clean(s):
        return hashlib.sha256(" ".join(s.casefold().split()).encode()).digest()
    for r in read_jsonl(dev_file):
        uid,name=r["id"],r["meta"]["dataset"]
        if uid in parent:
            raise ValueError("Duplicate dev ID")
        parent[uid]=uid
        keys=[("context",clean(r["context"]))]
        if name!="cuad":
            keys.append(("question",clean(r["prompt"])))
        if name in ("cuad","techqa"):
            src=uid.rsplit(":",1)[0]
            keys.append((name,src.rsplit("__",1)[0] if name=="cuad" else src))
        if name=="ragognize":
            keys.append((name,uid.split("-")[1]))
        for key in keys:
            a,b=find(uid),find(first.setdefault(key,uid))
            if a!=b:
                parent[max(a,b)]=min(a,b)
    return {uid:hashlib.sha256(find(uid).encode()).hexdigest() for uid in parent}
