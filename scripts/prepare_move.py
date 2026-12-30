"""Build four controlled evidence states for a fixed two-sentence response."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEED = 13
N = 50
TOKENS = re.compile(r"\w+|[^\w\s]")


def views(row, evidence_first):
    """Bit 0 changes the first claim, bit 1 the second. Only routing codes move."""
    key = row["id"]
    claims = row["claims"]
    subjects = row["subjects"]
    links = row["links"]
    routing, evidence = row["routing"], row["evidence"]
    codes, values = zip(*links)
    if (len(subjects) != 4 or len(links) != 4 or len(claims) != 2 or
            any(len(set(xs)) != len(xs) for xs in (subjects, codes, values)) or
            any(not x or x.strip() != x for x in
                (*claims, *subjects, *codes, *values, row["prompt"], routing, evidence))):
        raise ValueError(f"{key}: incomplete or ambiguous case")
    for j, (code, value) in enumerate(links):
        if (routing.count(code) != 1 or evidence.count(code) != 1 or
                evidence.count(value) != 1 or value in routing or subjects[j] not in routing or
                code in row["prompt"] or any(code in s for s in claims)):
            raise ValueError(f"{key}: missing or repeated key, subject or value: {code} {subjects[j]} {value}")
        for i, claim in enumerate(claims):
            if (claim.count(value) != int(j == 2*i) or
                    (j == 2*i and subjects[j] not in claim) or not claim.endswith(".")):
                raise ValueError(f"{key}: unexpected claim {i} for value {value}")
    # Substitute simultaneously so the codes cannot collide.
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape,codes)) + r")\b")
    if any(Counter(pattern.findall(x)) != Counter(codes) for x in (routing,evidence)):
        raise ValueError(f"{key}: ambiguous code boundaries")
    variants = []
    for mask in range(4):
        mapping = {code: codes[j^1] if mask & (1 << (j//2)) else code
                   for j,code in enumerate(codes)}
        changed = pattern.sub(lambda m: mapping[m.group()], routing)
        docs = [evidence,changed] if evidence_first else [changed,evidence]
        variants.append("\n\n".join(docs))
    return variants


def validate(cases):
    expected = {f"move-{i:02}" for i in range(1,N+1)}
    if (len(cases) != N or {c["id"] for c in cases} != expected or
            Counter(c["evidence_first"] for c in cases) != {False:N//2,True:N//2} or
            any(len({c[k] for c in cases}) != N for k in ("prompt","routing","evidence"))):
        raise ValueError("Incomplete, unbalanced or duplicate cases")
    seen, sentences = set(), set()
    for c in cases:
        key = c["id"]
        if type(c["evidence_first"]) is not bool or c["contexts"] != views(c, c["evidence_first"]):
            raise ValueError(f"{key}: wrong document or variant")
        ref = c["contexts"][0]
        for ctx in c["contexts"]:
            if (ctx in seen or Counter(ref) != Counter(ctx) or
                    Counter(TOKENS.findall(ref)) != Counter(TOKENS.findall(ctx))):
                raise ValueError(f"{key}: repeated or altered content")
            seen.add(ctx)
        sentences.update(c["claims"])
    if len(sentences)!=2*N:
        raise ValueError("Repeated sentence")
    return cases


def build():
    from scripts import move_cases_a, move_cases_b
    records = sorted(move_cases_a.build() + move_cases_b.build(), key=lambda c:c["id"])
    positions = [False,True]*(N//2)
    random.Random(SEED).shuffle(positions)
    return validate([dict(r, evidence_first=first, contexts=views(r, first))
                     for r,first in zip(records,positions,strict=True)])


def inputs(cases):
    rows = [dict(id=f"{c['id']}:{v}",prompt=c["prompt"],context=ctx,response=" ".join(c["claims"]))
            for c in cases for v,ctx in enumerate(c["contexts"])]
    random.Random(SEED).shuffle(rows)
    return rows


def freeze(cases, out):
    out.mkdir(exist_ok=True,parents=True)
    data = (json.dumps(validate(cases),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    file = out/"cases.json"
    if file.exists() and file.read_bytes()!=data:
        raise ValueError("Frozen experiment differs, choose a new directory")
    file.write_bytes(data)
    (out/"cases.json.gz").write_bytes(gzip.compress(data,compresslevel=9,mtime=0))
    print("Freeze",len(cases),len(inputs(cases)),hashlib.sha256(data).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    freeze(build(), parser.parse_args().out)
