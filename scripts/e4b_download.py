"""One checked Gemma 4 E4B snapshot on a disk-constrained Linux training host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import requests

REVISION="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
BASE="https://huggingface.co/google/gemma-4-E4B-it/resolve/"+REVISION+"/"
WEIGHTS="model.safetensors"
WEIGHT_SHA="cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503"
SIZE=15992595884
SMALL=("config.json","processor_config.json","tokenizer.json","tokenizer_config.json",
       "generation_config.json","chat_template.jinja")
CHUNK=64*1024**2


def retry(fn,*args):
    for attempt in range(7):
        try:
            return fn(*args)
        except (OSError,ValueError,requests.RequestException) as e:
            print("RETRY",attempt,type(e).__name__,flush=True)
            if attempt==6:
                raise RuntimeError("Too many download errors") from None
            time.sleep(min(2**attempt,25))


def config_file(name,dest):
    with requests.get(BASE+name,timeout=(15,100)) as response:
        response.raise_for_status()
        blob=response.content
    if name.endswith(".json"):
        json.loads(blob)
    if name=="tokenizer.json" and hashlib.sha256(blob).hexdigest()!="91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc":
        raise ValueError("Wrong tokenizer")
    tmp=dest/(name+".tmp")
    tmp.write_bytes(blob)
    tmp.replace(dest/name)


def fetch_part(lo,fd):
    hi=min(lo+CHUNK,SIZE)
    headers={"Range":f"bytes={lo}-{hi-1}","Accept-Encoding":"identity"}
    with requests.get(BASE+WEIGHTS,headers=headers,timeout=(20,120),stream=True) as resp:
        if resp.status_code!=206 or resp.headers.get("Content-Range")!=f"bytes {lo}-{hi-1}/{SIZE}":
            print("HTTP",resp.status_code,lo,resp.headers.get("Content-Range"),flush=True)
            raise ValueError("Unexpected Range")
        pos=lo
        for data in resp.iter_content(2**20):
            if pos+len(data)>hi or os.pwrite(fd,data,pos)!=len(data):
                raise OSError("Bad partial write")
            pos+=len(data)
        if pos!=hi:
            raise OSError("Short part")
    return hi


def main(args):
    dest=args.model.resolve()
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/WEIGHTS
    if file.exists():
        raise FileExistsError(file)
    for name in SMALL:
        retry(config_file,name,dest)
    print("PROCESSOR_READY",flush=True)
    anon=args.memory
    if anon:
        fd=os.memfd_create("gemma-4-E4B-it")
    else:
        fd=os.open(str(file)+".partial",os.O_RDWR|os.O_CREAT,0o600)
    os.ftruncate(fd,SIZE)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,hi in enumerate(pool.map(lambda off:retry(fetch_part,off,fd),range(0,SIZE,CHUNK))):
            if i%10==0 or hi==SIZE:
                print("BYTES",hi,SIZE,"seconds",round(time.monotonic()-start),flush=True)
    with os.fdopen(os.dup(fd),"rb") as fp:
        if hashlib.file_digest(fp,"sha256").hexdigest()!=WEIGHT_SHA:
            raise ValueError("Weight digest mismatch")
    if anon:
        os.fchmod(fd,0o400)
        link=file.with_suffix(".tmp")
        link.symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
        link.replace(file)
    else:
        Path(str(file)+".partial").replace(file)
    (dest/"verified.json").write_text(json.dumps(dict(model="google/gemma-4-E4B-it",revision=REVISION,
        sha256=WEIGHT_SHA,size=SIZE,memory=anon,pid=os.getpid(),verified=time.time())))
    print("VERIFIED",WEIGHT_SHA,flush=True)
    if anon:
        deadline=time.monotonic()+args.hours*3600
        while time.monotonic()<deadline:
            if args.status and args.status.is_file():
                s=json.loads(args.status.read_text())
                if s["status"]=="complete":
                    deadline=min(deadline,time.monotonic()+3600)
            time.sleep(60)
    os.close(fd)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--memory",action="store_true")
    p.add_argument("--status",type=Path)
    p.add_argument("--hours",type=int,default=36)
    main(p.parse_args())
