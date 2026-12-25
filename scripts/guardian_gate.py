"""Frozen Guardian binary evaluation. No training, thresholding or annotation features.

Use one context per row, including the complete history up to the reviewed turn.
Gate always uses the same answer pool as shroom.evaluation.locate. The optional
layer-streaming mode keeps the weights on CPU and copies one layer to CUDA
for a small group of independent single-example forwards. No padding or KV cache.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / 'shroom').is_dir():
    sys.path.insert(0, str(ROOT))
from shroom.backbone import Backbone, MODEL, REVISION, prepare
from shroom.locator import Locator
from shroom.train import load

CHECKPOINT = "a809850c0554009d689df7d6ec6895dccf6d5d38728da4762c4771506fd1afd1"
TAPS = (24, 32, 40, 47)
WINDOW = 1024


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def make_attention(device):
    # For query i, exactly the keys i-WINDOW < k <= i are visible.
    pos = torch.arange(2*WINDOW, device=device)
    delta = pos[:, None] - pos[None, :]
    visible = ((delta >= 0) & (delta < WINDOW))[None, None]

    def attend(module, q, k, v, attention_mask, dropout=0., scaling=None, sliding_window=None, **kw):
        assert attention_mask is None and dropout == 0 and module.is_causal
        assert q.shape[0] == 1 and q.shape[2] == k.shape[2] == v.shape[2]
        n = q.shape[2]
        if sliding_window is None or n <= WINDOW:
            return sdpa_attention_forward(module, q, k, v, None, scaling=scaling)
        assert sliding_window == WINDOW
        out = []
        for i in range(0, n, WINDOW):
            a, b = max(0, i-WINDOW), min(i+WINDOW, n)
            mask = visible[:, :, i-a:b-a, :b-a]
            chunk, _ = sdpa_attention_forward(module, q[:, :, i:b], k[:, :, a:b], v[:, :, a:b],
                                              mask, scaling=scaling)
            out.append(chunk)
        return torch.cat(out, dim=1), None

    return attend


def init(checkpoint, device, stream):
    assert digest(checkpoint) == CHECKPOINT
    state = load(checkpoint)
    recipe = state['recipe']
    assert recipe['model'] == MODEL and recipe['revision'] == REVISION
    assert recipe['task'] == 'rag' and not recipe['single'] and tuple(recipe['taps']) == TAPS
    assert state['epoch'] == 4 and state['thresholds']['g_thr'] == .5
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    loc = 'cpu' if stream else str(device)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        device_map={'': loc}, attn_implementation='sdpa').model
    bb = Backbone(model, processor, TAPS, recipe['rank'])
    bb.restore(state['lora'])
    bb.mode(training=False)
    head = Locator(bb.hidden, len(TAPS), recipe['dim'], n_types=2)
    head.load_state_dict(state['locator'])
    head = head.eval().to(device)
    lm = bb.model.language_model
    assert len(lm.layers) == 48 and lm.config.sliding_window == WINDOW and lm.config.num_kv_shared_layers == 0
    lm.norm.to(device)
    lm.rotary_emb.to(device)
    ALL_ATTENTION_FUNCTIONS.register('guardian_local', make_attention(device))
    lm.config._attn_implementation = 'guardian_local'
    return bb, head


def prepare_one(bb, item):
    assert set(item) == {'id','prompt','context','response'}
    a = prepare(bb.processor, item, None, False, False)
    assert a.inputs['attention_mask'].min() == 1
    assert not a.inputs.get('mm_token_type_ids',torch.tensor(0)).any()
    return a


@torch.inference_mode()
def run_group(bb, head, group, device, stream):
    lm = bb.model.language_model
    xs, lengths, taps = [], [], []
    for _,a in group:
        ids = a.inputs['input_ids'].to(lm.embed_tokens.weight.device)
        xs.append(lm.embed_tokens(ids).to(device))
        lengths.append(ids.shape[1])
        taps.append([])
    max_len = max(lengths)
    pos = torch.arange(max_len,device=device)[None,:]
    ropes = {key:lm.rotary_emb(xs[0],pos,key) for key in lm.unique_layer_types}
    for i,layer in enumerate(lm.layers):
        if stream:
            weights = {k:v.to(device,non_blocking=True) for k,v in layer.state_dict().items()}
        for j,n in enumerate(lengths):
            pe = tuple(w[:,:n] for w in ropes[lm.config.layer_types[i]])
            kw = dict(position_ids=pos[:,:n],position_embeddings=pe,shared_kv_states={},
                      attention_mask=None,past_key_values=None,use_cache=False)
            if stream:
                xs[j] = torch.func.functional_call(layer,weights,(xs[j],),kw)
            else:
                xs[j] = layer(xs[j],**kw)
            if i in bb.taps:
                t = xs[j][0,group[j][1].review]
                if i == len(lm.layers) - 1:
                    t = lm.norm(t)
                taps[j].append(t.clone())
        if stream:
            del weights
    result=[]
    for j,(item,a) in enumerate(group):
        h = torch.stack(taps[j],dim=1).float()
        g = float(head(h,a.offsets,len(item['response']))['g'].sigmoid().item())
        result.append(dict(id=item['id'],g=g,tokens=lengths[j],truncated=False))
    return result


def reference(bb, head, repo, device, stream):
    # Saved scores were obtained via the unmodified model on a dedicated H100.
    # Include examples both above and below the sliding window.
    src=repo/'data/ragognize/test-input.jsonl'
    preds=repo/'runs/ragtruth-echo/ragognize-test/predictions.jsonl'
    scores={p['id']:p['g'] for p in read(preds)}
    sample={}
    for x in islice(read(src),512):
        a=prepare_one(bb,x)
        g=scores[x['id']]
        key=(a.inputs['input_ids'].shape[1]>WINDOW,g>=.5)
        if key not in sample:
            sample[key]=(x,a)
        if len(sample)==4:
            break
    assert len(sample)==4
    group=list(sample.values())
    got=run_group(bb,head,group,device,stream)
    deltas=[]
    for row in got:
        g=scores[row['id']]
        print('control',row['tokens'],round(g,6),round(row['g'],6),flush=True)
        deltas.append(abs(row['g']-g))
        if (row['g']>=.5)!=(g>=.5):
            raise ValueError('Control label mismatch')
    if max(deltas)>.025:
        raise ValueError('Control score mismatch')
    return max(deltas)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=ROOT)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--mode',choices=('cpu','cuda','stream'),default='cpu')
    parser.add_argument('--group-tokens',type=int,default=64000)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    device=torch.device('cpu' if args.mode=='cpu' else 'cuda:0')
    stream=args.mode=='stream'
    torch.manual_seed(13)
    if device.type=='cuda':
        free,total=torch.cuda.mem_get_info()
        if free < (18 if stream else 55)*1024**3:
            raise RuntimeError('Insufficient free GPU memory')
        if stream:
            torch.cuda.set_per_process_memory_fraction(.14)
    start=time.monotonic()
    ck=args.repo/'runs/ragtruth-echo/best.pt'
    lengths={x['id']:x['n'] for x in json.loads((args.data/'lengths.json').read_text())}
    items=list(read(args.data/'inputs.jsonl'))[:args.limit]
    assert len({x['id'] for x in items})==len(items)>0
    dest=args.out/'predictions.jsonl'
    spec=args.out/'protocol.json'
    protocol=dict(weights=CHECKPOINT,inputs=digest(args.data/'inputs.jsonl'),n=len(items),
                  mode=args.mode,threshold=.5,model=MODEL,revision=REVISION,echo=True,
                  torch=str(torch.__version__),seed=13)
    if spec.exists() and json.loads(spec.read_text())!=protocol:
        raise ValueError('Use fresh output directory')
    spec.write_text(json.dumps(protocol,indent=2))
    done={x['id'] for x in read(dest)} if dest.exists() else set()
    assert done.issubset({x['id'] for x in items})
    tasks=[x for x in items if x['id'] not in done]
    if not tasks:
        print('Already complete')
        return
    print('loading',args.mode,len(tasks),flush=True)
    bb,head=init(ck,device,stream)
    print('loaded',round(time.monotonic()-start,1),flush=True)
    kernels=[SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]
    with (sdpa_kernel(kernels) if device.type=='cuda' else nullcontext()):
        delta=reference(bb,head,args.repo,device,stream)
        print('control passed',round(time.monotonic()-start,1),flush=True)
        groups=[]
        count=0
        for x in tasks:
            n=lengths[x['id']]
            if not groups or not stream or count+n>args.group_tokens:
                groups.append([])
                count=0
            groups[-1].append(x)
            count+=n
        t0=time.monotonic()
        tokens=0
        with ThreadPoolExecutor(max_workers=1) as pool, dest.open('a',encoding='utf-8') as file:
            def submit(group):
                return pool.submit(lambda:[(x,prepare_one(bb,x)) for x in group])
            ready=submit(groups[0])
            for i,group in enumerate(groups):
                prepared=ready.result()
                if i+1<len(groups):
                    ready=submit(groups[i+1])
                preds=run_group(bb,head,prepared,device,stream)
                for row in preds:
                    assert row['tokens']==lengths[row['id']] and row['id'] not in done
                    print(json.dumps(row,allow_nan=False),file=file)
                    done.add(row['id'])
                    tokens+=row['tokens']
                file.flush()
                if i<4 or stream or len(done)%8==0 or len(done)==len(items):
                    elapsed=time.monotonic()-t0
                    peak=round(torch.cuda.max_memory_reserved()/2**30,2) if device.type=='cuda' else 0
                    print('progress',len(done),'of',len(items),'elapsed',round(elapsed,1),
                          'tok/s',round(tokens/elapsed),'peak GiB',peak,flush=True)
    assert len(done)==len(items)
    final=dict(**protocol,control_max_error=delta,predictions=digest(dest),
               seconds_this_run=time.monotonic()-start)
    (args.out/'complete.json').write_text(json.dumps(final,indent=2))
    print('complete',final,flush=True)


if __name__=='__main__':
    main()
