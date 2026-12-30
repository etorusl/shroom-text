"""Frozen first 24 Gemma blocks in a host-side cache for RAGTruth QA."""
from dataclasses import dataclass
import gc
import math
import os
import subprocess
import time

import torch
from torch.utils.checkpoint import checkpoint

from shroom.backbone import Backbone, MODEL, REVISION, TAPS, prepare

FIRST = min(TAPS)
WINDOW = 1024
LIMIT = 1536
GPU_CAP = 19  # GiB in the PyTorch allocator, in addition to the CUDA runtime


def device_one():
    expected = os.environ["CUDA_VISIBLE_DEVICES"]
    uuid, model, free = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid,name,memory.free",
         "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    if uuid != expected or "H100" not in model or int(free) < 22528:
        raise RuntimeError(f"Expected H100 at index 1 with 22 GiB free, found {model} with {free} MiB")
    if torch.cuda.device_count() != 1 or uuid != "GPU-" + str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("CUDA mapping does not resolve to the requested GPU")
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(GPU_CAP*2**30, free-3*2**30)/total)
    return torch.device("cuda:0")


@dataclass
class Entry:
    uid: str
    ids: torch.Tensor
    review: slice
    offsets: list
    prefix: torch.Tensor | None = None

    @property
    def n(self):
        return self.ids.numel()


def tokenize(processor, row):
    blind = {k:row[k] for k in ("id","prompt","context","response")}
    x = prepare(processor, blind, None, False, False)
    ids = x.inputs["input_ids"][0]
    if (ids.numel() > LIMIT or not x.inputs["attention_mask"].all() or
            ("mm_token_type_ids" in x.inputs and x.inputs["mm_token_type_ids"].any())):
        raise ValueError(f"Unexpected QA input at {row['id']}")
    return Entry(row["id"], ids, x.review, x.offsets)


def batches(entries, budget):
    # Right padding does not influence any earlier query in the causal decoder.
    group = []
    for row in sorted(entries, key=lambda x:x.n, reverse=True):
        if group and (len(group)+1) * width(group) > budget:
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def width(group):
    return math.ceil(max(x.n for x in group)/8)*8


def attention(device):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    p = torch.arange(LIMIT, device=device)
    gap = p[:,None]-p[None,:]
    visible = ((gap >= 0) & (gap < WINDOW))[None,None]

    def forward(module, q, k, v, attention_mask, dropout=0., scaling=None, sliding_window=None, **kw):
        if (attention_mask is not None or not module.is_causal or dropout != 0
                or sliding_window not in (None, WINDOW)):
            raise ValueError("Expected unmasked causal Gemma attention")
        n = q.size(2)
        mask = visible[:,:,:n,:n] if sliding_window and n > WINDOW else None
        return sdpa_attention_forward(module, q, k, v, mask, scaling=scaling)
    return forward


def load_base(device):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        device_map={"":"cpu"}, attn_implementation="sdpa").model
    bb = Backbone(model, processor, TAPS, rank=16)
    bb.device = device
    lm = bb.model.language_model
    if (len(lm.layers)!=48 or len(bb.adapters)!=92 or lm.config.sliding_window!=WINDOW
            or lm.config.num_kv_shared_layers or lm.config.hidden_size_per_layer_input
            or any(m.up.detach().count_nonzero() for m in bb.adapters.values())):
        raise RuntimeError("Unexpected Gemma geometry or nonzero initial LoRA")
    ALL_ATTENTION_FUNCTIONS.register("qa_padded_causal", attention(device))
    lm.config._attn_implementation = "qa_padded_causal"
    lm.rotary_emb.to(device)
    return bb


def rope(lm, x):
    pos = torch.arange(x.size(1), device=x.device)[None,:]
    return pos, {key:lm.rotary_emb(x,pos,key) for key in lm.unique_layer_types}


def block(layer, x, positions, embeddings):
    return layer(x, position_ids=positions, position_embeddings=embeddings, shared_kv_states={},
                 attention_mask=None, past_key_values=None, use_cache=False)


@torch.no_grad()
def fill_prefix(bb, entries, log, budget=4096):
    lm = bb.model.language_model
    lm.embed_tokens.to(bb.device)
    for layer in lm.layers[:FIRST]:
        layer.to(bb.device)
    done = tokens = 0
    start = time.monotonic()
    for group in batches(entries,budget):
        ids = torch.zeros((len(group),width(group)),dtype=torch.long)
        for i,row in enumerate(group):
            ids[i,:row.n] = row.ids
        x = lm.embed_tokens(ids.to(bb.device))
        pos, ropes = rope(lm,x)
        for i in range(FIRST):
            x = block(lm.layers[i],x,pos,ropes[lm.config.layer_types[i]])
        for i,row in enumerate(group):
            row.prefix = x[i,:row.n].contiguous().cpu()
            tokens += row.n
        done += len(group)
        del x
        if done == len(entries) or done % 250 < len(group):
            log(phase="prefix", count=done, n=len(entries), tokens=tokens,
                seconds=round(time.monotonic()-start,2))
    lm.embed_tokens.cpu()
    for layer in lm.layers[:FIRST]:
        layer.cpu()
    gc.collect()
    torch.cuda.empty_cache()


def move_upper(bb):
    lm = bb.model.language_model
    for layer in lm.layers[FIRST:]:
        layer.to(bb.device)
    lm.norm.to(bb.device)
    if any(p.device != bb.device or p.dtype != torch.float32 for p in bb.weights().values()):
        raise RuntimeError("Incorrect LoRA placement")


def upper(bb, group, checkpointing):
    lm = bb.model.language_model
    x = torch.zeros((len(group),width(group),bb.hidden),dtype=torch.bfloat16,device=bb.device)
    for i, row in enumerate(group):
        x[i,:row.n].copy_(row.prefix)
    pos, ropes = rope(lm, x)
    taps = []
    for i in range(FIRST,len(lm.layers)):
        args = lm.layers[i],x,pos,ropes[lm.config.layer_types[i]]
        if checkpointing:
            x = checkpoint(block,*args,use_reentrant=False)
        else:
            x = block(*args)
        if i in bb.taps:
            parts = [x[j,r.review].clone() for j,r in enumerate(group)]
            if i == len(lm.layers)-1:
                parts = [lm.norm(y) for y in parts]
            taps.append(parts)
    return [torch.stack(t,dim=1).float() for t in zip(*taps,strict=True)]
