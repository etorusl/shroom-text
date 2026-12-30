"""Gemma 4 E4B text review with PLE, shared K/V and answer-only output taps."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from shroom.backbone import Adapter, Backbone, Prepared

MODEL = "google/gemma-4-E4B-it"
REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
TAPS = (21, 28, 35, 41)
OFFLOAD_ABOVE = 40_000
PLE_CHUNK = 4096


def _attention(device, window):
    """One unpadded query sequence. Only sliding layers need an explicit mask."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    pos = torch.arange(2*window, device=device)
    delta = pos[:,None] - pos[None,:]
    visible = ((delta >= 0) & (delta < window))[None,None]

    def attend(module, q, k, v, attention_mask, dropout=0., scaling=None, sliding_window=None, **kw):
        n = q.shape[2]
        if (q.shape[0] != 1 or n != k.shape[2] or n != v.shape[2] or attention_mask is not None
                or dropout != 0 or not module.is_causal or sliding_window not in (None, window)):
            raise ValueError("E4B requires a single unpadded causal sequence without a KV cache")
        # No math fallback for long CUDA inputs. For global heads of width 512
        # HF repeats KV heads and dispatches to memory-efficient SDPA.
        kernels = [SDPBackend.EFFICIENT_ATTENTION]
        if q.shape[-1] <= 256:
            kernels.append(SDPBackend.FLASH_ATTENTION)
        with sdpa_kernel(kernels) if q.is_cuda else nullcontext():
            if sliding_window is None or n <= window:
                return sdpa_attention_forward(module, q, k, v, None, scaling=scaling)
            out = []
            for start in range(0, n, window):
                a, b = max(0, start-window), min(start+window, n)
                mask = visible[:, :, start-a:b-a, :b-a]
                chunk, _ = sdpa_attention_forward(module, q[:,:,start:b], k[:,:,a:b], v[:,:,a:b],
                                                  mask, scaling=scaling)
                out.append(chunk)
            return torch.cat(out, dim=1), None

    return attend


class E4BBackbone(Backbone):
    """Same adapter API as Backbone. KV consumers have only q_proj and o_proj."""

    def __init__(self, model, processor, taps=TAPS, rank=16):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        self.model = model.requires_grad_(False).eval()
        self.processor = processor
        self.taps = tuple(taps)
        lm = model.language_model
        cfg = lm.config
        self.device = lm.embed_tokens.weight.device
        self.hidden = cfg.hidden_size
        if (cfg.model_type != "gemma4_text" or not cfg.hidden_size_per_layer_input
                or not cfg.num_kv_shared_layers or cfg.use_bidirectional_attention == "all"
                or not 0 < cfg.sliding_window <= 4096):
            raise ValueError("Expected causal Gemma4 text with PLE and shared KV")
        if (not self.taps or tuple(sorted(set(self.taps))) != self.taps or self.taps[0] < 0
                or self.taps[-1] >= len(lm.layers) or rank <= 0):
            raise ValueError("Invalid E4B layer taps or LoRA rank")
        self.adapters = {}
        for i in range(self.taps[0], self.taps[-1]+1):
            attn = lm.layers[i].self_attn
            names = ["q_proj"]
            if not attn.is_kv_shared_layer:
                names.append("k_proj")
                if not attn.use_alternative_attention:
                    names.append("v_proj")
            for name in (*names, "o_proj"):
                projection = getattr(attn, name, None)
                if not isinstance(projection, nn.Linear):
                    raise ValueError(f"Unexpected E4B attention projection {i}.{name}")
                module = Adapter(projection, rank=rank, alpha=2*rank)
                setattr(attn, name, module)
                self.adapters[f"{i}.{name}"] = module
        self.mode(training=False)
        backend = f"e4b_text_{self.device.type}_{self.device.index}_{cfg.sliding_window}"
        ALL_ATTENTION_FUNCTIONS.register(backend, _attention(self.device, cfg.sliding_window))
        cfg._attn_implementation = backend

    @classmethod
    def load(cls, model_id, device, revision=None, taps=TAPS, rank=16):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        device = torch.device(device)
        if model_id == MODEL:
            revision = revision or REVISION
        opts = dict(revision=revision, local_files_only=True)
        processor = AutoProcessor.from_pretrained(model_id, **opts)
        if not processor.tokenizer.is_fast:
            raise ValueError("Expected fast tokenizer for review offsets")
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, **opts, device_map={"":str(device)}, attn_implementation="sdpa",
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).model
        return cls(model, processor, taps=taps, rank=rank)

    def features(self, prepared: Prepared):
        inputs = prepared.inputs
        if (any(k in inputs for k in ("pixel_values","pixel_values_videos","input_features"))
                or ("attention_mask" in inputs and not inputs["attention_mask"].all())
                or ("mm_token_type_ids" in inputs and inputs["mm_token_type_ids"].any())):
            raise ValueError("Expected an unpadded text-only example")
        return features(self, inputs["input_ids"].to(self.device), prepared.review)


@torch.no_grad()
def _ple(lm, ids, x):
    """Both frozen PLE components use the original embeddings, before layer 0."""
    def piece(a, b):
        h = x[:,a:b]
        return lm.project_per_layer_inputs(h, lm.get_per_layer_inputs(ids[:,a:b], h))

    n = ids.size(1)
    if n <= PLE_CHUNK:
        return piece(0, n)
    # Bound temporary projection and fp32 RMSNorm allocations independently of n.
    result = x.new_empty(1, n, len(lm.layers), lm.hidden_size_per_layer_input)
    for a in range(0, n, PLE_CHUNK):
        result[:,a:a+PLE_CHUNK].copy_(piece(a, a+PLE_CHUNK))
    return result


def _layer(x, *, layer, ple, positions, rope, kv):
    """A private mapping per call prevents mutation of shared states on recompute."""
    attn = layer.self_attn
    local = {attn.layer_type:kv} if kv is not None else {}
    x = layer(x, per_layer_input=ple, shared_kv_states=local, position_ids=positions,
              position_embeddings=rope, attention_mask=None, past_key_values=None, use_cache=False)
    if attn.store_full_length_kv:
        return x, local[attn.layer_type]
    return x, None


def features(bb: E4BBackbone, ids: torch.Tensor, review: slice, *, checkpointing=True):
    """Return [review tokens, taps, hidden], preserving gradients to each KV producer."""
    if ids.ndim != 2 or ids.size(0) != 1 or ids.dtype != torch.long:
        raise ValueError("Expected one sequence of integer token IDs")
    n = ids.size(1)
    lm = bb.model.language_model
    start, stop, step = review.indices(n)
    if step != 1 or start >= stop or n > lm.config.max_position_embeddings:
        raise ValueError("Empty or invalid review, or context exceeds Gemma position limit")
    x = lm.embed_tokens(ids)
    per_layer = _ple(lm, ids, x)
    positions = torch.arange(n, device=ids.device)[None,:]
    ropes = {kind:lm.rotary_emb(x, positions, kind) for kind in lm.unique_layer_types}
    shared, outputs = {}, []
    train = torch.is_grad_enabled() and any(p.requires_grad for p in bb.weights().values())
    offload = torch.autograd.graph.save_on_cpu() if train and n > OFFLOAD_ABOVE else nullcontext()
    with offload:
        for i, layer in enumerate(lm.layers):
            attn = layer.self_attn
            kind = attn.layer_type
            kwargs = dict(layer=layer, ple=per_layer[:,:,i,:], positions=positions, rope=ropes[kind],
                          kv=shared[kind] if attn.is_kv_shared_layer else None)
            if train and checkpointing and i >= bb.taps[0]:
                # Pass immutable references to PLE, RoPE and shared keys/values via
                # kwargs. Only x needs an independent checkpoint per trainable layer.
                x, pair = checkpoint(_layer, x, use_reentrant=False, **kwargs)
            else:
                x, pair = _layer(x, **kwargs)
            if pair is not None:
                shared[kind] = pair
            if i in bb.taps:
                answer = x[0,start:stop]
                outputs.append(lm.norm(answer) if i == len(lm.layers)-1 else answer.clone())
            if i == bb.taps[-1]:
                break
    return torch.stack(outputs, dim=1).float()
