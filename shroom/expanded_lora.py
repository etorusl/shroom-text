"""Rank-32 LoRA on every attention and MLP block of a fresh Gemma 4 12B."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from shroom.backbone import Adapter, Backbone

RANK = 32
ALPHA = 64
DROPOUT = .05
MLP_CHUNK = 4096
MLP_CHUNK_ABOVE = 16384
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class _ChunkedMLP(nn.Module):
    """Keep the original token-wise operation, bounding the FP32 LoRA intermediates."""

    def __init__(self, mlp):
        super().__init__()
        self.original = mlp

    def forward(self, x):
        if not torch.is_grad_enabled() or x.size(1) <= MLP_CHUNK_ABOVE:
            return self.original(x)
        # A plain split would retain every piece together during layer replay.
        # Each nested checkpoint preserves the RNG for its own dropout draws.
        pieces = [checkpoint(self.original, part, use_reentrant=False)
                  for part in x.split(MLP_CHUNK, dim=1)]
        return torch.cat(pieces, dim=1)


def group_names(bb: Backbone) -> dict[str, list[str]]:
    """Partition adapter keys so each new group can be checked independently."""
    groups = {f"{half}_{part}": [] for half in ("lower", "upper") for part in ("attn", "mlp")}
    for key in bb.adapters:
        index, projection = key.split(".")
        half = "lower" if int(index) < min(bb.taps) else "upper"
        part = "mlp" if projection in MLP_PROJECTIONS else "attn"
        groups[f"{half}_{part}"].append(key)
    return groups


def expand(bb: Backbone) -> dict:
    """Call on a clean backbone from build(Recipe(rank=32, ...), device).

    All updates start at zero for RAGTruth. To transfer or resume, call
    bb.restore after expand and keep the same optimizer parameter order.
    """
    lm = bb.model.language_model
    first = min(bb.taps)
    if first < 1 or max(bb.taps) != len(lm.layers) - 1 or not bb.adapters:
        raise ValueError("Expected upper-layer adapters through the last decoder block")
    if getattr(lm.config, "num_kv_shared_layers", 0):
        raise ValueError("The Mixed forward does not use a cross-layer KV cache")
    reference = next(iter(bb.adapters.values()))
    mode = reference.dropout.training, reference.enabled
    retained, additions = set(), []
    for i, block in enumerate(lm.layers):
        attn = block.self_attn
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj", *MLP_PROJECTIONS):
            is_mlp = projection in MLP_PROJECTIONS
            owner = block.mlp if is_mlp else attn
            layer = getattr(owner, projection, None)
            if projection == "v_proj" and layer is None and attn.use_alternative_attention:
                # Full attention reuses k_proj for V on Gemma 4 12B.
                continue
            key = f"{i}.{projection}"
            if not is_mlp and i >= first:
                if (not isinstance(layer, Adapter) or layer is not bb.adapters.get(key)
                        or layer.down.shape[0] != RANK or layer.up.shape[1] != RANK
                        or layer.scale != ALPHA/RANK or layer.dropout.p != DROPOUT
                        or (layer.dropout.training, layer.enabled) != mode):
                    raise ValueError(f"Incompatible parent adapter {key}")
                retained.add(key)
            elif isinstance(layer, nn.Linear) and not layer.weight.requires_grad:
                additions.append((key, owner, projection, layer))
            else:
                raise ValueError(f"Expected a frozen base projection at {key}")
    if set(bb.adapters) != retained:
        raise ValueError("Unexpected parent projection set")
    for key, owner, projection, layer in additions:
        adapter = Adapter(layer, rank=RANK, alpha=ALPHA, dropout=DROPOUT)
        setattr(owner, projection, adapter)
        bb.adapters[key] = adapter
    for block in lm.layers:
        block.mlp = _ChunkedMLP(block.mlp)
    bb.mode(training=mode[0], enabled=mode[1])
    return dict(rank=RANK, alpha=ALPHA, dropout=DROPOUT, layers=len(lm.layers),
                adapters=len(bb.adapters), lora_params=sum(p.numel() for p in bb.weights().values()),
                groups={k: len(v) for k, v in group_names(bb).items()}, checkpoint_start=0,
                mlp_chunk=MLP_CHUNK, mlp_chunk_above=MLP_CHUNK_ABOVE, mlp_chunk_training_only=True)


def _block(x, *, layer, positions, rope):
    # A private KV dictionary avoids retaining keys written by the final layer
    # of each attention type during activation checkpointing.
    return layer(x, position_ids=positions, position_embeddings=rope, shared_kv_states={},
                 attention_mask=None, past_key_values=None, use_cache=False)


def features(bb: Backbone, ids: torch.Tensor, review: slice, *, checkpointing=True) -> torch.Tensor:
    """Same answer taps as Mixed, with activation checkpointing starting at block zero."""
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long:
        raise ValueError("Expected input IDs of shape [1, length] and dtype long")
    start, stop, step = review.indices(ids.shape[1])
    if step != 1 or start >= stop:
        raise ValueError("The reviewed copy must be a nonempty contiguous token slice")
    lm = bb.model.language_model
    x = lm.embed_tokens(ids)
    positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
    ropes = {key: lm.rotary_emb(x, positions, key) for key in lm.unique_layer_types}
    taps = {}
    for i, layer in enumerate(lm.layers):
        kwargs = dict(layer=layer, positions=positions, rope=ropes[lm.config.layer_types[i]])
        if checkpointing and torch.is_grad_enabled():
            x = checkpoint(_block, x, use_reentrant=False, **kwargs)
        else:
            x = _block(x, **kwargs)
        if i in bb.taps:
            answer = x[0, start:stop]
            taps[i] = lm.norm(answer) if i == len(lm.layers) - 1 else answer.clone()
    return torch.stack([taps[i] for i in bb.taps], dim=1).float()
