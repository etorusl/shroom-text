"""Binary Guardian classifier over tokens in the reviewed copy of the answer."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from shroom.backbone import Backbone


class BinaryHead(nn.Module):
    """Learn a convex layer mixture and pool only the answer before the MLP."""

    def __init__(self, hidden=3840, n_layers=4, dim=768):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(n_layers))
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        expected = (self.mix.numel(), self.classifier[1].in_features)
        if features.ndim != 3 or features.shape[0] == 0 or features.shape[1:] != expected:
            raise ValueError(f"Expected nonempty [tokens, {expected[0]}, {expected[1]}] features")
        mixed = torch.einsum("l,tlh->th", self.mix.softmax(0), features.float())
        return self.classifier(mixed.mean(dim=0)).squeeze(-1)


def configure_attention(bb: Backbone) -> None:
    """Reuse the long-context evaluator's exact sliding attention for unpadded text."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from scripts.guardian_gate import WINDOW, make_attention

    config = bb.model.language_model.config
    if config.sliding_window != WINDOW or config.num_kv_shared_layers != 0:
        raise ValueError("Unsupported sliding window or cross-layer KV sharing")
    name = f"guardian_binary_{bb.device.type}_{bb.device.index}"
    ALL_ATTENTION_FUNCTIONS.register(name, make_attention(bb.device))
    config._attn_implementation = name


def features(bb: Backbone, ids: torch.Tensor, review: slice, *, checkpointing=True) -> torch.Tensor:
    """Return [review tokens, taps, hidden] without storing the full hidden-state history.

    Caller sets adapter training mode and the SDPA context for forward and backward.
    Each input is a single sequence, without padding or multimodal tokens.
    """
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
    first, last = min(bb.taps), max(bb.taps)
    for i, layer in enumerate(lm.layers):
        kwargs = dict(position_ids=positions, position_embeddings=ropes[lm.config.layer_types[i]],
                      shared_kv_states={}, attention_mask=None, past_key_values=None, use_cache=False)
        if checkpointing and torch.is_grad_enabled() and i >= first:
            # Binding each module directly avoids capturing the last layer in a closure.
            # Non-reentrant checkpointing supports frozen incoming activations at 'first'.
            x = checkpoint(layer, x, use_reentrant=False, **kwargs)
        else:
            x = layer(x, **kwargs)
        if i in bb.taps:
            answer = x[0, start:stop]
            taps[i] = lm.norm(answer) if i == len(lm.layers) - 1 else answer.clone()
        if i == last:
            break
    return torch.stack([taps[i] for i in bb.taps], dim=1).float()
