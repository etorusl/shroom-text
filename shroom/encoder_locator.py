"""One bidirectional Transformer encoder for the Echo character locator."""
from copy import deepcopy
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from shroom.locator import Locator, _alignment


class CharacterEncoder(nn.Module):
    """Pre-LN self-attention and FFN with a single residual around each branch.

    Attention runs only over the valid answer characters, in their original
    coordinates. Compacting the mask lets CUDA use flash SDPA without a square
    padding mask. The prompt and context never enter this attention layer.
    """

    def __init__(self, dim: int):
        super().__init__()
        if dim < 2 or dim % 2:
            raise ValueError("Expected a positive even embedding size")
        self.dim = dim
        self.n_heads = dim // math.gcd(dim, 64)
        # 4d² attention weights plus 2d*(d/4) in the FFN match the 4.5d²
        # weights of the original bidirectional GRU with hidden size d/2.
        self.ff_dim = max(1, dim // 4)
        self.norm_attn = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, self.ff_dim), nn.GELU(),
                                nn.Linear(self.ff_dim, dim))

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        """Return [characters, dim], with zeroes at all unaligned positions."""
        if x.ndim != 2 or x.shape != (len(valid), self.dim) or valid.ndim != 1 or valid.dtype != torch.bool:
            raise ValueError("Expected one mask bit for each character embedding")
        keep = valid.nonzero().flatten().to(x.device, non_blocking=True)
        if not keep.numel():
            raise ValueError("Expected a nonempty character mask")
        h = x.index_select(0, keep)
        # Absolute sinusoidal character positions, independent of in-token offsets.
        freq = torch.arange(0, self.dim, 2, device=x.device, dtype=torch.float32)
        phase = keep.float()[:, None] * torch.exp(freq * (-math.log(10000.) / self.dim))
        pos = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        z = self.qkv(self.norm_attn(h) + pos.to(h.dtype))
        if z.is_cuda:
            z = z.to(torch.bfloat16)
        q,k,v = z.reshape(1, len(keep), 3, self.n_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=False)
        h = h + self.out(attended.transpose(1,2).reshape(len(keep), self.dim).to(h.dtype))
        h = h + self.ff(self.norm_ff(h))
        return torch.zeros_like(x).index_copy(0, keep, h)


class EncoderLocator(nn.Module):
    """Keep the original projection, convolutions and heads, replacing only the GRU."""

    def __init__(self, old: Locator):
        super().__init__()
        self.mix = deepcopy(old.mix)
        for key in ("project", "char_pos", "refine", "q", "bio", "p", "types", "gate"):
            setattr(self, key, deepcopy(getattr(old, key)))
        self.encoder = CharacterEncoder(old.project.out_features).to(old.mix)
        self.train(old.training)

    def forward(self, features: Tensor, offsets: list[tuple[int,int]], length: int) -> dict[str,Tensor]:
        expected = (len(offsets), self.mix.numel(), self.project.in_features)
        if features.shape != expected:
            raise ValueError(f"Expected review features {expected}, got {tuple(features.shape)}")
        indices, valid = _alignment(offsets, length)
        owner, position = indices.to(features.device, non_blocking=True)
        gap = owner < 0
        mixed = torch.einsum("l,tlh->th", self.mix.softmax(0), features.float())
        tokens = self.project(mixed).index_select(0, owner.clamp_min(0))
        chars = torch.cat((tokens, self.char_pos(position.clamp_max(63))), dim=-1)
        chars = chars.masked_fill(gap[:, None], 0)
        x = self.refine(chars.T.unsqueeze(0)).squeeze(0).T
        x = self.encoder(x, valid)
        pooled = x.sum(0) / (~gap).sum()
        return dict(p=self.p(x).squeeze(-1).masked_fill(gap, -1000.),
                    q=self.q(x).squeeze(-1).masked_fill(gap, -1000.),
                    g=self.gate(pooled).squeeze(-1),
                    bio=self.bio(x).masked_fill(gap[:, None], 0),
                    types=self.types(x), valid=valid)


def build_head(old_head: Locator) -> EncoderLocator:
    """Create the ablated locator on old_head's device, leaving old_head intact."""
    if not isinstance(old_head, Locator) or not isinstance(old_head.gru, nn.GRU):
        raise TypeError("Expected a BiGRU Locator")
    return EncoderLocator(old_head)
