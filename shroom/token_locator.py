"""Binary localization on the tokens in the reviewed copy of a RAG answer."""
from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TokenLocator(nn.Module):
    """Learn a layer mixture, then classify each contextualized answer token."""

    def __init__(self, hidden=3840, n_layers=4, dim=768):
        super().__init__()
        if min(hidden, n_layers, dim) <= 0 or dim % 2:
            raise ValueError("Expected positive dimensions and an even BiGRU width")
        self.mix = nn.Parameter(torch.zeros(n_layers))
        self.project = nn.Linear(hidden, dim)
        self.gru = nn.GRU(dim, dim // 2, bidirectional=True, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))

    def forward(self, features: Tensor) -> Tensor:
        expected = (self.mix.numel(), self.project.in_features)
        if features.ndim != 3 or not features.size(0) or features.shape[1:] != expected:
            raise ValueError(f"Expected nonempty [tokens, {expected[0]}, {expected[1]}] features")
        mixed = torch.einsum("l,tlh->th", self.mix.softmax(0), features.float())
        context, _ = self.gru(self.project(mixed).unsqueeze(0))
        return self.mlp(context[0]).squeeze(-1)


def _offsets(text, offsets):
    """Keep Python code-point offsets and allow repeated byte-fallback positions."""
    previous = 0
    for a, b in offsets:
        if type(a) is not int or type(b) is not int or not 0 <= a <= b <= len(text):
            raise ValueError(f"Invalid token offset [{a}, {b})")
        if b > a:
            if a < previous:
                raise ValueError("Token offsets must be in reading order")
            previous = a
        yield a, b


def targets(text: str, offsets, labels) -> Tensor:
    """Mark any non-whitespace gold overlap. Ignore empty and whitespace tokens."""
    spans = []
    for span in labels:
        a, b = span["start"], span["end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError(f"Invalid gold span [{a}, {b})")
        spans.append((a, b))
    values = []
    for a, b in _offsets(text, offsets):
        if not text[a:b].strip():
            values.append(-1)
        else:
            values.append(int(any(text[max(a, s):min(b, e)].strip() for s, e in spans)))
    return torch.tensor(values, dtype=torch.float32, device="cpu")


def token_loss(logits: Tensor, y: Tensor) -> Tensor:
    """Weighted BCE, normalized per answer by its number of supervised tokens."""
    if logits.ndim != 1 or logits.shape != y.shape:
        raise ValueError("Expected aligned one-dimensional logits and targets")
    y = y.to(device=logits.device, dtype=torch.float32, non_blocking=True)
    valid = y >= 0
    losses = F.binary_cross_entropy_with_logits(
        logits.float(), y.clamp_min(0), pos_weight=y.new_tensor(4.), reduction="none"
    )
    return losses.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def decode(text: str, offsets, scores, threshold: float) -> list[dict]:
    """Join positive runs across whitespace, retaining even single-character errors."""
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a probability threshold")
    spans = []
    for (a, b), score in zip(_offsets(text, offsets), scores, strict=True):
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Expected finite token probabilities")
        if score < threshold:
            continue
        while a < b and text[a].isspace():
            a += 1
        while a < b and text[b-1].isspace():
            b -= 1
        if a == b:
            continue
        # A visible unselected token breaks the run. Duplicate offsets for
        # a Unicode character yield a single highlight if any piece fires.
        if spans and not text[spans[-1]["end"]:a].strip():
            spans[-1]["end"] = max(b, spans[-1]["end"])
        else:
            spans.append(dict(start=a, end=b))
    return spans
