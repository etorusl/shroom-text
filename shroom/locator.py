"""Single-answer character locator and loss for the SHROOM-Visions echo model.

The architecture and objective follow the camera-ready implementation at
sckwokyboom/Vision-Hallucination-Detector, revision 3ac76c3 (linear readout,
BIO decoder, v3 loss). See THIRD_PARTY.md.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _alignment(offsets: list[tuple[int, int]], length: int) -> tuple[Tensor, Tensor]:
    """Map original Unicode positions to tokens and in-token positions on CPU."""
    if not isinstance(length, int) or length <= 0:
        raise ValueError("Answer length must be a positive integer")
    owner = [-1] * length
    position = [0] * length
    for token, (start, end) in enumerate(offsets):
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= length):
            raise ValueError(f"Bad token offset [{start}, {end}) for {length} characters")
        # Byte-fallback tokens can share an offset. Last token wins, as in training.
        owner[start:end] = [token] * (end - start)
        position[start:end] = range(end - start)
    if max(owner) < 0:
        raise ValueError("No review token covers any character in this answer")
    indices = torch.tensor([owner, position], dtype=torch.long, device="cpu")
    return indices, indices[0] >= 0


class Locator(nn.Module):
    """Mix tapped Gemma layers and predict logits in the original answer coordinates."""

    def __init__(self, hidden_size: int, n_layers: int = 4, dim: int = 768, n_types: int = 5):
        super().__init__()
        if min(hidden_size, n_layers, dim, n_types) <= 0 or dim % 2:
            raise ValueError("Dimensions must be positive and dim must be even for BiGRU")
        self.mix = nn.Parameter(torch.zeros(n_layers))
        self.project = nn.Linear(hidden_size, dim)
        self.char_pos = nn.Embedding(64, 32)
        self.refine = nn.Sequential(
            nn.Conv1d(dim + 32, dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.gru = nn.GRU(dim, dim // 2, bidirectional=True, batch_first=True)
        self.q = nn.Linear(dim, 1)
        self.bio = nn.Linear(dim, 3)
        self.p = nn.Linear(dim, 1)
        # Provisional types affect merging only. The supervised type MLP is separate.
        self.types = nn.Linear(dim, n_types).requires_grad_(False)
        self.gate = nn.Linear(dim, 1)

    def forward(
        self, features: Tensor, offsets: list[tuple[int, int]], length: int
    ) -> dict[str, Tensor]:
        """Read [tokens, layers, hidden]. Return logits plus a CPU mask for loss()."""
        expected = (len(offsets), self.mix.numel(), self.project.in_features)
        if features.shape != expected:
            raise ValueError(f"Expected review features {expected}, got {tuple(features.shape)}")
        indices, valid = _alignment(offsets, length)
        owner, position = indices.to(features.device, non_blocking=True)
        gap = owner < 0

        mixed = torch.einsum("l,tlh->th", self.mix.softmax(0), features.float())
        tokens = self.project(mixed).index_select(0, owner.clamp_min(0))
        chars = torch.cat((tokens, self.char_pos(position.clamp_max(63))), dim=-1)
        # Chat templates can trim whitespace. Never copy token zero into a gap.
        chars = chars.masked_fill(gap[:, None], 0)
        x = self.refine(chars.T.unsqueeze(0)).transpose(1, 2)
        context, _ = self.gru(x)
        x = (x + context).squeeze(0)
        pooled = x.masked_fill(gap[:, None], 0).sum(0) / (~gap).sum()
        return {
            "p": self.p(x).squeeze(-1).masked_fill(gap, -1000.0),
            "q": self.q(x).squeeze(-1).masked_fill(gap, -1000.0),
            "g": self.gate(pooled).squeeze(-1),
            "bio": self.bio(x).masked_fill(gap[:, None], 0),  # argmax -> O
            "types": self.types(x),
            "valid": valid,
        }


def _targets(labels: list[dict], valid: Tensor) -> tuple[Tensor, Tensor]:
    """Aggregate annotator probabilities and derive runs from their union."""
    y = torch.zeros(len(valid), dtype=torch.float32, device="cpu")
    for span in labels:
        start, end = span["start"], span["end"]
        prob = float(span.get("prob", 1.0))
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(y)):
            raise ValueError(f"Invalid label [{start}, {end}) for {len(y)} characters")
        if not 0 <= prob <= 1:
            raise ValueError(f"Invalid annotation probability {prob}")
        y[start:end] += prob
    y.clamp_max_(1.0)
    positive = (y > 0) & valid
    bio = positive.long()
    bio[1:] += positive[1:] & positive[:-1]  # 0=O, 1=B, 2=I
    return y[valid], bio[valid]


def _ranking(logits: Tensor, target: Tensor) -> Tensor:
    """Up to 256 random positive/negative pairs per answer, with replacement."""
    pos = (target > 0).nonzero().flatten()
    neg = (target == 0).nonzero().flatten()
    count = min(256, len(pos) * len(neg))
    if count == 0:
        return logits.new_zeros(())

    def sample(indices: Tensor) -> Tensor:
        draws = torch.randint(len(indices), (count,), device=logits.device)
        return logits[indices.to(logits.device, non_blocking=True)[draws]]

    return F.relu(0.1 - (sample(pos) - sample(neg))).mean()


def loss(outputs: dict[str, Tensor], labels: list[dict]) -> tuple[Tensor, dict[str, Tensor]]:
    """Return weighted objective and detached, unweighted terms for one answer."""
    valid = outputs["valid"]
    y_cpu, tags = _targets(labels, valid)
    gate = outputs["g"]
    device = gate.device
    keep = valid.nonzero().flatten().to(device, non_blocking=True)
    p = outputs["p"].index_select(0, keep)
    q = outputs["q"].index_select(0, keep).sigmoid()
    bio = outputs["bio"].index_select(0, keep)
    y = y_cpu.to(device, non_blocking=True)
    mask = (y > 0).float()
    tp = (q * mask).sum()
    fp = (q * (1 - mask)).sum()
    fn = ((1 - q) * mask).sum()
    # Follow the public code where 0.7 weights false positives. The article
    # describes the opposite convention and calls the top 5% "Top5Mean".
    prob = p.sigmoid()
    k = max(3, len(p) // 20)
    top = prob.topk(k).values.mean() if len(p) >= 3 else prob.max()
    # Keep small target tensors on the host until transfer to the locator device.
    bio_weights = torch.tensor([1, 4, 2], dtype=bio.dtype, device="cpu")
    terms = {
        "bce": F.binary_cross_entropy_with_logits(p, y),
        "tversky": 1 - (tp + 1) / (tp + 1 + 0.7 * fp + 0.3 * fn + 1e-6),
        "ranking": _ranking(p, y_cpu),
        "gate": F.binary_cross_entropy_with_logits(gate, gate.new_full((), float(bool(labels)))),
        # Match the character-count denominator used by the reference implementation.
        "bio": F.cross_entropy(
            bio, tags.to(device, non_blocking=True),
            weight=bio_weights.to(device, non_blocking=True), reduction="none"
        ).mean(),
        "consistency": F.mse_loss(gate.sigmoid(), top),
    }
    total = (
        terms["bce"] + terms["tversky"] + 0.5 * terms["ranking"]
        + 0.2 * terms["gate"] + 0.5 * terms["bio"] + 0.3 * terms["consistency"]
    )
    return total, {key: value.detach() for key, value in terms.items()}
