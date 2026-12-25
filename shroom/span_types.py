"""Language-specific MLP, trained on gold spans from the training partition only."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .scoring import CATS


def classifier(hidden_size, n_types=5):
    if n_types < 1:
        raise ValueError("n_types must be positive")
    return nn.Sequential(
        nn.LayerNorm(hidden_size + 3),
        nn.Linear(hidden_size + 3, 256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, n_types),
    )


def span_features(features, offsets, length, spans):
    """Mean over layers and overlapping tokens, plus three relative coordinates."""
    slices, extra = [], []
    for span in spans:
        start, end = span["start"], span["end"]
        indices = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
        if not indices:
            raise ValueError(f"No tokens for span [{start}, {end}) in {length} characters")
        slices.append(features[indices[0]:indices[-1]+1].mean((0, 1)))
        extra.append([float(end - start) / 50, start / length, end / length])
    return torch.cat((torch.stack(slices), features.new_tensor(extra)), dim=1)


class TypeData:
    """Collect only pooled gold features during epoch 1 while adapters are disabled."""

    def __init__(self, categories=CATS):
        self.categories = tuple(categories)
        if not self.categories or len(set(self.categories)) != len(self.categories):
            raise ValueError("Expected distinct categories and at least one type")
        self.features, self.targets, self.groups = [], [], []

    @torch.no_grad()
    def add(self, item, features, offsets):
        spans = [s for s in item["labels"] if s["label"] is not None]
        if not spans:
            return
        group = item["meta"]["source_id"] if "context" in item else item["image_name"]
        targets = [self.categories.index(span["label"]) for span in spans]
        vectors = span_features(features, offsets, len(item["response"]), spans)
        self.features.append(vectors.cpu())
        self.targets.extend(targets)
        self.groups.extend([group] * len(spans))

    def train(self, device, seed, epochs=12):
        """Hold out entire training sources (RAG) or images (SHROOM) for MLP selection."""
        groups = sorted(set(self.groups))
        if len(groups) < 2:
            raise ValueError("Type training needs spans from >=2 sources. Use more rows or --no-types.")
        n_types = len(self.categories)
        rng = torch.Generator().manual_seed(seed)
        held = {groups[i] for i in torch.randperm(len(groups), generator=rng)[:max(1, len(groups)//10)]}
        val = torch.tensor([name in held for name in self.groups], device=device)
        x = torch.cat(self.features).to(device)
        y = torch.tensor(self.targets, device=device)
        train = (~val).nonzero().flatten()
        counts = torch.bincount(y[train], minlength=n_types)
        weights = counts.sum() / (n_types * counts.clamp_min(1))
        model = classifier(x.size(1) - 3, n_types=n_types).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best = -1
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(train), generator=rng).to(device)
            for batch in train[order].split(256):
                objective = F.cross_entropy(model(x[batch]), y[batch], weight=weights)
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                labels = y[val]
                correct = model(x[val]).argmax(-1) == labels
                totals = torch.bincount(labels, minlength=n_types)
                hits = torch.bincount(labels[correct], minlength=n_types)
                balanced = float((hits / totals.clamp_min(1))[totals > 0].mean())
            if balanced > best:
                best = balanced
                chosen = deepcopy(model.state_dict())
                best_epoch = epoch
        return chosen, {"epoch": best_epoch, "balanced_accuracy": best,
                        "train_spans": len(train), "validation_spans": len(labels)}
