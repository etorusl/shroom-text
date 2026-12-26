"""One label-blind, frequency-preserving context permutation for both checkpoints."""
from collections import Counter, defaultdict
import random
import unicodedata


ORDER = ("techqa", "cuad", "trivia")


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _dataset(rows, lens, rng):
    by_id, groups = {}, defaultdict(list)
    for row in rows:
        key, context = row["id"], row["context"]
        if not isinstance(key, str) or not key or key in by_id:
            raise ValueError(f"Missing or duplicate ID: {key}")
        if not isinstance(context, str) or not context.strip():
            raise ValueError(f"Empty context: {key}")
        by_id[key] = context
        groups[context].append(key)
    if not by_id or set(by_id) != set(lens):
        raise ValueError("Empty dataset or mismatched length IDs")

    normalized = {c: _normalize(c) for c in groups}
    if len(set(normalized.values())) != len(groups):
        raise ValueError("Distinct raw contexts collapse after normalization")
    bins = defaultdict(list)
    for context in sorted(groups):
        bins[len(groups[context])].append(context)

    donors = {}
    for count in sorted(bins):
        contexts = bins[count]
        if len(contexts) < 2:
            raise ValueError(f"No alternative context with multiplicity {count}")
        rng.shuffle(contexts)
        for i, original in enumerate(contexts):
            replacement = contexts[(i + 1) % len(contexts)]
            donors.update(zip(sorted(groups[original]), sorted(groups[replacement]), strict=True))

    if set(donors) != set(by_id) or set(donors.values()) != set(by_id):
        raise ValueError("Donor IDs are not a permutation")
    if Counter(by_id.values()) != Counter(by_id[k] for k in donors.values()):
        raise ValueError("Context multiplicities changed")
    for original, keys in groups.items():
        targets = {normalized[by_id[donors[k]]] for k in keys}
        if len(targets) != 1 or normalized[original] in targets:
            raise ValueError("Context unchanged or inconsistent within group")
    return dict(groups=len(groups), pairs=[[key, donors[key]] for key in by_id])


def build_plan(sets, seed=13):
    """Use one cyclic shift per multiplicity, in fixed dataset and bin order."""
    rng = random.Random(seed)
    return dict(seed=seed, datasets={name: _dataset(*sets[name], rng) for name in ORDER})
