"""Group-held-out scoring for operating-point selection on Mixed development data.

The operating threshold is selected on the pooled out-of-fold predictions. These
development decisions do not constitute an independent test of the chosen policy.
"""
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np

if __package__:
    from .calibration_methods import fit, predict
    from .calibration_report import probability_metrics
else:
    from calibration_methods import fit, predict
    from calibration_report import probability_metrics


SEED = 13
GRID = np.arange(101) / 100.


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def _folds(groups, sources, y, n):
    """Shuffle whole connected groups within source strata and deal round-robin."""
    strata = defaultdict(set)
    for group, source in zip(groups, sources, strict=True):
        strata[group].add(source)
    if len(strata) < n:
        raise ValueError(f"Need at least {n} distinct development groups")
    buckets = defaultdict(list)
    for group, labels in strata.items():
        buckets[tuple(sorted(labels))].append(group)
    for attempt in range(64):
        assignment = {}
        for names in sorted(buckets):
            order = sorted(buckets[names], key=lambda g: _digest([SEED, attempt, g]))
            for group in order:
                assignment[group] = len(assignment) % n
        holdout = np.array([assignment[g] for g in groups])
        # Only retry when a class vanishes from a fitting partition.
        if all(np.unique(y[holdout != k]).size == 2 for k in range(n)):
            return holdout
    raise ValueError("Both classes are required in every fitting partition")


def _counts(x, scores, y, eligible, grid):
    """Sufficient counts at every pair of grid cutoffs or tied scalar cutoff."""
    if grid:
        # Last accepted grid point for each score, including exact equality.
        ix = np.searchsorted(GRID, x[:, :2], side="right") - 1
        ids = ix[:, 0] * len(GRID) + ix[:, 1]
        shape = (len(GRID), len(GRID))

        def counts(mask):
            hist = np.bincount(ids[mask], minlength=len(GRID)**2).reshape(shape)
            return hist[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]

        distance = (np.arange(101) - 50)**2
        dist = distance[:, None] + distance[None, :]
        levels = GRID
    else:
        levels, ids = np.unique(scores, return_inverse=True)

        def counts(mask):
            return np.bincount(ids[mask], minlength=len(levels))[::-1].cumsum()[::-1]

        dist = abs(levels - .5)
    return levels, counts(eligible & y), counts(eligible & ~y), dist


def _policy(method, x, scores, y, eligible):
    if method == "baseline" or not eligible.any():
        if method in ("baseline", "grid"):
            return dict(g_thr=.5, tau=.5)
        return dict(threshold=.5)
    grid = method == "grid"
    levels, tp, fp, distance = _counts(x, scores, y, eligible, grid)
    flags = tp + fp
    keep = (flags > 0) & (10 * tp >= 7 * flags)
    if not keep.any():
        precision = tp / np.maximum(flags, 1)
        keep = (flags > 0) & (precision == precision[flags > 0].max())
    keep &= tp == tp[keep].max()
    keep &= fp == fp[keep].min()
    index = np.argmin(np.where(keep, distance, np.inf))
    if grid:
        i, j = np.unravel_index(index, tp.shape)
        return dict(g_thr=float(levels[i]), tau=float(levels[j]))
    return dict(threshold=float(levels[index]))


def decide(policy, X, scores):
    """Return filter passes. An actual flag also requires a nonempty BIO result."""
    if "threshold" in policy:
        return np.asarray(scores) >= policy["threshold"]
    x = np.asarray(X)
    return (x[:, 0] >= policy["g_thr"]) & (x[:, 1] >= policy["tau"])


def _response(y, flags):
    tp = int((y & flags).sum())
    fp = int((~y & flags).sum())
    fn = int(y.sum()) - tp
    return dict(tp=tp, fp=fp, fn=fn, tn=len(y)-tp-fp-fn,
                precision=tp / max(1, tp+fp), recall=tp / max(1, tp+fn),
                f1=2 * tp / max(1, 2*tp+fp+fn))


def select(method, X, y, eligible, groups, sources, *, smoke=False):
    """Fit on groups, select from OOF scores, then refit on the full development set."""
    x = np.asarray(X, dtype=float)
    y, eligible, groups, sources = map(np.asarray, (y, eligible, groups, sources))
    if (x.ndim != 2 or any(a.shape != (len(x),) for a in (y, eligible, groups, sources))
            or not np.isin(y, [0, 1]).all() or not np.isin(eligible, [0, 1]).all()
            or any(v is None or not str(v).strip() for a in (groups, sources) for v in a)):
        raise ValueError("Invalid or mismatched development rows")
    groups, sources = groups.astype(str).tolist(), sources.astype(str).tolist()
    y, eligible = y.astype(bool), eligible.astype(bool)
    n = 3 if smoke else 5
    fold = _folds(groups, sources, y, n)
    oof = np.full(len(y), np.nan)
    folds = []
    for k in range(n):
        held = fold == k
        state = fit(method, x[~held], y[~held], seed=SEED, smoke=smoke)
        oof[held] = predict(state, x[held])
        ix = np.flatnonzero(held)
        ids = sorted({groups[i] for i in ix})
        folds.append(dict(fold=k, n=len(ix), n_fit=len(y)-len(ix), positive=int(y[held].sum()),
                          eligible=int(eligible[held].sum()), groups=len(ids),
                          groups_sha256=_digest(ids), sources=dict(Counter(sources[i] for i in ix))))
    calibration = probability_metrics(y, oof)
    policy = _policy(method, x, oof, y, eligible)
    flags = decide(policy, x, oof) & eligible
    response = _response(y, flags)
    policy.update(feasible=response["precision"] >= .70)
    summary = dict(n=len(y), positive=int(y.sum()), eligible=int(eligible.sum()), seed=SEED,
                   n_folds=n, folds=folds, folds_sha256=_digest([f["groups_sha256"] for f in folds]),
                   response=response, calibration=calibration, selection="pooled_group_oof",
                   precision_target=.70)
    return fit(method, x, y, seed=SEED, smoke=smoke), policy, summary
