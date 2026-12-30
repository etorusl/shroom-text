"""Learn a monotone mixture of top-k poolers without changing the frozen detector.

Pass only mixed-dev rows to fit(). Fit pooling weights and select the operating
point on disjoint source groups. Fit the fixed 5% control on the same operating
point split. At inference always retain Gate >= 0.5 and the existing BIO decoder.
"""
from collections import Counter, defaultdict
import hashlib
import math

import numpy as np
import torch

CHANNELS = ("1", "3", "10", "20", "50", "1%", "5%", "10%")
GATE = .5
SEED = 13


def features(p):
    """Mean of the k largest scores. Percentage widths follow the 5% decoder."""
    x = np.asarray(p, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Expected a non-empty vector of valid character probabilities")
    n = len(x)
    x = np.sort(x)
    ks = (1, 3, 10, 20, 50, max(3,n//100), max(3,n//20), max(3,n//10))
    return [float(x[-k:].mean()) for k in ks]


def score(state, row):
    """Ungated local confidence. A convex combination keeps scores monotone."""
    return math.fsum(w*float(x) for w,x in zip(state["weights"], row["features"], strict=True))


def _digest(strings):
    return hashlib.sha256("\0".join(sorted(strings)).encode()).hexdigest()


def split(rows):
    """Allocate groups within each source before looking at detector outputs."""
    groups = defaultdict(list)
    ids = set()
    for r in rows:
        key = str(r["id"])
        if (key in ids or not key or not r["dataset"] or r["group"] is None or
                not str(r["group"]) or r.get("split","dev") != "dev" or
                r["gold"] not in (0,1) or r["has_bio"] not in (0,1)):
            raise ValueError("Need unique, grouped and labeled dev rows")
        ids.add(key)
        groups[str(r["group"])].append(r)
    by_source = defaultdict(list)
    for key, members in groups.items():
        by_source[tuple(sorted({str(r["dataset"]) for r in members}))].append(key)
    if any(sum(any(bool(r["gold"]) == label for r in members)
               for members in groups.values()) < 2 for label in (True,False)):
        raise ValueError("Each class must occur in two or more dev groups")
    for attempt in range(256):
        # Retry only on missing labels in a half, e.g. for tiny smoke cohorts.
        chosen = set()
        for source in sorted(by_source):
            def priority(key):
                return hashlib.sha256(f"{SEED}:{attempt}:{key}".encode()).digest()
            keys = sorted(by_source[source], key=priority)
            n = len(keys)//2 + (len(keys)%2)*(priority(keys[0])[1] % 2)
            chosen.update(keys[:n])
        parts = [[],[]]
        for key in sorted(groups):
            parts[int(key not in chosen)].extend(sorted(groups[key],key=lambda r:str(r["id"])))
        if all({bool(r["gold"]) for r in part} == {False,True} for part in parts):
            return parts
    raise ValueError("Could not separate both dev classes while preserving groups")


def _describe(rows):
    keys = {str(r["group"]) for r in rows}
    return dict(n=len(rows), positive=sum(int(r["gold"]) for r in rows),
                groups=len(keys), groups_sha256=_digest(keys),
                ids_sha256=_digest(str(r["id"]) for r in rows),
                datasets=dict(Counter(str(r["dataset"]) for r in rows)))


def _train(rows, steps):
    """Full-batch BCE, deterministic uniform softmax initialization, no minibatches."""
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.tensor([r["features"] for r in rows],dtype=torch.float64,device="cpu")
        y = torch.tensor([int(r["gold"]) for r in rows],dtype=torch.float64,device="cpu")
        logits = torch.zeros(len(CHANNELS),requires_grad=True,dtype=x.dtype,device="cpu")
        opt = torch.optim.Adam([logits],lr=.04)
        def objective():
            p = (x @ logits.softmax(0)).clamp(1e-10,1-1e-10)
            return torch.nn.functional.binary_cross_entropy(p,y)
        start = objective().item()
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = objective()
            loss.backward()
            if step == 0:
                grad_norm = logits.grad.norm().item()
            opt.step()
        final = objective().item()
        weights = logits.softmax(0).detach().tolist()
    if not all(math.isfinite(z) for z in [start,final,grad_norm,*weights]):
        raise ValueError("Invalid learned top-k fit")
    return weights, dict(loss_start=start,loss_end=final,first_grad_norm=grad_norm,
                         flat_fit=max(weights)-min(weights)<1e-8)


def _metrics(tp,fp,positive):
    return dict(tp=tp, fp=fp, fn=positive-tp, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/positive)


def _choose(candidates, positive, baseline):
    """Maximize micro recall subject to the original response precision.

    Include every tied score together. Among equally successful choices prefer
    fewer false positives, then the threshold closest to the fixed baseline.
    """
    base_tp,base_fp = baseline["tp"],baseline["fp"]
    by_score = defaultdict(Counter)
    for value,truth in candidates:
        by_score[value][bool(truth)] += 1
    tp = fp = 0
    best, point = None,None
    for threshold in sorted(set(by_score)|{.5},reverse=True):
        tp += by_score[threshold][True]
        fp += by_score[threshold][False]
        if threshold == .5:
            fixed = _metrics(tp,fp,positive)
        if not tp or tp*base_fp < base_tp*fp:
            continue
        key = (tp,-fp,-abs(threshold-.5),threshold)
        if best is None or key>best:
            best,point=key,dict(threshold=threshold,**_metrics(tp,fp,positive))
    if not base_tp and not base_fp:
        reason = "undefined_baseline_precision"
    elif best is None:
        reason = "precision_target_infeasible"
    else:
        return dict(**point,feasible=True,fallback=None,fixed=fixed)
    # This can occur for very small smokes. Never label the fallback as feasible.
    return dict(threshold=.5,**fixed,feasible=False,fallback=reason,fixed=fixed)


def fit(rows, smoke=False):
    """Return a JSON-safe model and both validation-time operating points."""
    rows = list(rows)
    train,cal = split(rows)
    for r in rows:
        x = r["features"]
        if (len(x)!=len(CHANNELS) or not all(0<=float(z)<=1 for z in (*x,r["topk"],r["g"]))
                or not math.isclose(x[6],r["topk"],abs_tol=1e-6)):
            raise ValueError(f"{r['id']}: invalid poolers or inconsistent frozen top-k")
    steps = 8 if smoke else 250
    weights,history = _train(train,steps)
    state = dict(version=1,seed=SEED,smoke=bool(smoke),updates=steps,gate=GATE,
                 channels=list(CHANNELS),weights=weights,objective="dev_response_bce",
                 fit={**_describe(train),**history})
    # Gate-closed and BIO-empty rows can never produce a positive response flag.
    eligible = [r for r in cal if r["g"]>=GATE and r["has_bio"]]
    selected = [r for r in eligible if r["topk"]>=.5]
    positive = sum(int(r["gold"]) for r in cal)
    tp = sum(int(r["gold"]) for r in selected)
    baseline = _metrics(tp,len(selected)-tp,positive)
    control = _choose([(float(r["topk"]),r["gold"]) for r in eligible],positive,baseline)
    learned = _choose([(score(state,r),r["gold"]) for r in eligible],positive,baseline)
    changed = sum((score(state,r)>=learned["threshold"]) !=
                  (r["topk"]>=control["threshold"]) for r in eligible)
    state.update(threshold=learned["threshold"],control_threshold=control["threshold"],
                 calibration=dict(**_describe(cal),eligible=len(eligible),baseline=baseline,
                                  control=control,learned=learned,changed_vs_control=changed))
    return state
