"""Evaluate fixed response scores, filter decisions and decoded highlights separately."""
import numpy as np

if __package__:
    from . import decoder_metrics
    from .report_guardian_gate import scorer
else:
    import decoder_metrics
    from report_guardian_gate import scorer


ENGLISH = ("techqa", "cuad", "trivia")
CONTRASTS = ("move", "natural")


def probability_metrics(y, p):
    """All answers, including empty BIO. ECE uses ten bins, with 1 in the last bin."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    if (y.ndim != 1 or not y.size or y.shape != p.shape or not np.isin(y, [0, 1]).all()
            or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1):
        raise ValueError("Expected matched binary targets and finite probabilities in [0,1]")
    y = y.astype(np.float64)
    ranking = scorer([dict(label=label, g=prob) for label, prob in zip(y, p)])()
    reliability, ece = [], 0.0
    bins = np.minimum((10 * p).astype(int), 9)
    for i in range(10):
        mask = bins == i
        n = int(mask.sum())
        predicted = float(p[mask].mean()) if n else None
        observed = float(y[mask].mean()) if n else None
        if n:
            ece += n / len(p) * abs(predicted - observed)
        reliability.append(dict(low=i/10, high=(i+1)/10, n=n, mean_score=predicted,
                                positive_rate=observed))
    correct_prob = np.where(y, p, 1 - p)
    return dict(n=len(p), positive_rate=float(y.mean()), mean_score=float(p.mean()),
                brier=float(np.mean((p-y)**2)), nll=float(-np.log(correct_prob.clip(min=1e-12)).mean()),
                ece=ece, reliability=reliability, auroc=ranking["auroc"],
                average_precision=ranking["average_precision"])


def _summary(rows, scores, decisions, contrast=False):
    """Final response flags require an accepted answer with nonempty decoded BIO."""
    decisions = np.asarray(decisions)
    if decisions.shape != (len(rows),) or not np.isin(decisions, [0, 1]).all():
        raise ValueError("Expected one binary filter decision per answer")
    candidate = [dict(id=r["id"], labels=r["bio_spans"]) for r in rows]
    emitted = [p if ok else dict(id=p["id"], labels=[]) for p, ok in zip(candidate, decisions)]
    result = decoder_metrics.aggregate(rows, emitted)
    ceiling = decoder_metrics.aggregate(rows, candidate)
    y = [r["meta"]["gold"] for r in rows]
    positive = sum(y)
    hits = result["localization"]["answer_hits"]
    result["hit_recall"] = hits / max(1, positive)
    result["calibration"] = probability_metrics(y, scores)
    result["diagnostics"] = dict(
        positive=positive, accepted=int(decisions.sum()),
        accepted_empty=sum(bool(ok and not p["labels"]) for ok, p in zip(decisions, candidate)),
        positive_without_bio=ceiling["response"]["fn"],
        positive_bio_filtered=ceiling["response"]["tp"] - result["response"]["tp"],
        flagged_positive_without_hit=result["response"]["tp"] - hits,
        bio_recall_ceiling=ceiling["response"]["recall"],
        bio_hit_recall_ceiling=ceiling["localization"]["answer_hits"] / max(1, positive))
    if contrast:
        result["relocation"] = decoder_metrics.relocation(rows, emitted)
    return result


def report(sets, probabilities, accepted):
    """Return per-source metrics plus a micro average of the supplied English test sets.

    Scores describe the binary answer target before thresholding. For grid search
    the caller can supply a diagnostic score independent of the two decisions.
    """
    if (not sets or set(sets) - set(ENGLISH + CONTRASTS) or
            sets.keys() != probabilities.keys() or sets.keys() != accepted.keys()):
        raise ValueError("Missing or unexpected calibration suite")
    out = {}
    pooled, scores, decisions = [], [], []
    for name in ENGLISH + CONTRASTS:
        if name not in sets:
            continue
        rows = sets[name]
        out[name] = _summary(rows, probabilities[name], accepted[name], name in CONTRASTS)
        if name in ENGLISH:
            # IDs need only be unique within a suite.
            pooled.extend(dict(r, id=f"{name}:{r['id']}") for r in rows)
            scores.extend(probabilities[name])
            decisions.extend(accepted[name])
    if pooled:
        result = out["english"] = _summary(pooled, scores, decisions)
        lengths = [len(r["response"]) for r in pooled]
        result["length_slices"] = {}
        for name, mask in (("chars_lt_3", [n < 3 for n in lengths]),
                           ("chars_ge_500", [n >= 500 for n in lengths])):
            ix = [i for i, keep in enumerate(mask) if keep]
            if ix:
                part = _summary([pooled[i] for i in ix], [scores[i] for i in ix],
                                [decisions[i] for i in ix])
                result["length_slices"][name] = {
                    k: part[k] for k in ("n", "response", "hit_recall", "diagnostics")}
    return out
