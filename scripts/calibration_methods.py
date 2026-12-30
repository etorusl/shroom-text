"""Frozen-detector calibration. Only the caller chooses operating thresholds.

Fit on one development partition at a time. Scores are computed for all answers,
including those for which the downstream BIO decoder would return no spans.
All fitted parameters and normalization statistics are JSON serializable.
"""
import numpy as np
import torch

METHODS = ("baseline", "grid", "platt", "isotonic", "beta",
           "joint_bce", "joint_brier", "mlp_bce", "mlp_brier")
FEATURES = ("gate", "top5pct", "top1pct", "top10pct", "max_p", "mean_p", "std_p",
            "log1p_response_chars", "log1p_context_tokens")
_EPS = 1e-6
_L2 = 1e-3
_WIDTH = 8


def _check(method, X):
    if method not in METHODS:
        raise ValueError(f"Unknown calibration method {method!r}")
    x = np.asarray(X, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite matrix with columns {FEATURES}")
    if (x < 0).any() or (x[:, :7] > 1).any():
        raise ValueError("Invalid probability or length features")
    return x


def _isotonic(g, y):
    """Pool adjacent violators, weighting equal Gate scores by multiplicity."""
    values, inverse, counts = np.unique(g, return_inverse=True, return_counts=True)
    successes = np.bincount(inverse, weights=y)
    blocks = []
    for i, (n, k) in enumerate(zip(counts, successes)):
        start = i
        while blocks and blocks[-1][3] * n >= k * blocks[-1][2]:
            start, _, size, total = blocks.pop()
            n += size
            k += total
        blocks.append((start, i, int(n), float(k)))
    # Keep both ends of a plateau. Interpolate between neighboring plateaus.
    knots, rates = [], []
    for start, stop, n, k in blocks:
        knots.append(float(values[start]))
        rates.append(k / n)
        if stop != start:
            knots.append(float(values[stop]))
            rates.append(k / n)
    return dict(knots=knots, rates=rates)


def _design(method, x):
    if method.startswith("mlp_"):
        return x
    p = np.clip(x[:, :2], _EPS, 1 - _EPS)
    if method == "beta":
        return np.column_stack((np.log(p[:, 0]), -np.log1p(-p[:, 0])))
    logits = np.log(p) - np.log1p(-p)
    return logits[:, :1] if method == "platt" else logits


def _optimize(method, X, y, seed, smoke):
    """Deterministic CPU fit. The paired BCE and Brier runs share initialization."""
    design = _design(method, X)
    mean, scale = design.mean(axis=0), design.std(axis=0)
    scale[scale < 1e-10] = 1.
    x = torch.from_numpy((design - mean) / scale)
    target = torch.tensor(y, dtype=torch.float64, device="cpu")
    mlp = method.startswith("mlp_")
    brier = method.endswith("_brier")
    monotone = method in ("platt", "beta")
    rng = torch.Generator(device="cpu").manual_seed(int(seed))

    def initial(shape):
        return torch.randn(*shape, dtype=x.dtype, device="cpu", generator=rng) / np.sqrt(shape[0])

    if mlp:
        hidden = initial((x.shape[1], _WIDTH)).requires_grad_()
        offset = x.new_zeros(_WIDTH, requires_grad=True)
        weights = initial((_WIDTH,)).requires_grad_()
    else:
        weights = x.new_zeros(x.shape[1], requires_grad=True)
    bias = torch.logit(target.mean()).requires_grad_()
    parameters = [weights, bias] + ([hidden, offset] if mlp else [])
    optimizer = torch.optim.LBFGS(parameters, max_iter=5 if smoke else 80,
                                  history_size=10, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-8, tolerance_change=1e-11)

    def slopes():
        # Positive slopes keep the two parametric Gate-only controls monotone.
        return torch.nn.functional.softplus(weights) if monotone else weights

    def objective():
        z = torch.tanh(x @ hidden + offset) if mlp else x
        w = slopes()
        logits = z @ w + bias
        if brier:
            error = (logits.sigmoid() - target).square().mean()
        else:
            error = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        penalty = w.square().sum()
        if mlp:
            penalty = penalty + hidden.square().sum()
        return error + .5 * _L2 * penalty

    def closure():
        optimizer.zero_grad(set_to_none=True)
        value = objective()
        value.backward()
        return value

    before = optimizer.step(closure).item()
    after = objective().item()
    if not np.isfinite([before, after]).all() or after > before + 1e-9:
        raise ArithmeticError(f"Invalid {method} fit: {before} -> {after}")
    state = dict(mean=mean.tolist(), scale=scale.tolist(), weights=slopes().detach().tolist(),
                 bias=bias.item(), loss="brier" if brier else "bce", l2=_L2,
                 objective_start=before, objective_end=after,
                 iterations=optimizer.state[weights]["n_iter"])
    if mlp:
        state.update(hidden=hidden.detach().tolist(), offset=offset.detach().tolist())
    return state


def fit(method, X, y, *, seed=13, smoke=False):
    """Fit on development features and binary labels for any error in the answer."""
    x = _check(method, X)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0., 1.]):
        raise ValueError("Expected one binary label per row and both classes in the fitting fold")
    state = dict(method=method, n_fit=len(x), seed=int(seed), smoke=bool(smoke))
    if method == "isotonic":
        state.update(_isotonic(x[:, 0], y))
    elif method not in ("baseline", "grid"):
        with torch.inference_mode(False), torch.enable_grad():
            state.update(_optimize(method, x, y, seed, smoke))
    return state


def predict(state, X):
    """Return one score per row. Baseline/grid scores are diagnostic only."""
    method = state["method"]
    x = _check(method, X)
    if method in ("baseline", "grid"):
        return np.minimum(x[:, 0], x[:, 1])
    if method == "isotonic":
        return np.interp(x[:, 0], state["knots"], state["rates"])
    z = (_design(method, x) - state["mean"]) / state["scale"]
    if method.startswith("mlp_"):
        z = np.tanh(z @ state["hidden"] + state["offset"])
    logits = z @ state["weights"] + state["bias"]
    if not np.isfinite(logits).all():
        raise ArithmeticError(f"Nonfinite {method} prediction")
    return np.exp(-np.logaddexp(0., -logits))
