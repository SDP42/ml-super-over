"""Class-prior calibration for the test's sampling (one innings at random, then one death-over ball).

Under that sampling wickets are ~10% of balls, but models trained on all balls predict ~8.5%. Fit 7 additive
log-biases b minimising test-like weighted log loss of softmax(log p + b) on 2025 out-of-fold rows, then
check on held-out match halves that macro-F1 (label-free class weights) improves.
"""
import numpy as np
from scipy.optimize import minimize


def apply(p, b):
    q = np.log(np.clip(p, 1e-9, 1)) + b
    q = np.exp(q - q.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


def fit(p, y, sw):
    lp = np.log(np.clip(p, 1e-9, 1))

    def f(b):
        q = lp + b
        q = q - np.log(np.exp(q - q.max(1, keepdims=True)).sum(1, keepdims=True)) - q.max(1, keepdims=True)
        return -(sw * q[np.arange(len(y)), y]).sum() / sw.sum()

    b = minimize(f, np.zeros(p.shape[1]), method="L-BFGS-B").x
    return b - b.mean()


def check(p, y, sw, g, reps=10, seed=0):
    """Fit on half the matches, score the other half; returns mean F1 gain and its sd."""
    from metric import macro_f1, tune_weights_unlabeled
    rng = np.random.default_rng(seed)
    u = np.unique(g)
    gains, base, cal = [], [], []
    for _ in range(reps):
        h = np.isin(g, rng.choice(u, len(u) // 2, replace=False))
        b = fit(p[h], y[h], sw[h])
        pe, ce = p[~h], apply(p[~h], b)
        w0, _ = tune_weights_unlabeled(pe, sw=sw[~h])
        w1, _ = tune_weights_unlabeled(ce, sw=sw[~h])
        f0 = macro_f1(y[~h], (np.log(pe) + w0).argmax(1), w=sw[~h])
        f1 = macro_f1(y[~h], (np.log(ce) + w1).argmax(1), w=sw[~h])
        base.append(f0), cal.append(f1), gains.append(f1 - f0)
    return np.mean(base), np.mean(cal), np.mean(gains), np.std(gains)
