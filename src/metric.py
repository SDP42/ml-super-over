"""Macro-F1 decision rule: argmax of class weight x probability."""
import numpy as np


def macro_f1(y, pred, k=7):
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    return float(np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)))


def tune_weights(y, p, rounds=4):
    """Coordinate ascent on log class weights, starting from inverse prevalence."""
    lp = np.log(np.clip(p, 1e-9, 1))
    w = -np.log(p.mean(0)) * 0.8
    best = macro_f1(y, (lp + w).argmax(1))
    for step in np.geomspace(0.4, 0.03, rounds * 2):
        for j in range(p.shape[1]):
            for delta in (-2 * step, -step, step, 2 * step):
                t = w.copy()
                t[j] += delta
                s = macro_f1(y, (lp + t).argmax(1))
                if s > best:
                    best, w = s, t
    return w - w.mean(), best


def honest_score(y, p, groups, reps=3, seed=0):
    """Tune weights on half the matches, score the other half, both ways."""
    rng = np.random.default_rng(seed)
    u, g = np.unique(groups, return_inverse=True)
    out = []
    for _ in range(reps):
        h = rng.permutation(len(u)) < len(u) // 2
        a = h[g]
        for tr in (a, ~a):
            w, _ = tune_weights(y[tr], p[tr])
            out.append(macro_f1(y[~tr], (np.log(np.clip(p[~tr], 1e-9, 1)) + w).argmax(1)))
    return float(np.mean(out))
