"""Macro-F1 decision rule: argmax of class weight x probability."""
import numpy as np


def macro_f1(y, pred, k=7, w=None):
    cm = np.bincount(y * k + pred, weights=w, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    return float(np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)))


def tune_weights(y, p, rounds=4, sw=None):
    """Coordinate ascent on log class weights, starting from inverse prevalence. sw: row weights."""
    lp = np.log(np.clip(p, 1e-9, 1))
    w = -np.log(p.mean(0)) * 0.8
    best = macro_f1(y, (lp + w).argmax(1), w=sw)
    for step in np.geomspace(0.4, 0.03, rounds * 2):
        for j in range(p.shape[1]):
            for delta in (-2 * step, -step, step, 2 * step):
                t = w.copy()
                t[j] += delta
                s = macro_f1(y, (lp + t).argmax(1), w=sw)
                if s > best:
                    best, w = s, t
    return w - w.mean(), best


def match_weights(groups):
    """1 / balls of the match: test holds one random ball per match."""
    u, g, c = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / c[g]


def honest_score(y, p, groups, reps=3, seed=0, tune_sw=False, eval_sw=False):
    """Tune weights on half the matches, score the other half, both ways."""
    sw = match_weights(groups)
    rng = np.random.default_rng(seed)
    u, g = np.unique(groups, return_inverse=True)
    out = []
    for _ in range(reps):
        h = rng.permutation(len(u)) < len(u) // 2
        a = h[g]
        for tr in (a, ~a):
            w, _ = tune_weights(y[tr], p[tr], sw=sw[tr] if tune_sw else None)
            out.append(macro_f1(y[~tr], (np.log(np.clip(p[~tr], 1e-9, 1)) + w).argmax(1), w=sw[~tr] if eval_sw else None))
    return float(np.mean(out))


def expected_macro_f1(p, pred, sw=None):
    """Plug-in macro-F1 from probabilities alone: E[TP] = sum of p over rows predicted as the class."""
    k = p.shape[1]
    w = np.ones(len(p)) if sw is None else sw
    onehot = np.eye(k)[pred] * w[:, None]
    tp = (onehot * p).sum(0)
    return float(np.mean(2 * tp / np.maximum(onehot.sum(0) + (p * w[:, None]).sum(0), 1e-9)))


def tune_weights_unlabeled(p, rounds=4, sw=None):
    """Class weights that maximise expected macro-F1 on unlabeled rows (e.g. the test set itself)."""
    lp = np.log(np.clip(p, 1e-9, 1))
    w = -np.log(p.mean(0)) * 0.8
    best = expected_macro_f1(p, (lp + w).argmax(1), sw)
    for step in np.geomspace(0.4, 0.03, rounds * 2):
        for j in range(p.shape[1]):
            for delta in (-2 * step, -step, step, 2 * step):
                t = w.copy()
                t[j] += delta
                s = expected_macro_f1(p, (lp + t).argmax(1), sw)
                if s > best:
                    best, w = s, t
    return w - w.mean(), best
