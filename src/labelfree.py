"""Label-free class weights: choose additive log-weights w that maximise the macro-F1 the model itself expects
on a set of probabilities (no labels): for each class, expected TP = sum of p over rows predicted as that class,
expected positives = sum of p, predicted = count. Same coordinate ascent as metric.tune_weights."""
import numpy as np


def expected_f1(p, pred, k=7):
    f = []
    for c in range(k):
        m = pred == c
        tp = p[m, c].sum(); pos = p[:, c].sum(); n = m.sum()
        f.append(2 * tp / (pos + n) if pos + n else 0)
    return np.mean(f)


def tune_labelfree(p, rounds=4, grid=np.linspace(-1.5, 1.5, 31)):
    lp = np.log(np.clip(p, 1e-9, 1)); w = np.zeros(p.shape[1])
    for _ in range(rounds):
        for c in range(p.shape[1]):
            best = None
            for v in grid:
                w2 = w.copy(); w2[c] = v
                s = expected_f1(p, (lp + w2).argmax(1))
                if best is None or s > best[0]:
                    best = (s, v)
            w[c] = best[1]
    return w
