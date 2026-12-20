"""Blend model probabilities and report CV. Usage: python src/blend.py gbm nn [...]"""
import sys

import numpy as np

from data import ART
from metric import honest_score


def logloss(y, p):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()


def geo(ps, w):
    q = np.exp(sum(a * np.log(np.clip(p, 1e-9, 1)) for a, p in zip(w, ps)))
    return q / q.sum(1, keepdims=True)


if __name__ == "__main__":
    Z = [np.load(ART / f"cv_{n}.npz") for n in sys.argv[1:]]
    y, g, ps = Z[0]["y"], Z[0]["g"], [z["p"] for z in Z]
    assert all((z["id"] == Z[0]["id"]).all() for z in Z)
    for n, p in zip(sys.argv[1:], ps):
        print(f"{n:10s} logloss {logloss(y, p):.4f} macro-F1 {honest_score(y, p, g):.4f}")
    if len(ps) == 2:
        for a in (0.3, 0.4, 0.5, 0.6, 0.7):
            p = geo(ps, (a, 1 - a))
            print(f"{a:.1f}/{1 - a:.1f}    logloss {logloss(y, p):.4f} macro-F1 {honest_score(y, p, g):.4f}")
    else:
        p = geo(ps, [1 / len(ps)] * len(ps))
        print(f"equal      logloss {logloss(y, p):.4f} macro-F1 {honest_score(y, p, g):.4f}")
