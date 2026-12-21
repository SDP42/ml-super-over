"""Logistic stack of the cvsim out-of-fold predictions, cross-fitted by match, against the geometric blend.

Usage: python src/stack_sim.py base2sim xgbsim gbm2sim sightdsim tabmsim tabm7sim
Optional env W="0.089,0.064,..." gives the geometric blend weights to compare with.
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from blend import geo, logloss
from data import ART
from metric import honest_score, match_weights


def load(names):
    Z = [np.load(ART / f"cv_{n}.npz", allow_pickle=True) for n in names]
    order = np.argsort(Z[0]["id"])
    ps = []
    for z in Z:
        o = np.argsort(z["id"])
        assert (z["id"][o] == Z[0]["id"][order]).all()
        ps.append(z["p"][o])
    return ps, Z[0]["y"][order], Z[0]["g"][order]


def features(ps):
    return np.hstack([np.log(np.clip(p, 1e-6, 1)) for p in ps])


def stack_oof(ps, y, g, C):
    X = features(ps)
    out = np.zeros_like(ps[0])
    sw = match_weights(g)
    for tr, te in GroupKFold(4).split(X, y, g):
        m = LogisticRegression(C=C, max_iter=2000)
        m.fit(X[tr], y[tr], sample_weight=sw[tr] / sw[tr].mean())
        out[te] = m.predict_proba(X[te])
    return out


if __name__ == "__main__":
    names = sys.argv[1:]
    ps, y, g = load(names)
    sw = match_weights(g)
    wl = lambda p: float(-(sw * np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))).sum() / sw.sum())
    w = np.array([float(x) for x in os.environ["W"].split(",")]) if "W" in os.environ else np.ones(len(ps)) / len(ps)
    pb = geo(ps, w / w.sum())
    print(f"geo blend  logloss {logloss(y, pb):.4f} wll {wl(pb):.4f} F1 {honest_score(y, pb, g, tune_sw=True, eval_sw=True, reps=5):.4f}", flush=True)
    for C in [0.01, 0.1, 1.0]:
        p = stack_oof(ps, y, g, C)
        print(f"stack C={C:<5} logloss {logloss(y, p):.4f} wll {wl(p):.4f} F1 {honest_score(y, p, g, tune_sw=True, eval_sw=True, reps=5):.4f}", flush=True)
