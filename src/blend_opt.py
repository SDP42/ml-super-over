"""Find blend weights by validation log loss, then report honest match-weighted macro-F1.

Usage: python src/blend_opt.py base2sim tabmsim xgbsim
"""
import sys

import numpy as np
from scipy.optimize import minimize

from blend import geo, logloss
from data import ART
from metric import honest_score

Z = [np.load(ART / f"cv_{n}.npz", allow_pickle=True) for n in sys.argv[1:]]
order = np.argsort(Z[0]["id"])
for z in Z[1:]:
    assert (np.sort(z["id"]) == Z[0]["id"][order]).all()
ps = []
for z in Z:
    o = np.argsort(z["id"])
    ps.append(z["p"][o])
y, g = Z[0]["y"][order], Z[0]["g"][order]
for n, p in zip(sys.argv[1:], ps):
    print(f"{n:12s} logloss {logloss(y, p):.4f} F1 {honest_score(y, p, g, tune_sw=True, eval_sw=True):.4f}", flush=True)


def f(a):
    w = np.exp(a) / np.exp(a).sum()
    return logloss(y, geo(ps, w))


r = minimize(f, np.zeros(len(ps)), method="Powell", options={"xtol": 1e-2, "ftol": 1e-7})
w = np.exp(r.x) / np.exp(r.x).sum()
p = geo(ps, w)
print("weights", dict(zip(sys.argv[1:], np.round(w, 3))))
print(f"blend        logloss {logloss(y, p):.4f} F1 {honest_score(y, p, g, tune_sw=True, eval_sw=True, reps=5):.4f}")
