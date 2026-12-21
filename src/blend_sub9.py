"""Blend our corrected models with the teammate's FINAL_sub9 probabilities.
Blend weight chosen on 2025 out-of-fold rows scored the test-like way (weight 1/(2 x balls in the innings)),
with honest half-splits by match; test labels use label-free class weights.
Usage: python src/blend_sub9.py <sub9_oof.csv> <sub9_test.csv> [our_test.npz]"""
import sys

import numpy as np
import pandas as pd

from data import ART
from labelfree import tune_labelfree

L = ["dot", "single", "double", "four", "six", "wicket", "extra"]
lg = lambda p: np.log(np.clip(p, 1e-9, 1))


def wf1(y, pred, s):
    f = []
    for c in range(7):
        tp = s[(pred == c) & (y == c)].sum(); fp = s[(pred == c) & (y != c)].sum(); fn = s[(pred != c) & (y == c)].sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0)
    return np.mean(f)


def tune(y, lp, s, rounds=3, grid=np.linspace(-1.5, 1.5, 31)):
    w = np.zeros(7)
    for _ in range(rounds):
        for c in range(7):
            best = max(grid, key=lambda v: wf1(y, (lp + np.where(np.arange(7) == c, v, w)).argmax(1), s))
            w[c] = best
    return w


oof = pd.read_csv(sys.argv[1]); te = pd.read_csv(sys.argv[2])
ours = np.load(ART / "cv_gbm4s3.npz")
idx = {k: i for i, k in enumerate(ours["id"])}
oof = oof[oof.id.isin(idx)].reset_index(drop=True)
j = np.array([idx[k] for k in oof.id])
y = oof.y.values if np.issubdtype(oof.y.dtype, np.number) else oof.y.map({l: i for i, l in enumerate(L)}).values
s = oof.test_like_weight.values; g = oof.match_id.astype(str).values
A_, B_ = lg(ours["p"][j]), lg(oof[L].values)
print("rows", len(oof))
rng = np.random.default_rng(0); u = np.unique(g); res = {}
for a in (0, 0.3, 0.5, 0.7, 1.0):
    lp = a * A_ + (1 - a) * B_; sc = []
    for r in range(3):
        half = np.isin(g, rng.choice(u, len(u) // 2, replace=False))
        for P, Q in ((half, ~half), (~half, half)):
            w = tune(y[P], lp[P], s[P]); sc.append(wf1(y[Q], (lp[Q] + w).argmax(1), s[Q]))
    res[a] = np.mean(sc); print(f"our weight {a}: test-like honest macro-F1 {res[a]:.4f}", flush=True)
a = max(res, key=res.get); print("chosen our weight", a)
ourt = np.load(sys.argv[3] if len(sys.argv) > 3 else ART / "test_gbm_no26_6.npz")
ti = {k: i for i, k in enumerate(ourt["id"])}
pt = a * lg(ourt["p"][np.array([ti[k] for k in te.id])]) + (1 - a) * lg(te[L].values)
e = np.exp(pt - pt.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
w = tune_labelfree(p); pred = np.array(L)[(np.log(p) + w).argmax(1)]
sub = pd.DataFrame({"id": te.id, "label": pred}); sub.to_csv("submissions/candidate_blend_ours_sub9.csv", index=False)
print("shares", sub.label.value_counts(normalize=True).reindex(L).round(3).to_dict())
