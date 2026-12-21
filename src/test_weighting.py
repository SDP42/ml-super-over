"""Reweight 2025 validation rows to the test's sampling (innings x over x wickets band), then
tune the class weights for macro-F1 under those row weights. Prints honest scores both ways.

Usage: python src/test_weighting.py gbm4s3 [out.csv test_name]
"""
import sys

import numpy as np
import pandas as pd

from data import ART, LABELS, load


def wf1(y, pred, s, k=7):
    cm = np.zeros((k, k)); np.add.at(cm, (y, pred), s)
    tp = np.diag(cm)
    return float(np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1e-9)))


def tune(y, lp, s, w0, rounds=4):
    w = w0.copy(); best = wf1(y, (lp + w).argmax(1), s)
    for step in np.geomspace(0.4, 0.03, rounds * 2):
        for j in range(7):
            for dlt in (-2 * step, -step, step, 2 * step):
                t = w.copy(); t[j] += dlt
                v = wf1(y, (lp + t).argmax(1), s)
                if v > best:
                    best, w = v, t
    return w


def key(d):
    return d.innings.astype(str) + "_" + d.over.astype(str) + "_" + pd.cut(d.wickets, [-1, 2, 4, 6, 10]).astype(str)


tr, te, _, _ = load()
z = np.load(ART / f"cv_{sys.argv[1]}.npz")
d = tr.set_index("id").loc[z["id"]].reset_index()
ratio = key(te).value_counts(normalize=True) / key(d).value_counts(normalize=True)
s = key(d).map(ratio).fillna(1).values
y, g, lp = z["y"], z["g"], np.log(np.clip(z["p"], 1e-9, 1))
w_plain = -np.log(z["p"].mean(0)) * 0.8
rng = np.random.default_rng(0); u = np.unique(g); res = {"plain": [], "test-weighted": []}
for r in range(6):  # tune on half the matches, score the other half (weighted F1), both ways
    half = np.isin(g, rng.choice(u, len(u) // 2, replace=False))
    for a, b in ((half, ~half), (~half, half)):
        res["plain"].append(wf1(y[b], (lp[b] + tune(y[a], lp[a], np.ones(a.sum()), w_plain)).argmax(1), s[b]))
        res["test-weighted"].append(wf1(y[b], (lp[b] + tune(y[a], lp[a], s[a], w_plain)).argmax(1), s[b]))
for k, v in res.items():
    print(f"{k:14s} weights -> test-weighted macro-F1 {np.mean(v):.4f} (sd {np.std(v):.4f})")
if len(sys.argv) > 2:
    w = tune(y, lp, s, w_plain)
    t = np.load(ART / f"test_{sys.argv[3]}.npz")
    pred = (np.log(np.clip(t["p"], 1e-9, 1)) + w).argmax(1)
    out = pd.DataFrame({"id": t["id"], "label": np.array(LABELS)[pred]})
    out.to_csv(sys.argv[2], index=False)
    print(sys.argv[2], out.label.value_counts(normalize=True).round(3).to_dict())
