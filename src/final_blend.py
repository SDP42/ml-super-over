"""Final blend on Colab. Geometric blends of every model that has 4-fold out-of-fold and test predictions,
scored on the rows that all of them share (the 4 TabM folds). Weights are fitted on log loss (Powell),
then scored with the honest macro-F1. Writes one CSV per chosen blend.
Expects /content/mine/{cv,test}_*.npz, /content/mine/metric.py and /content/out/cv_tabm*_f*.npz."""
import glob
import itertools
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, "/content/mine")
from metric import honest_score, tune_weights  # noqa: E402

LABELS = ["dot", "single", "double", "four", "six", "wicket", "extra"]
lg = lambda p: np.log(np.clip(p, 1e-9, 1))


def folds(pattern):
    T = [np.load(f) for f in sorted(glob.glob(pattern))]
    return {k: np.concatenate([t[k] for t in T]) for k in ("id", "y", "p", "g")} if len(T) == 4 else None


cv = {"gbm": dict(np.load("/content/mine/cv_gbm4s3.npz")), "linear": dict(np.load("/content/mine/cv_linear.npz")),
      "extra": dict(np.load("/content/mine/cv_gbm_extra.npz")), "tabm": folds("/content/out/cv_tabm_f*.npz")}
s1 = folds("/content/out/cv_tabm_s1_f*.npz")
if s1 is not None:
    cv["tabm1"] = s1
test = {"gbm": "/content/mine/test_gbm4.npz", "linear": "/content/mine/test_linear.npz", "extra": "/content/mine/test_gbm_extra.npz",
        "tabm": "/content/out/test_tabm.npz", "tabm1": "/content/out/test_tabm_s1.npz"}
ids = cv["tabm"]["id"]; y = cv["tabm"]["y"]; g = cv["tabm"]["g"]


def al(z, keys):
    idx = {k: i for i, k in enumerate(z["id"])}
    return z["p"][np.array([idx[k] for k in keys])]


L = {n: lg(al(z, ids)) for n, z in cv.items()}
if "tabm1" in L:  # two TabM seeds count as one averaged model
    L["tabm"] = (L["tabm"] + L.pop("tabm1")) / 2


def geo(L, w):
    s = sum(w[n] * L[n] for n in w); e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


ll = lambda p: -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()
res = []
names = list(L)
for r in range(1, len(names) + 1):
    for combo in itertools.combinations(names, r):
        if "gbm" not in combo:
            continue
        f = lambda v: ll(geo(L, dict(zip(combo, np.abs(v) / np.abs(v).sum()))))
        v = minimize(f, np.ones(len(combo)), method="Powell").x if r > 1 else np.ones(1)
        w = dict(zip(combo, np.round(np.abs(v) / np.abs(v).sum(), 3)))
        p = geo(L, w)
        res.append((ll(p), honest_score(y, p, g), w))
        print(f"{round(res[-1][0], 4)}  F1 {round(res[-1][1], 4)}  {w}", flush=True)
res.sort(key=lambda r: -r[1])
print("\nbest by F1:", res[0])
best_ll = min(res, key=lambda r: r[0]); print("best by log loss:", best_ll)
for tag, (_, _, w) in (("f1", res[0]), ("ll", best_ll)):
    ref = np.load(test["gbm"]); tid = ref["id"]
    LT = {}
    for n in w:
        if n == "tabm":
            P = [lg(al(np.load(f), tid)) for f in (test["tabm"], test["tabm1"]) if glob.glob(f)]
            LT[n] = sum(P) / len(P)
        else:
            LT[n] = lg(al(np.load(test[n]), tid))
    cw, _ = tune_weights(y, geo(L, w))
    pred = (np.log(geo(LT, w)) + cw).argmax(1)
    sub = pd.DataFrame({"id": tid, "label": np.array(LABELS)[pred]})
    sub.to_csv(f"/content/out/final_{tag}.csv", index=False)
    print("wrote", tag, w, sub.label.value_counts(normalize=True).round(3).to_dict())
