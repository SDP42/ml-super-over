"""Final blend on Colab: geometric blends of 3-seed LightGBM, RealMLP and TabM, scored honestly on the
4 TabM folds; the best blend is applied to the test predictions and written as a CSV.
Expects /content/out/cv_tabm_f*.npz (+ test_tabm.npz) and /content/mine/ with our npz files and metric.py."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/content/mine")
from metric import honest_score, tune_weights  # noqa: E402

LABELS = ["dot", "single", "double", "four", "six", "wicket", "extra"]
T = [np.load(f) for f in sorted(glob.glob("/content/out/cv_tabm_f*.npz"))]
tid = np.concatenate([t["id"] for t in T]); y = np.concatenate([t["y"] for t in T]); g = np.concatenate([t["g"] for t in T])


def al(z, ids):
    idx = {k: i for i, k in enumerate(z["id"])}
    return z["p"][np.array([idx[k] for k in ids])]


lg = lambda p: np.log(np.clip(p, 1e-9, 1))
L = {"gbm": lg(al(np.load("/content/mine/cv_gbm4s3.npz"), tid)), "realmlp": lg(al(np.load("/content/mine/cv_realmlp.npz"), tid)),
     "tabm": lg(np.concatenate([t["p"] for t in T]))}
ll = lambda p: -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()


def geo(L, w):
    s = sum(v * L[n] for n, v in w.items()); e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


print("folds", len(T), "rows", len(y))
best = None
for w in [{"gbm": 1}, {"tabm": 1}, {"gbm": .7, "tabm": .3}, {"gbm": .6, "tabm": .4}, {"gbm": .5, "tabm": .5},
          {"gbm": .6, "tabm": .3, "realmlp": .1}, {"gbm": .5, "tabm": .35, "realmlp": .15}]:
    p = geo(L, w); s = honest_score(y, p, g)
    print(w, round(ll(p), 4), round(s, 4))
    if best is None or s > best[0]:
        best = (s, w)
print("best", best)
if os.path.exists("/content/out/test_tabm.npz"):
    w = best[1]; ref = np.load("/content/mine/test_gbm4.npz"); ids = ref["id"]
    LT = {"gbm": lg(ref["p"]), "realmlp": lg(al(np.load("/content/mine/test_realmlp.npz"), ids)),
          "tabm": lg(al(np.load("/content/out/test_tabm.npz"), ids))}
    cw, _ = tune_weights(y, geo(L, w))
    pred = (np.log(geo(LT, w)) + cw).argmax(1)
    sub = pd.DataFrame({"id": ids, "label": np.array(LABELS)[pred]})
    sub.to_csv("/content/out/blend_tabm.csv", index=False)
    print("wrote blend_tabm.csv", sub.label.value_counts(normalize=True).round(3).to_dict())
