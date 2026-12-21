"""Corrected final blend (Colab): LightGBM and TabM both trained without the rebuilt 2026 balls,
geometric 50/50 (the 4-fold best), class weights tuned label-free on the test probabilities.
Expects /content/mine/test_gbm_no26.npz, /content/out/test_tabm_no26.npz, /content/mine/labelfree.py."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/content/mine")
from labelfree import tune_labelfree  # noqa: E402

L = np.array(["dot", "single", "double", "four", "six", "wicket", "extra"])
g = np.load("/content/mine/test_gbm_no26.npz"); t = np.load("/content/out/test_tabm_no26.npz")
idx = {k: i for i, k in enumerate(t["id"])}; tp = t["p"][np.array([idx[k] for k in g["id"]])]
s = 0.5 * np.log(np.clip(g["p"], 1e-9, 1)) + 0.5 * np.log(np.clip(tp, 1e-9, 1))
e = np.exp(s - s.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
np.savez("/content/out/test_blend_no26.npz", id=g["id"], p=p)
w = tune_labelfree(p)
pred = (np.log(p) + w).argmax(1)
sub = pd.DataFrame({"id": g["id"], "label": L[pred]})
sub.to_csv("/content/out/final_no26.csv", index=False)
print("mean probs", dict(zip(L, p.mean(0).round(3))))
print("weights", np.round(w, 2))
print("label shares", sub.label.value_counts(normalize=True).round(3).to_dict())
