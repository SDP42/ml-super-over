"""Final blend: teammate v4 probabilities (LightGBM + net, public 0.4559) with our corrected TabM, averaged over seeds.
TabM share from 2025 test-like validation against the teammate's LightGBM (#80). Label-free class weights.
Usage: python src/blend_v4_tabm.py <v4_probs.csv> <tabm share> <out name> <tabm npz> [<tabm npz> ...]"""
import sys

import numpy as np
import pandas as pd

from data import ART
from labelfree import tune_labelfree

L = ["dot", "single", "double", "four", "six", "wicket", "extra"]
lg = lambda p: np.log(np.clip(p, 1e-9, 1))
ids = pd.read_csv(ART.parent / "ml-super-over-dataset" / "sample_submission.csv").id.astype(str).values
V = pd.read_csv(sys.argv[1]).set_index("id").reindex(ids)[["p_" + c for c in L]].values
share = float(sys.argv[2])


def ld(f):
    z = np.load(f); m = {k: i for i, k in enumerate(z["id"].astype(str))}
    return z["p"][np.array([m[k] for k in ids])]


T = np.mean([lg(ld(f)) for f in sys.argv[4:]], axis=0)  # seed average in log space
lp = (1 - share) * lg(V) + share * T
e = np.exp(lp - lp.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
w = tune_labelfree(p)
sub = pd.DataFrame({"id": ids, "label": np.array(L)[(np.log(p) + w).argmax(1)]})
sub.to_csv(ART.parent / "submissions" / sys.argv[3], index=False)
print("seeds", len(sys.argv) - 4, "shares", sub.label.value_counts(normalize=True).reindex(L).round(3).to_dict())
