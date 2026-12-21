"""Fit the logistic stacker on all out-of-fold predictions, apply it to the test set, write a CSV.

Usage: python src/stack_submit.py out.csv gbm4 realmlp [tabm ...]
Needs cv_<name>.npz and test_<name>.npz for every name. Class weights are tuned on the
stacker's own cross-validated predictions, so they match what the test predictions look like.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from data import ART, LABELS
from metric import honest_score, tune_weights

out, names = sys.argv[1], sys.argv[2:]
ref = np.load(ART / f"cv_{names[-1]}.npz")
y, g = ref["y"], ref["g"]


def align(z, ids):
    idx = {k: i for i, k in enumerate(z["id"])}
    return z["p"][np.array([idx[k] for k in ids])]


lg = lambda p: np.log(np.clip(p, 1e-6, 1))
F = np.hstack([lg(align(np.load(ART / f"cv_{n}.npz"), ref["id"])) for n in names])
T0 = np.load(ART / f"test_{names[0]}.npz")
T = np.hstack([lg(align(np.load(ART / f"test_{n}.npz"), T0["id"])) for n in names])
oof = np.zeros((len(y), 7))
for a, b in GroupKFold(5).split(F, y, g):
    oof[b] = LogisticRegression(max_iter=2000).fit(F[a], y[a]).predict_proba(F[b])
print("stack honest macro-F1", round(honest_score(y, oof, g), 4))
w, _ = tune_weights(y, oof)
pt = LogisticRegression(max_iter=2000).fit(F, y).predict_proba(T)
pred = (np.log(np.clip(pt, 1e-9, 1)) + w).argmax(1)
sub = pd.DataFrame({"id": T0["id"], "label": np.array(LABELS)[pred]})
sub.to_csv(out, index=False)
print(out, sub.label.value_counts(normalize=True).round(3).to_dict())
