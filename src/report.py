"""Accuracy, precision and recall on 2025. Usage: python src/report.py gbm=1 [model=weight ...]

Class weights are tuned on half the matches and applied to the other half.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from blend import geo
from data import ART, LABELS
from metric import tune_weights

parts = [a.split("=") for a in sys.argv[1:]]
w = np.array([float(b) for _, b in parts])
Z = [np.load(ART / f"cv_{m}.npz") for m, _ in parts]
y, g, p = Z[0]["y"], Z[0]["g"], geo([z["p"] for z in Z], w / w.sum())
u, gi = np.unique(g, return_inverse=True)
half = (np.random.default_rng(0).permutation(len(u)) < len(u) // 2)[gi]
pred = np.zeros(len(y), int)
for a in (half, ~half):
    cw, _ = tune_weights(y[a], p[a])
    pred[~a] = (np.log(np.clip(p[~a], 1e-9, 1)) + cw).argmax(1)
print(classification_report(y, pred, target_names=LABELS, digits=3))
print(f"accuracy of plain most-likely class: {accuracy_score(y, p.argmax(1)):.3f}")
print(f"accuracy of always 'dot': {np.mean(y == 0):.3f}")
print("rows = truth, columns = predicted, % of truth")
print(pd.DataFrame(confusion_matrix(y, pred, normalize="true") * 100, LABELS, LABELS).round(0).astype(int))
