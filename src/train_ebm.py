"""Explainable Boosting Machine (InterpretML, MIT): additive per-feature shapes plus a few
pairwise interactions. A different inductive bias from deep trees, meant as a stacking input.

Usage: python src/train_ebm.py cv 1     (fold 0 only; cv 4 for all folds)
"""
import sys
import time

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier

from data import ART
from metric import honest_score


def run(f):
    t = time.time()
    d, X, y, tr, te, _ = pd.read_pickle(ART / f"table_{f}.pkl")
    m = ExplainableBoostingClassifier(interactions=10, max_bins=128, outer_bags=4, learning_rate=0.05,
                                      max_rounds=3000, early_stopping_rounds=50, n_jobs=4, random_state=0)
    m.fit(X[tr], y[tr])
    p = m.predict_proba(X[te])
    print(f"  fold {f} logloss {-np.log(np.clip(p[np.arange(te.sum()), y[te]], 1e-9, 1)).mean():.4f} {time.time() - t:.0f}s", flush=True)
    return d[te], y[te], p


R = [run(f) for f in range(int(sys.argv[2]))]
y = np.concatenate([r[1] for r in R]); p = np.concatenate([r[2] for r in R])
g = np.concatenate([r[0].group.values for r in R]).astype(str)
print(f"ebm: logloss {-np.log(p[np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, p, g):.4f}")
np.savez(ART / "cv_ebm.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
