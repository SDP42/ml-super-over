"""Multinomial logistic regression on the numeric feature table (scaled), for blending.
Usage: python src/train_linear.py cv 4 | full"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data import ART
from metric import honest_score
from train_gbm import build


def run(f):
    t = time.time()
    d, X, y, tr, te, _ = build(f)
    X = pd.get_dummies(X, columns=[c for c in X.columns if str(X[c].dtype) == "category"], dummy_na=True).astype("float32")
    X = X.fillna(X[tr].median())
    sc = StandardScaler().fit(X[tr])
    m = LogisticRegression(C=0.5, max_iter=400).fit(np.clip(sc.transform(X[tr]), -6, 6), y[tr])
    p = m.predict_proba(np.clip(sc.transform(X[te]), -6, 6))
    if f is not None:
        print(f"  linear fold {f} logloss {-np.log(np.clip(p[np.arange(te.sum()), y[te]], 1e-9, 1)).mean():.4f} {time.time() - t:.0f}s", flush=True)
    return d[te], y[te], p


if sys.argv[1] == "cv":
    R = [run(f) for f in range(int(sys.argv[2]))]
    y = np.concatenate([r[1] for r in R]); p = np.concatenate([r[2] for r in R]); g = np.concatenate([r[0].group.values for r in R]).astype(str)
    print(f"linear: macro-F1 {honest_score(y, p, g):.4f}", flush=True)
    np.savez(ART / "cv_linear.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
else:
    d, _, p = run(None)
    np.savez(ART / "test_linear.npz", id=d.id.values.astype(str), p=p)
