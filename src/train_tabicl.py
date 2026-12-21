"""TabICLv2, a pretrained in-context model for tables (GPU recommended, e.g. Colab T4).

Usage: python src/train_tabicl.py [cv|full] [context_rows]
TabICLv2 was pretrained on up to about 48K rows and 100 columns, so it sees a compact
feature set and a random sample of training rows as its context.
"""
import sys
import time

import numpy as np
import pandas as pd
from tabicl import TabICLClassifier

from data import ART
from features import CATS
from metric import honest_score
from train_gbm import build

KEEP = ("mxTot_", "batE_", "bowlE_")


def compact(X):
    base = [c for c in X.columns if not c.endswith(tuple(f"_{s}" for s in ("n",))) and "E_" not in c and not c.startswith("mx")]
    cols = base + [c for c in X.columns if c.startswith(KEEP) and not c.endswith("_n")]
    Z = X[cols].copy()
    for c in CATS:
        Z[c] = Z[c].cat.codes.replace(-1, np.nan)
    return Z.astype("float32")


def run(val_fold, n_ctx, seed=0):
    t = time.time()
    d, X, y, tr, te, _ = build(val_fold)
    Z = compact(X)
    idx = np.random.default_rng(seed).choice(np.where(tr)[0], n_ctx, replace=False)
    clf = TabICLClassifier(n_estimators=4, batch_size=2, random_state=seed)
    clf.fit(Z.values[idx], y[idx])
    rows = np.where(te)[0]
    p = np.concatenate([clf.predict_proba(Z.values[b]) for b in np.array_split(rows, max(1, len(rows) // 4000))])
    print(f"  {Z.shape[1]} columns, {n_ctx} context rows, {time.time() - t:.0f}s", flush=True)
    return d[te], y[te], p


if __name__ == "__main__":
    n_ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
    if sys.argv[1] == "cv":
        R = [run(f, n_ctx) for f in (0, 1)]
        y, p = (np.concatenate([r[i] for r in R]) for i in (1, 2))
        g = np.concatenate([r[0].match_id.values for r in R]).astype(str)
        print(f"tabicl: logloss {-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean():.4f} macro-F1 {honest_score(y, p, g):.4f}")
        np.savez(ART / "cv_tabicl.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
    else:
        d, _, p = run(None, n_ctx)
        np.savez(ART / "test_tabicl.npz", id=d.id.values.astype(str), p=p)
