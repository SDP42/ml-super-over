"""CatBoost on the same feature table as LightGBM (no raw ids), for blending.

Usage: python src/train_catfeat.py cv 4   |   python src/train_catfeat.py full
"""
import os
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from data import ART
from metric import honest_score
from train_gbm import build

TH = int(os.environ.get("THREADS", 8))
ITERS = int(os.environ.get("ITERS", 600))


def run(f):
    t = time.time()
    d, X, y, tr, te, _ = build(f)
    m = CatBoostClassifier(loss_function="MultiClass", iterations=ITERS, learning_rate=float(os.environ.get("LR", 0.15)), depth=6, l2_leaf_reg=5,
                           border_count=128, thread_count=TH, verbose=0, random_seed=0)
    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(str)
    m.set_params(cat_features=cats)
    m.fit(X[tr], y[tr])
    p = m.predict_proba(X[te])
    if f is not None:
        print(f"  cat fold {f} logloss {-np.log(np.clip(p[np.arange(te.sum()), y[te]], 1e-9, 1)).mean():.4f} {time.time() - t:.0f}s", flush=True)
        np.savez(ART / f"cv_catfeat_f{f}.npz", id=d[te].id.values.astype(str), y=y[te], p=p, g=d[te].group.values.astype(str))
    return d[te], y[te], p


if sys.argv[1] == "cv":
    R = [run(f) for f in range(int(sys.argv[2]))]
    y = np.concatenate([r[1] for r in R]); p = np.concatenate([r[2] for r in R])
    g = np.concatenate([r[0].group.values for r in R]).astype(str)
    print(f"catfeat: macro-F1 {honest_score(y, p, g):.4f}", flush=True)
    np.savez(ART / "cv_catfeat.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
else:
    d, _, p = run(None)
    np.savez(ART / "test_catfeat.npz", id=d.id.values.astype(str), p=p)
