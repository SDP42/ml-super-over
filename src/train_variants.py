"""Two LightGBM variants with different errors, for stacking:
ovr  - one binary model per outcome (sharper rare classes)
dart - multiclass with DART boosting (drops earlier trees while learning)

Usage: python src/train_variants.py ovr|dart cv 1     |   ovr|dart full
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np

from data import ART
from metric import honest_score
from train_gbm import P1, build

TH = int(os.environ.get("THREADS", 4))


def run(kind, f):
    t = time.time()
    d, X, y, tr, te, _ = build(f)
    if kind == "ovr":
        p = np.zeros((te.sum(), 7))
        for c in range(7):
            prm = {**P1, "objective": "binary", "num_threads": TH, "verbose": -1}
            prm.pop("num_class", None)
            m = lgb.train(prm, lgb.Dataset(X[tr], (y[tr] == c).astype(int)), 500)
            p[:, c] = m.predict(X[te])
        p /= p.sum(1, keepdims=True)
    else:
        prm = {**P1, "boosting": "dart", "drop_rate": 0.1, "skip_drop": 0.5, "learning_rate": 0.08, "num_threads": TH}
        p = lgb.train(prm, lgb.Dataset(X[tr], y[tr]), 400).predict(X[te])
    if f is not None:
        print(f"  {kind} fold {f} logloss {-np.log(np.clip(p[np.arange(te.sum()), y[te]], 1e-9, 1)).mean():.4f} {time.time() - t:.0f}s", flush=True)
    return d[te], y[te], p


kind, mode = sys.argv[1], sys.argv[2]
if mode == "cv":
    R = [run(kind, f) for f in range(int(sys.argv[3]))]
    y = np.concatenate([r[1] for r in R]); p = np.concatenate([r[2] for r in R])
    g = np.concatenate([r[0].group.values for r in R]).astype(str)
    print(f"{kind}: macro-F1 {honest_score(y, p, g):.4f}")
    np.savez(ART / f"cv_{kind}.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
else:
    d, _, p = run(kind, None)
    np.savez(ART / f"test_{kind}.npz", id=d.id.values.astype(str), p=p)
