"""Mitra-v2 (autogluon/mitra-classifier-2, Apache-2.0), a pretrained in-context tabular model, on a GPU.
It learns from a context of at most CTX rows, so each fold uses a class-stratified sample of the training rows
and the top FEATS features by LightGBM gain. Usage: python src/train_mitra.py 0 1 2 3 | test"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from data import ART
from train_gbm import P1, build

CTX = int(os.environ.get("CTX", 8192)); FEATS = int(os.environ.get("FEATS", 64)); OUT = os.environ.get("MOUT", "/content/out")


def run(f):
    t = time.time()
    d, X, y, tr, te, _ = build(f)
    X = X.copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(tr)
    sub = idx[rng.permutation(len(idx))[:60000]]
    imp = lgb.train({**P1, "num_threads": 8}, lgb.Dataset(X.iloc[sub], y[sub]), 150).feature_importance("gain")
    cols = list(X.columns[np.argsort(-imp)[:FEATS]])
    ctx = pd.Series(idx).groupby(y[idx]).apply(lambda s: s.sample(min(len(s), max(CTX * (s.size / len(idx)), 400) .__int__()), random_state=0)).values
    from autogluon.tabular import TabularPredictor
    tr_df = X.iloc[ctx][cols].assign(label=y[ctx])
    pr = TabularPredictor(label="label", problem_type="multiclass", eval_metric="log_loss", path=f"/content/ag_mitra_{f}", verbosity=1)
    pr.fit(tr_df, hyperparameters={"MITRA": {"fine_tune": False}}, num_gpus=1, time_limit=3000)
    p = pr.predict_proba(X[te][cols]).reindex(columns=range(7), fill_value=1e-6).values
    p = p / p.sum(1, keepdims=True)
    tag = "test" if f is None else f"f{f}"
    if f is not None:
        print(f"  mitra fold {f} logloss {-np.log(np.clip(p[np.arange(te.sum()), y[te]], 1e-9, 1)).mean():.4f} {time.time() - t:.0f}s", flush=True)
        np.savez(f"{OUT}/cv_mitra_{tag}.npz", id=d[te].id.values.astype(str), y=y[te], p=p, g=d[te].group.values.astype(str))
    else:
        np.savez(f"{OUT}/test_mitra.npz", id=d[te].id.values.astype(str), p=p)
    print("saved", tag, flush=True)


for a in sys.argv[1:]:
    run(None if a == "test" else int(a))
