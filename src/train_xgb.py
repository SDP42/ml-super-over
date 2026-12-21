"""XGBoost on the shared feature table. Usage: python src/train_xgb.py [cv|full] [n_folds]"""
import os
import sys
import time

import numpy as np
import xgboost as xgb

from data import ART
from metric import honest_score
from train_gbm import table

PARAMS = dict(objective="multi:softprob", num_class=7, eta=0.05, max_depth=6, min_child_weight=20,
              subsample=0.8, colsample_bytree=0.4, reg_lambda=10, tree_method="hist", max_bin=128, device="cuda",
              nthread=8, eval_metric="mlogloss", seed=1)


def run(val_fold, rounds=420, seeds=1):
    t = time.time()
    d, X, y, tr, te, _ = table(val_fold)
    dtr = xgb.DMatrix(X[tr], y[tr], enable_categorical=True)
    dte = xgb.DMatrix(X[te], y[te] if val_fold is not None else None, enable_categorical=True)
    ev = [(dte, "val")] if val_fold is not None else []
    ps = []
    for s in range(seeds):
        log = {}
        m = xgb.train({**PARAMS, "seed": s + 1}, dtr, rounds, evals=ev, evals_result=log, verbose_eval=False)
        ps.append(m.predict(dte))
    if ev:
        c = log["val"]["mlogloss"]
        print(f"  best iter {int(np.argmin(c)) + 1} logloss {min(c):.4f} final {c[-1]:.4f}", end=" ")
    print(f"{time.time() - t:.0f}s", flush=True)
    return d[te], y[te], np.mean(ps, 0)


if __name__ == "__main__":
    tag = os.environ.get("TAG", "xgb")
    if sys.argv[1] in ("cv", "cvsim"):
        R = [run(f"s{f}" if sys.argv[1] == "cvsim" else f) for f in range(int(sys.argv[2]))]
        y, p = (np.concatenate([r[i] for r in R]) for i in (1, 2))
        g = np.concatenate([r[0].group.values for r in R]).astype(str)
        print(f"xgboost: logloss {-np.log(p[np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, p, g):.4f}")
        np.savez(ART / f"cv_{tag}{'sim' if sys.argv[1] == 'cvsim' else ''}.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
    else:
        d, _, p = run(None, seeds=3)
        np.savez(ART / f"test_{tag}.npz", id=d.id.values.astype(str), p=p)
