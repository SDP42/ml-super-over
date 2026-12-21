"""RealMLP and TabM (pytabkit, Apache-2.0), tuned-default versions, on the shared feature table.

Usage on a GPU: python src/train_pytabkit.py realmlp|tabm cv 4    then    ... full
Both rank at or above boosted trees on large tables in the TabArena benchmark. They are
neural nets, so they make different mistakes from LightGBM and can add to a blend.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from data import ART
from metric import honest_score
from train_gbm import build


def model(name):
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    kw = dict(device=os.environ.get("DEVICE", dev), random_state=int(os.environ.get("SEED", 0)), val_metric_name="cross_entropy", verbosity=1)
    if os.environ.get("EPOCHS"):  # quick check: fewer passes and bigger batches than the tuned defaults
        kw.update(n_epochs=int(os.environ["EPOCHS"]), batch_size=int(os.environ.get("BATCH", 1024)))
    if name == "realmlp":
        from pytabkit import RealMLP_TD_Classifier
        return RealMLP_TD_Classifier(**kw)
    if name == "tabm":
        from pytabkit import TabM_D_Classifier
        return TabM_D_Classifier(**kw)
    import pytabkit  # any other pytabkit class by name, e.g. MLP_PLR_D_Classifier
    return getattr(pytabkit, name)(**kw)


def prep(X):
    """Neural nets need no NaNs: fill numbers with the median and flag where they were missing."""
    X = X.copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].cat.add_categories("_na").fillna("_na") if X[c].isna().any() else X[c]
        elif X[c].isna().any():
            X[c + "_na"] = X[c].isna().astype("float32")
            X[c] = X[c].fillna(X[c].median())
    return X.astype({c: "float32" for c in X.columns if not isinstance(X[c].dtype, pd.CategoricalDtype)})


def run(name, val_fold):
    t = time.time()
    d, X, y, tr, te, _ = build(val_fold)
    X = prep(X)
    if os.environ.get("NO26") and val_fold is None:  # final model: rebuilt 2026 balls feed the player features only
        tr = tr & (d.season.values != 2026)
    m = model(name)
    m.fit(X[tr], y[tr])
    p = m.predict_proba(X[te])
    if val_fold is not None:
        print(f"  fold {val_fold} logloss {-np.log(np.clip(p[np.arange(te.sum()), y[te]], 1e-9, 1)).mean():.4f}", end=" ")
    print(f"{time.time() - t:.0f}s", flush=True)
    return d[te], y[te], p


if __name__ == "__main__":
    name, mode = sys.argv[1], sys.argv[2]
    if mode == "cv":
        R = [run(name, f) for f in range(int(sys.argv[3]))]
        y, p = (np.concatenate([r[i] for r in R]) for i in (1, 2))
        g = np.concatenate([r[0].match_id.values for r in R]).astype(str)
        print(f"{name}: logloss {-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean():.4f} "
              f"macro-F1 {honest_score(y, p, g):.4f}")
        np.savez(ART / f"cv_{name}.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
    else:
        d, _, p = run(name, None)
        np.savez(ART / os.environ.get("TEST_OUT", f"test_{name}.npz"), id=d.id.values.astype(str), p=p)
