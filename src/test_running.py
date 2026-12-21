"""Does the doubles/extras feature block help? Same model, two folds of 2025."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from metric import honest_score
from train_gbm import P1, build, build_running

T = [(build(f), build_running(f)) for f in (0, 1)]
for name, add in (("without", False), ("with running block", True)):
    ps, ys, gs = [], [], []
    for (d, X, y, tr, te, _), R in T:
        X = pd.concat([X, R], axis=1) if add else X
        m = lgb.train(P1, lgb.Dataset(X[tr], y[tr]), 600)
        ps.append(m.predict(X[te])), ys.append(y[te]), gs.append(d.match_id[te].values)
    p, y, g = np.concatenate(ps), np.concatenate(ys), np.concatenate(gs)
    per = f1_score(y, p.argmax(1), average=None)
    print(f"{name:20s} logloss {-np.log(p[np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, p, g):.4f}", flush=True)
