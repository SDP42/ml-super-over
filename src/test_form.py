"""Does season form, or recency weighting, help? Same model, two folds of 2025."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from data import load
from form import form_features
from metric import honest_score
from train_gbm import P1, build

players = load()[2]
T = []
for f in (0, 1):
    d, X, y, tr, te, _ = build(f)
    F = form_features(d.assign(group=d.match_id), np.zeros(len(d), bool), players)
    T.append((d, X, y, tr, te, F))
    print("fold", f, "form coverage", F.batSeason_balls.gt(0).mean().round(3), flush=True)


def score(name, use_form=False, w2025=1.0, decay=1.0):
    ps, ys, gs = [], [], []
    for d, X, y, tr, te, F in T:
        Z = pd.concat([X, F], axis=1) if use_form else X
        w = decay ** (2025 - d.season.values) * np.where(d.season.values == 2025, w2025, 1.0)
        m = lgb.train(P1, lgb.Dataset(Z[tr], y[tr], weight=w[tr]), 600)
        ps.append(m.predict(Z[te])), ys.append(y[te]), gs.append(d.match_id[te].values)
    p, y, g = np.concatenate(ps), np.concatenate(ys), np.concatenate(gs)
    print(f"{name:26s} logloss {-np.log(p[np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, p, g):.4f}", flush=True)


score("baseline")
score("+ season form", use_form=True)
score("2025 rows x3", w2025=3.0)
score("older seasons x0.7/yr", decay=0.7)
