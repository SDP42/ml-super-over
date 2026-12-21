"""Try LightGBM settings on the cached 2025 folds. Usage: python src/tune_gbm.py"""
import time

import lightgbm as lgb
import numpy as np

from metric import honest_score
from train_gbm import P1, build

T = [build(f) for f in (0, 1)]
TRIALS = {
    "current, 2500 rounds": {},
    "more leaves": {"num_leaves": 48, "min_data_in_leaf": 200},
}
for name, extra in TRIALS.items():
    t, ps, ys, gs, best = time.time(), [], [], [], []
    for d, X, y, tr, te, _ in T:
        dtr = lgb.Dataset(X[tr], y[tr])
        log = {}
        m = lgb.train({**P1, **extra}, dtr, 2500, valid_sets=[lgb.Dataset(X[te], y[te], reference=dtr)],
                      callbacks=[lgb.record_evaluation(log), lgb.early_stopping(100, verbose=False)])
        c = log["valid_0"]["multi_logloss"]
        best.append((int(np.argmin(c)) + 1, round(min(c), 4)))
        ps.append(m.predict(X[te], num_iteration=m.best_iteration)), ys.append(y[te]), gs.append(d.match_id[te].values)
    p, y, g = np.concatenate(ps), np.concatenate(ys), np.concatenate(gs)
    print(f"{name:22s} best {best} logloss {-np.log(p[np.arange(len(y)), y]).mean():.4f} "
          f"macro-F1 {honest_score(y, p, g):.4f} {time.time() - t:.0f}s", flush=True)
