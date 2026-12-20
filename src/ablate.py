"""Which feature blocks earn their place? Two folds of 2025, same model settings throughout."""
import lightgbm as lgb
import numpy as np

from data import LABELS
from features import CORE, MATCHUP
from metric import honest_score
from train_gbm import P1, build

T = [build(f) for f in (0, 1)]
cols = list(T[0][1].columns)


def block(names):
    return [c for c in cols if c.rsplit("_", 1)[0] in names]


core, match, mix = block([s[0] for s in CORE]), block([s[0] for s in MATCHUP]), block(["mxBat", "mxBowl", "mxTot"])
base = [c for c in cols if c not in core + match + mix]
drop = block(["venueE", "pairE"])
SETS = {"core": base + core, "core+matchup": base + core + match, "core+mixed": base + core + mix,
        "all": base + core + match + mix, "all-pair-venue": [c for c in cols if c not in drop], "mixed only": base + mix}
for name, use in SETS.items():
    ps, ys, gs = [], [], []
    for d, X, y, tr, te, _ in T:
        m = lgb.train({**P1, "learning_rate": 0.05}, lgb.Dataset(X.loc[tr, use], y[tr]), 350)
        ps.append(m.predict(X.loc[te, use])), ys.append(y[te]), gs.append(d.match_id[te].values)
    p, y, g = np.concatenate(ps), np.concatenate(ys), np.concatenate(gs)
    print(f"{name:16s} n={len(use):3d} logloss {-np.log(p[np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, p, g):.4f}", flush=True)
