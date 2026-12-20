"""Which player x condition groupings carry repeatable signal?

For every key, average the product of residuals over pairs of rows sharing the key but
coming from different matches. Compare with the same player under any condition: a
higher value means the condition changes that player's behaviour.
"""
import numpy as np
import pandas as pd

from data import LABELS, load
from train_gbm import build

d, X, y, tr, te, p0 = build(0)
_, _, players, venues = load()
R = -p0.copy()
R[np.arange(len(y)), y] += 1
R /= np.sqrt((p0 * (1 - p0)).mean(0))
match = pd.factorize(d.match_id)[0]


def sig(*ks):
    k = pd.factorize(pd.MultiIndex.from_arrays(ks))[0] if len(ks) > 1 else pd.factorize(ks[0])[0]
    km = pd.factorize(k.astype(np.int64) * (match.max() + 1) + match)[0]
    n, nm = np.bincount(k), np.bincount(km)
    pairs = (n.astype(float) ** 2).sum() - (nm.astype(float) ** 2).sum()
    v = [((np.bincount(k, R[:, j]) ** 2).sum() - (np.bincount(km, R[:, j]) ** 2).sum()) / pairs * 1000 for j in range(7)]
    return np.r_[v, np.sum(v), len(n)]


bat, bwl, ns = d.batter_id.values, d.bowler_id.values, d.non_striker_id.values
style = players.bowl_style.reindex(bwl).values
hand = players.bat_hand.reindex(bat).values
C = dict(style=style, spin=X.spin.values, pitch=d.pitch.values, plan=d.field_plan.values, prev=d.prev_ball.values,
         fout=d.fielders_out.fillna(-1).values, dew=d.dew.values, over=d.over.values, ball=d.ball.values,
         inn=d.innings.values, set_=pd.cut(d.batter_balls, [-1, 3, 8, 15, 25, 99]).cat.codes.values,
         rrq=pd.cut(X.req_rate, [-1, 6, 9, 12, 16, 999]).cat.codes.values, season=d.season.values,
         venue=d.venue_id.values, wk=pd.cut(d.wickets, [-1, 2, 4, 6, 9]).cat.codes.values,
         opp=d.bowling_team.values, spell=d.bowler_balls.values // 6)
rows = {"batter": sig(bat), "bowler": sig(bwl), "nonstriker": sig(ns), "pair": sig(bat, bwl), "bat+ns": sig(bat, ns),
        "venue": sig(d.venue_id.values), "bat_team": sig(d.batting_team.values), "bowl_team": sig(d.bowling_team.values)}
for c, v in C.items():
    rows["batter|" + c] = sig(bat, v)
for c, v in {**C, "hand": hand, "batrole": X.bat_role.astype(str).values, "battm": d.batting_team.values}.items():
    rows["bowler|" + c] = sig(bwl, v)
pl = list(C)
for i, a in enumerate(pl):
    for b in pl[i + 1:]:
        if len(pd.unique(C[a])) * len(pd.unique(C[b])) < 200:
            rows[f"{a}|{b}"] = sig(C[a], C[b])
print(pd.DataFrame(rows, index=LABELS + ["total", "groups"]).T.round(2).to_string())
