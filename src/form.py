"""Season form from match states, not labels.

Every test row shows, before its ball, the striker's and non-striker's runs and balls and
the bowler's runs, balls and wickets in that match (overs 1-15 included). Over 30,000 test
matches this gives each player's 2026 record. The same is built for train from one random
visible row per match, so train and test see the same kind of evidence.
The row's own match is always left out.

Ball counts are divided by the matches seen in that season: the test season has about 30,000 matches against
about 1,150 per train season, so raw counts are 26 times larger on test and break the model.
"""
import numpy as np
import pandas as pd


def visible_rows(d, is_test_row):
    """One state per match: the test row itself, or a random row of a train match."""
    tr = d[~is_test_row & d.match_id.notna()]
    pick = tr.groupby("match_id").sample(1, random_state=3).index
    return np.r_[pick, np.where(is_test_row)[0]]


def form_features(d, is_test_row, players):
    d = d.reset_index(drop=True)
    v = d.loc[visible_rows(d, is_test_row)]
    match = v.match_id.fillna(v.group)
    bat = pd.concat([
        pd.DataFrame({"p": v.batter_id, "s": v.season, "m": match, "r": v.batter_runs, "b": v.batter_balls}),
        pd.DataFrame({"p": v.non_striker_id, "s": v.season, "m": match, "r": v.non_striker_runs, "b": v.non_striker_balls}),
    ]).dropna()
    bowl = pd.DataFrame({"p": v.bowler_id, "s": v.season, "m": match, "r": v.bowler_runs, "b": v.bowler_balls,
                         "w": v.bowler_wickets})
    own = d.match_id.fillna(d.group).values
    out = {}

    def agg(t, who, cols, by_season, name):
        keys = ["p", "s"] if by_season else ["p"]
        tot = t.groupby(keys)[cols].sum()
        per = t.groupby(keys + ["m"])[cols].sum()
        q = pd.DataFrame({"p": d[who].values, "s": d.season.values, "m": own})
        idx = pd.MultiIndex.from_frame(q[keys]) if by_season else pd.Index(q.p)
        a = tot.reindex(idx).fillna(0).values
        b = per.reindex(pd.MultiIndex.from_frame(q[keys + ["m"]])).fillna(0).values
        return pd.DataFrame(a - b, columns=[f"{name}_{c}" for c in cols])

    sr = players.career_strike_rate.reindex(d.batter_id).values / 100
    econ = players.career_economy.reindex(d.bowler_id).values / 6
    # matches seen per season, used to put counts on the same scale in train and test
    seen = v.assign(m=match).groupby("season").m.nunique()
    per_season = seen.reindex(d.season).values - 1
    for by_season, tag in ((True, "Season"), (False, "All")):
        n = per_season if by_season else seen.sum() - 1
        B = agg(bat, "batter_id", ["r", "b"], by_season, f"bat{tag}")
        out[f"bat{tag}_ballsPerMatch"] = B.iloc[:, 1].values / n
        out[f"bat{tag}_sr"] = (B.iloc[:, 0] + 60 * np.nan_to_num(sr, nan=1.25)).values / (B.iloc[:, 1] + 60).values
        W = agg(bowl, "bowler_id", ["r", "b", "w"], by_season, f"bowl{tag}")
        out[f"bowl{tag}_ballsPerMatch"] = W.iloc[:, 1].values / n
        out[f"bowl{tag}_rpb"] = (W.iloc[:, 0] + 60 * np.nan_to_num(econ, nan=1.35)).values / (W.iloc[:, 1] + 60).values
        out[f"bowl{tag}_wpb"] = (W.iloc[:, 2] + 3).values / (W.iloc[:, 1] + 60).values
    return pd.DataFrame(out).astype("float32")
