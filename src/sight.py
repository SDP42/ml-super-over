"""Player-season "sightings": what the visible match states say about each player.

The rebuild of 2026 deliveries cannot name the batter who got out, so 2026 history says nothing
about how often each batter is dismissed. The test rows still do: a batter who rarely gets out
has usually faced more balls when he is seen at the crease. Each test row is one sighting of
the striker, the non-striker and the bowler in a 2026 match, about 80 per batter.

Train seasons get the same evidence from one random row per match. Every feature leaves out the
row's own match and is an empirical-Bayes posterior mean, so a feature from 80 sightings (test)
and one from 20 (train) mean the same thing to the model.
"""
import numpy as np
import pandas as pd


def visible(d, is_test_row):
    """One visible state per match: the test row itself, or a random row of a train match."""
    has_match = d.match_id.notna() & d.src_id.isna() if "src_id" in d else d.match_id.notna()
    seen = d.seen_only.fillna(False).astype(bool).values if "seen_only" in d else np.zeros(len(d), bool)
    tr = d[~is_test_row & has_match & ~seen]
    pick = tr.groupby("match_id").sample(1, random_state=3).index
    # rows that only exist as sightings (test rows, or their stand-ins in cvsim) are all used: they are the
    # dense season, as the 30,000 test matches are for 2026
    v = d.loc[np.r_[pick, np.where(is_test_row | seen)[0]]].copy()
    v["m"] = v.match_id.fillna(v.group).values
    return v


def _resid(v, col, by):
    """Value minus its mean in the same match situation, so batting position does not drive it."""
    return v[col] - v.groupby(by)[col].transform("mean")


def _eb(d_keys, own, obs, keys, val, k):
    """Leave-own-match-out shrunk mean of val per key, plus the sighting count."""
    t = obs.groupby(keys + ["m"])[val].agg(["sum", "count"])
    tot = t.groupby(level=list(range(len(keys)))).sum()
    q = d_keys.assign(m=own)
    a = tot.reindex(pd.MultiIndex.from_frame(q[keys]) if len(keys) > 1 else pd.Index(q[keys[0]])).fillna(0).values
    b = t.reindex(pd.MultiIndex.from_frame(q[keys + ["m"]])).fillna(0).values
    s, n = a[:, 0] - b[:, 0], a[:, 1] - b[:, 1]
    return (s / (n + k)).astype("float32"), n.astype("float32")


def sight_features(d, is_test_row):
    d = d.reset_index(drop=True)
    v = visible(d, is_test_row)
    by = ["wickets", "over", "innings"]
    v["lb_bat"] = np.log1p(v.batter_balls)
    v["lb_ns"] = np.log1p(v.non_striker_balls)
    v["sr_bat"] = (v.batter_runs - 1.3 * v.batter_balls) / np.sqrt(v.batter_balls + 4)
    v["sr_ns"] = (v.non_striker_runs - 1.3 * v.non_striker_balls) / np.sqrt(v.non_striker_balls + 4)
    v["wk_bowl"] = v.bowler_wickets - v.bowler_balls * 0.055
    v["rpb_bowl"] = (v.bowler_runs - 1.45 * v.bowler_balls) / np.sqrt(v.bowler_balls + 6)
    for c in ["lb_bat", "lb_ns", "sr_bat", "sr_ns", "wk_bowl", "rpb_bowl"]:
        v[c] = _resid(v, c, by)
    bat = pd.concat([
        v[["batter_id", "season", "m", "lb_bat", "sr_bat"]].set_axis(["p", "season", "m", "lb", "sr"], axis=1),
        v[["non_striker_id", "season", "m", "lb_ns", "sr_ns"]].set_axis(["p", "season", "m", "lb", "sr"], axis=1),
    ]).dropna(subset=["p"])
    bowl = v[["bowler_id", "season", "m", "wk_bowl", "rpb_bowl"]].set_axis(["p", "season", "m", "wk", "rpb"], axis=1)
    own = d.match_id.fillna(d.group).values
    out = {}
    for who, tag in (("batter_id", "sbat"), ("non_striker_id", "sns")):
        q = pd.DataFrame({"p": d[who].values, "season": d.season.values})
        for val, k in (("lb", 8), ("sr", 15)):
            out[f"{tag}_{val}_season"], n = _eb(q, own, bat, ["p", "season"], val, k)
            out[f"{tag}_{val}_all"], _ = _eb(q, own, bat, ["p"], val, k)
        out[f"{tag}_n_season"] = n
    q = pd.DataFrame({"p": d.bowler_id.values, "season": d.season.values})
    for val, k in (("wk", 10), ("rpb", 10)):
        out[f"sbowl_{val}_season"], n = _eb(q, own, bowl, ["p", "season"], val, k)
        out[f"sbowl_{val}_all"], _ = _eb(q, own, bowl, ["p"], val, k)
    out["sbowl_n_season"] = n
    # sighting counts differ ~26x between test and train seasons, so they are left out: the shrunk
    # means already carry how much evidence there is
    return pd.DataFrame({c: v for c, v in out.items() if not c.endswith("_n_season")})
