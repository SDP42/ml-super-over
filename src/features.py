"""Feature engineering shared by every model."""
import numpy as np
import pandas as pd

from data import LABELS

CATS = {
    "league": ["Coastal T20", "IPL-style", "Island League", "Northern Premier"],
    "pitch": ["balanced", "flat", "green", "slow"],
    "field_plan": ["short_ball_field", "spin_deep", "spin_ring", "wide_line_field", "yorker_field"],
    "prev_ball": [".", "1", "2", "4", "6", "W", "wd"],
    "bat_role": ["ar", "bat", "bowl", "wk"],
    "bowl_style": ["left_arm_spin", "left_fast", "leg_spin", "off_spin", "right_fast", "right_medium", "unknown"],
}
TOKENS = [".", "1", "2", "3", "4", "6", "W", "wd"]
NUM = ["innings", "over", "ball", "delivery", "score", "wickets", "balls_remaining", "batter_runs", "batter_balls",
       "non_striker_runs", "non_striker_balls", "bowler_balls", "bowler_runs", "bowler_wickets", "fielders_out",
       "dew", "temperature_c", "humidity", "target"]


def base_features(d, players, venues):
    d = d.reset_index(drop=True)
    X = d[NUM].astype("float32").copy()
    X["runs_needed"] = d.target - d.score
    X["req_rate"] = X.runs_needed * 6 / d.balls_remaining
    X["run_rate"] = d.score * 6 / (120 - d.balls_remaining)
    X["rr_gap"] = X.req_rate - X.run_rate
    X["balls_per_wicket"] = d.balls_remaining / (10 - d.wickets)
    X["bat_sr_now"] = (d.batter_runs + 6) / (d.batter_balls + 5)
    X["ns_sr_now"] = (d.non_striker_runs + 6) / (d.non_striker_balls + 5)
    X["bowl_econ_now"] = (d.bowler_runs + 8) * 6 / (d.bowler_balls + 6)

    tok = d.this_over.fillna("").str.split()
    for t in TOKENS:
        X["n_" + {".": "dot"}.get(t, t)] = tok.apply(lambda a, t=t: a.count(t)).astype("float32")
    X["over_runs"] = X.n_1 + 2 * X.n_2 + 3 * X.n_3 + 4 * X.n_4 + 6 * X.n_6 + X.n_wd
    X["over_rate"] = X.over_runs / (d.ball - 1).clip(lower=1)
    code = {t: i for i, t in enumerate(TOKENS)}
    for k in (2, 3):
        X[f"prev{k}"] = tok.apply(lambda a, k=k: code[a[-k]] if len(a) >= k else np.nan).astype("float32")

    bat, ns, bwl = (players.reindex(d[c]).reset_index(drop=True) for c in ["batter_id", "non_striker_id", "bowler_id"])
    ven = venues.reindex(d.venue_id).reset_index(drop=True)
    X["bat_career_sr"], X["bat_career_avg"] = bat.career_strike_rate, bat.career_bat_avg
    X["ns_career_sr"], X["ns_career_avg"] = ns.career_strike_rate, ns.career_bat_avg
    X["bowl_career_econ"], X["bowl_career_sr"] = bwl.career_economy, bwl.career_bowl_sr
    X["bat_age"], X["bowl_age"] = d.season - bat.born, d.season - bwl.born
    X["bat_exp"], X["bowl_exp"] = d.season - bat.debut_season, d.season - bwl.debut_season
    X["bat_left"] = (bat.bat_hand == "L").astype(float).where(bat.bat_hand.notna())
    X["boundary_m"], X["altitude_m"] = ven.boundary_m, ven.altitude_m
    spin = bwl.bowl_style.isin(["left_arm_spin", "leg_spin", "off_spin"])
    X["spin"] = spin.astype(float)
    # ball turning away from the bat is the harder match-up for a batter
    away_r = bwl.bowl_style.isin(["left_arm_spin", "leg_spin"])
    X["turn_away"] = np.where(spin, np.where(X.bat_left == 1, bwl.bowl_style == "off_spin", away_r), np.nan)

    cat = d.assign(bat_role=bat.role, bowl_style=bwl.bowl_style)
    for c, levels in CATS.items():
        X[c] = pd.Categorical(cat[c], categories=levels)
    return X


def residual_encoding(keys, resid, p0, fold, hist_mask, k, name):
    """Shrunk (observed - expected) rate per key, never using rows of the same fold."""
    n_fold = int(fold.max()) + 1
    codes, uniq = pd.factorize(keys)  # missing keys -> -1
    ok = (codes >= 0) & hist_mask
    m = max(len(uniq), 1)
    cols = {}
    idx = codes * n_fold + fold
    cnt = np.bincount(idx[ok], minlength=m * n_fold).reshape(m, n_fold)
    cnt = cnt.sum(1, keepdims=True) - cnt
    safe = np.where(codes >= 0, codes, 0)
    n = np.where(codes >= 0, cnt[safe, fold], 0)
    for j, l in enumerate(LABELS):
        s = np.bincount(idx[ok], weights=resid[ok, j], minlength=m * n_fold).reshape(m, n_fold)
        s = s.sum(1, keepdims=True) - s
        cols[f"{name}_{l}"] = (np.where(codes >= 0, s[safe, fold], 0) / (n + k)).astype("float32")
    cols[f"{name}_n"] = n.astype("float32")
    return pd.DataFrame(cols)


def player_encodings(d, y, p0, fold, hist_mask, players):
    """History features. y is the label index (ignored where hist_mask is False)."""
    resid = np.zeros((len(d), len(LABELS)))
    r = np.where(hist_mask)[0]
    resid[r, y[r]] = 1
    resid[r] -= p0[r]
    style = players.bowl_style.reindex(d.bowler_id).values
    hand = players.bat_hand.reindex(d.batter_id).values
    S = pd.Series
    bat, bwl = S(d.batter_id.values), S(d.bowler_id.values)
    spin = S(np.where(S(style).isin(["left_arm_spin", "leg_spin", "off_spin"]), "s", "p"))
    prev = S(d.prev_ball.values)
    specs = [
        ("batE", bat, 60), ("bowlE", bwl, 60),
        ("batSeasonE", bat + "_" + S(d.season.values).astype(str), 60),
        ("bowlSeasonE", bwl + "_" + S(d.season.values).astype(str), 60),
        ("batTypeE", bat + "_" + spin, 60),
        ("bowlHandE", bwl + "_" + S(hand), 60),
        ("bowlPrevE", bwl + "_" + prev, 40),
        ("batPrevE", bat + "_" + prev, 40),
        ("pairE", bat + "_" + bwl, 20),
        ("venueE", S(d.venue_id.values), 200),
    ]
    return pd.concat([residual_encoding(k, resid, p0, fold, hist_mask, w, nm) for nm, k, w in specs], axis=1)
