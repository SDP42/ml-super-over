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


def residual_encoding(keys, resid, p0, fold, hist_mask, k, name, obs=None):
    """Shrunk (observed - expected) rate per key, never using rows of the same fold.

    obs (rows x classes, 0/1) marks which class columns a row really observes; a rebuilt row
    whose batter is known can never be a wicket, so its wicket column carries no information."""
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
        nj = n
        if obs is not None and not obs[:, j].all():
            c = np.bincount(idx[ok], weights=obs[ok, j], minlength=m * n_fold).reshape(m, n_fold)
            c = c.sum(1, keepdims=True) - c
            nj = np.where(codes >= 0, c[safe, fold], 0)
        cols[f"{name}_{l}"] = (np.where(codes >= 0, s[safe, fold], 0) / (nj + k)).astype("float32")
    cols[f"{name}_n"] = n.astype("float32")
    return pd.DataFrame(cols)


def residuals(y, p0, hist_mask, cond=None):
    """onehot(y) - p0. Rows in cond are known not to be wickets: compare with p0 given no wicket."""
    p = p0.copy()
    if cond is not None and cond.any():
        p[cond, WKT] = 0
        p[cond] /= p[cond].sum(1, keepdims=True)
    resid = np.zeros_like(p0)
    r = np.where(hist_mask)[0]
    resid[r, y[r]] = 1
    resid[r] -= p[r]
    if cond is not None:
        resid[cond, WKT] = 0
    return resid


WKT = LABELS.index("wicket")


def no_wicket_rows(d):
    """Rebuilt deliveries with a known striker: the rebuild drops the striker on wicket balls."""
    import os
    if not os.environ.get("FIXW") or "src_id" not in d:
        return None
    return (d.src_id.notna() & d.batter_id.notna()).values


def _join(d, *cols):
    """Composite key that stays missing when any part is missing."""
    k = pd.Series(d[cols[0]].values, dtype=object)
    for c in cols[1:]:
        k = k + "_" + pd.Series(d[c].values).astype("string").astype(object)
    return k


def key_frame(d, players):
    k = d[["batter_id", "bowler_id", "non_striker_id", "season", "field_plan", "prev_ball", "venue_id"]].reset_index(drop=True).copy()
    k["style"] = players.bowl_style.reindex(d.bowler_id).values
    k["spin"] = np.where(k["style"].isin(["left_arm_spin", "leg_spin", "off_spin"]), "s", "p")
    k["hand"] = players.bat_hand.reindex(d.batter_id).values
    k["role"] = players.role.reindex(d.batter_id).values
    k["settled"] = pd.cut(d.batter_balls, [-1, 3, 10, 20, 999]).cat.codes.values
    k["dew"] = d.dew.values
    k["ball"] = d.ball.values
    if "ground" in d:
        k["ground"] = d.ground.values
    return k


# single stage: every encoding is measured against the player-free expectation p0.
# (Chaining stages leaks: second stage expectations would contain the row's own label.)
CORE = [("batE", ("batter_id",), 60), ("bowlE", ("bowler_id",), 60),
        ("batSeasonE", ("batter_id", "season"), 60), ("bowlSeasonE", ("bowler_id", "season"), 60),
        ("batTypeE", ("batter_id", "spin"), 60), ("bowlHandE", ("bowler_id", "hand"), 60),
        ("bowlPrevE", ("bowler_id", "prev_ball"), 40), ("batPrevE", ("batter_id", "prev_ball"), 40),
        ("pairE", ("batter_id", "bowler_id"), 20), ("venueE", ("venue_id",), 200)]
MATCHUP = [("batStyleE", ("batter_id", "style"), 40), ("batPlanE", ("batter_id", "field_plan"), 40),
           ("batSettledE", ("batter_id", "settled"), 40), ("bowlRoleE", ("bowler_id", "role"), 60),
           ("batStylePlanE", ("batter_id", "style", "field_plan"), 25)]
# aimed at the weakest classes: running twos depends on ground size, extras on the bowler's grip and form
RUNNING = [("batGroundE", ("batter_id", "ground"), 40), ("nsGroundE", ("non_striker_id", "ground"), 60),
           ("bowlDewE", ("bowler_id", "dew"), 60), ("bowlBallE", ("bowler_id", "ball"), 80),
           ("bowlPlanE", ("bowler_id", "field_plan"), 60)]


def encode(specs, d, y, p, fold, hist_mask, players):
    """Player history features: shrunk residuals against the expectation p."""
    k = key_frame(d, players)
    cond = no_wicket_rows(d.reset_index(drop=True))
    resid = residuals(y, p, hist_mask)
    obs = None
    if cond is not None:
        resid_c = residuals(y, p, hist_mask, cond)
        obs = np.ones_like(p)
        obs[cond, WKT] = 0
    out = []
    for nm, c, w in specs:
        bat = cond is not None and "batter_id" in c  # only striker-keyed history is biased
        out.append(residual_encoding(_join(k, *c), resid_c if bat else resid, p, fold, hist_mask, w, nm,
                                     obs if bat else None))
    return pd.concat(out, axis=1)
