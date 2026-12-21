"""Tune the mixed-effects model on the GPU: which player groups, and how strong each prior is.

Scores held-out log loss of log p0 + effects on the test-like folds (cvsim tables s0, s1).
Usage: python src/tune_mixed.py
"""
import time

import numpy as np
import pandas as pd
import torch

import mixed
from data import ART


def keys(d, players):
    from features import key_frame
    k = key_frame(d, players)
    for c in ["over", "pitch", "innings", "fielders_out"]:
        k[c] = d[c].values
    k["need"] = pd.cut((d.target - d.score) * 6 / d.balls_remaining, [-99, 6, 9, 12, 99]).cat.codes.values
    return k


def score(groups, folds=("s0", "s1"), iters=80):
    out = []
    for f in folds:
        d, X, y, tr, te, p0 = TABLES[f]
        k = KEYS[f]
        cols, sizes = [], []
        for c, _, _ in groups.values():
            from features import _join
            codes, u = pd.factorize(_join(k, *c))
            cols.append(codes + 1)
            sizes.append(len(u) + 1)
        I = np.stack(cols, 1)
        lp = np.log(np.clip(p0, 1e-6, 1))
        W, b = mixed.fit(I, sizes, [v[1] for v in groups.values()], lp, y, tr, iters=iters,
                         cond=mixed.no_wicket_rows(d.reset_index(drop=True)))
        e = mixed.effects(W, I[te]).sum(1)
        z = lp[te] + b + e
        z -= z.max(1, keepdims=True)
        out.append(float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(te.sum()), y[te]])))
    return float(np.mean(out))


if __name__ == "__main__":
    from data import load
    players = load()[2]
    TABLES = {f: pd.read_pickle(ART / f"table_{f}_v2.pkl") for f in ("s0", "s1")}
    KEYS = {f: keys(TABLES[f][0].reset_index(drop=True), players) for f in TABLES}
    base = dict(mixed.GROUPS)
    t = time.time()
    best = score(base)
    print(f"base {best:.5f} ({time.time() - t:.0f}s)", flush=True)
    # 1) scale each existing prior
    for g in list(base):
        for m in (0.5, 2.0):
            trial = {**base, g: (base[g][0], base[g][1] * m, base[g][2])}
            s = score(trial)
            flag = ""
            if s < best - 1e-5:
                best, base, flag = s, trial, " *"
            print(f"{g} x{m}: {s:.5f}{flag}", flush=True)
    # 2) add new groups
    new = {
        "bowl_plan": (("bowler_id", "field_plan"), 0.2, "bowl"), "bowl_dew": (("bowler_id", "dew"), 0.2, "bowl"),
        "bowl_prev": (("bowler_id", "prev_ball"), 0.2, "bowl"), "bat_prev": (("batter_id", "prev_ball"), 0.2, "bat"),
        "bat_settled": (("batter_id", "settled"), 0.2, "bat"), "pair": (("batter_id", "bowler_id"), 0.2, "bat"),
        "bat_hand_bowl": (("bowler_id", "hand"), 0.2, "bowl"), "bat_ground": (("batter_id", "ground"), 0.2, "bat"),
        "bat_over": (("batter_id", "over"), 0.15, "bat"), "bowl_over": (("bowler_id", "over"), 0.15, "bowl"),
        "bat_pitch": (("batter_id", "pitch"), 0.15, "bat"), "bowl_pitch": (("bowler_id", "pitch"), 0.15, "bowl"),
        "bat_need": (("batter_id", "need"), 0.15, "bat"), "bat_innings": (("batter_id", "innings"), 0.15, "bat"),
        "bowl_fo": (("bowler_id", "fielders_out"), 0.15, "bowl"), "bat_fo": (("batter_id", "fielders_out"), 0.15, "bat"),
        "bat_style_season": (("batter_id", "style", "season"), 0.1, "bat"), "bowl_ball": (("bowler_id", "ball"), 0.15, "bowl"),
        "ns_season": (("non_striker_id", "season"), 0.05, "bat"), "bowl_role": (("bowler_id", "role"), 0.15, "bowl"),
    }
    for g, spec in new.items():
        for sd in (spec[1], spec[1] * 2):
            trial = {**base, g: (spec[0], sd, spec[2])}
            s = score(trial)
            flag = ""
            if s < best - 1e-4:
                best, base, flag = s, trial, " *"
            print(f"+{g} sd {sd:.2f}: {s:.5f}{flag}", flush=True)
            if flag:
                break
    print("BEST", best)
    print({k: (v[0], round(v[1], 3), v[2]) for k, v in base.items()})
    pd.to_pickle(base, ART / "mixed_groups.pkl")
