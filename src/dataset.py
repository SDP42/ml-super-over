"""Assemble model tables.

mode "cv":   rows = all train deliveries. 2025 is the validation season, split in folds by match.
             While fold f is scored, the other 2025 folds play the role of the 2026 deliveries
             rebuilt from the test file (the fielders_out column is blanked, as it is there).
mode "full": rows = train + rebuilt 2026 deliveries, scored on test.
mode "r0".."r3": rows = train + rebuilt 2026 deliveries. Validates on real 2026 outcomes: the
             rebuilt deliveries of a quarter of the test matches are held out by match.
"""
import os
import numpy as np
import pandas as pd

from data import L2I, load
from features import base_features
from reconstruct import reconstruct

VAL_SEASON = 2025
N_INNER = 10


def assemble(val_fold=None, n_val_folds=4):
    """Return d, X, y, is_train, is_target, group. val_fold None means the real test set."""
    train, test, players, venues = load()
    train["group"] = train.match_id
    if isinstance(val_fold, str) and val_fold[0] == "s":
        # test-like simulation: the other 2025 folds only exist as deliveries rebuilt from one random
        # ball per (match, innings, over), so wickets lose their batter exactly as in the 2026 rebuild.
        u = np.sort(train.match_id[train.season == VAL_SEASON].unique())
        f = pd.Series(np.random.default_rng(7).permutation(len(u)) % n_val_folds, index=u)
        fold = train.match_id.map(f).fillna(-1).values
        other = (fold >= 0) & (fold != int(val_fold[1:]))
        seed_rows = train[other].groupby(["match_id", "innings", "over"]).sample(1, random_state=5)
        hist = reconstruct(seed_rows)
        if os.environ.get("ORACLE"):  # experiment: give back the true batter on rebuilt wicket balls
            k = ["match_id", "innings", "over", "delivery"]
            tr = train.set_index(k)[["batter_id", "batter_runs", "batter_balls"]]
            m = hist.batter_id.isna()
            fill = tr.reindex(pd.MultiIndex.from_frame(hist.loc[m, k])).values
            hist.loc[m, ["batter_id", "batter_runs", "batter_balls"]] = fill
        hist["group"] = hist.match_id
        seen = seed_rows.drop(columns="label").assign(seen_only=True)  # unlabeled sightings, like test rows
        d = pd.concat([train[~other], hist, seen], ignore_index=True)
        target = (d.src_id.isna() & d.seen_only.isna() & d.match_id.map(f).eq(int(val_fold[1:]))).values
    elif isinstance(val_fold, str):
        hist = reconstruct(test)
        hist["group"] = hist.src_id
        d = pd.concat([train, hist], ignore_index=True)
        u = np.sort(hist.src_id.unique())
        f = pd.Series(np.random.default_rng(7).permutation(len(u)) % n_val_folds, index=u)
        target = d.src_id.map(f).fillna(-1).values == int(val_fold[1:])
    elif val_fold is None:
        hist = reconstruct(test)
        hist["group"] = hist.src_id
        test["group"] = test.id
        d = pd.concat([train, hist, test], ignore_index=True)
        target = np.r_[np.zeros(len(train) + len(hist), bool), np.ones(len(test), bool)]
    else:
        d = train
        u = np.sort(d.match_id[d.season == VAL_SEASON].unique())
        f = pd.Series(np.random.default_rng(7).permutation(len(u)) % n_val_folds, index=u)
        fold = d.match_id.map(f).fillna(-1).values
        target = fold == val_fold
        d.loc[(fold >= 0) & ~target, "fielders_out"] = np.nan
    size = venues.boundary_m.reindex(d.venue_id).values
    d["ground"] = np.select([size < 66, size < 71], ["short", "mid"], "long")
    y = d.label.map(L2I).fillna(-1).astype(int).values
    X = base_features(d, players, venues)
    return d, X, y, ~target & (y >= 0), target, players


def inner_folds(groups, n=N_INNER, seed=11):
    u, g = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(u)) % n)[g]
