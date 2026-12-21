import os
"""LightGBM with leak-free player history. Usage: python src/train_gbm.py [cv|full] [n_folds_to_run]"""
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from data import ART, LABELS, load
from dataset import assemble, inner_folds
from form import form_features
from features import CORE, MATCHUP, RUNNING, SITU, encode
from metric import honest_score, macro_f1

USE_FORM = False  # submission 2 used it: public 0.4483 vs 0.4494 without, so off
P0 = dict(objective="multiclass", num_class=7, learning_rate=0.08, num_leaves=31, min_data_in_leaf=200,
          feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("THREADS", 8)), seed=1)
P1 = {**P0, "learning_rate": 0.03, "num_leaves": 24, "min_data_in_leaf": 300, "feature_fraction": 0.3}


def context_oof(X, y, tr, te, fold):
    """Expected outcome probabilities without player identity, out of fold by match."""
    p = np.zeros((len(X), 7))
    for k in range(3):
        a = tr & (fold % 3 != k)
        m = lgb.train(P0, lgb.Dataset(X[a], y[a]), 120)
        b = fold % 3 == k
        p[b] = m.predict(X[b])
    return p


def mixed_block(*args):
    """Run mixed.py in its own process: LightGBM and PyTorch deadlock when sharing one on macOS."""
    t = os.environ.get("TAG", "")
    a, b = ART / f"mixed_in{t}.pkl", ART / f"mixed_out{t}.pkl"
    pd.to_pickle(args, a)
    subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).with_name("mixed.py")), str(a), str(b)], check=True)
    out = pd.read_pickle(b)
    a.unlink(), b.unlink()
    return out


def build(val_fold):
    """Full feature table, cached on disk because both model families use it."""
    ART.mkdir(exist_ok=True)
    f = ART / f"table_{'test' if val_fold is None else val_fold}{os.environ.get('TAG', '')}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    d, X, y, tr, te, players = assemble(val_fold)
    fold = inner_folds(d.group)
    p0 = context_oof(X, y, tr, te, fold)
    X = pd.concat([X, encode(CORE + MATCHUP, d, y, p0, fold, tr, players),
                   mixed_block(d, y, p0, fold, tr, players)], axis=1)
    out = d, X, y, tr, te, p0
    pd.to_pickle(out, f)
    return out


def build_running(val_fold):
    """Extra block for doubles and extras, cached apart so older tables stay valid."""
    f = ART / f"running_{'test' if val_fold is None else val_fold}{os.environ.get('TAG', '')}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    d, X, y, tr, te, p0 = build(val_fold)
    _, _, players, venues = load()
    size = venues.boundary_m.reindex(d.venue_id).values
    d = d.assign(ground=np.select([size < 66, size < 71], ["short", "mid"], "long"))
    E = encode(RUNNING, d, y, p0, inner_folds(d.group), tr, players)
    E.to_pickle(f)
    return E


def build_situ(val_fold):
    """Situational player matchups (SITU), cached apart so the main tables stay valid."""
    f = ART / f"situ_{'test' if val_fold is None else val_fold}{os.environ.get('TAG', '')}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    d, X, y, tr, te, p0 = build(val_fold)
    _, _, players, _ = load()
    E = encode(SITU, d, y, p0, inner_folds(d.group), tr, players)
    E.to_pickle(f)
    return E


TUNED = dict(num_leaves=8, min_data_in_leaf=784, feature_fraction=0.572, bagging_fraction=0.959, lambda_l2=47.5,
             lambda_l1=0.043, min_gain_to_split=0.256, path_smooth=31.5)  # Optuna, 2025 fold 0 (experiment 30)


def run(val_fold, rounds=600, seeds=1):
    t = time.time()
    params = {**P1, **TUNED} if os.environ.get("TUNED") else P1
    if os.environ.get("EXTRA"):  # experiment: extra-randomized trees (random split thresholds), more varied errors for blending
        params = {**params, "extra_trees": True, "feature_fraction": 0.5, "num_leaves": 31}
    if os.environ.get("LR"):  # experiment: slower learning rate with more rounds
        params = {**params, "learning_rate": float(os.environ["LR"])}
    rounds = int(os.environ.get("ROUNDS", rounds))
    d, X2, y, tr, te, p0 = build(val_fold)
    if os.environ.get("SITU"):
        X2 = pd.concat([X2, build_situ(val_fold).set_index(X2.index)], axis=1)
    if USE_FORM:  # off: no real gain once the own-match leak and the count scale are fixed (experiments 19-21)
        X2 = pd.concat([X2, form_features(d, te if val_fold is None else np.zeros(len(d), bool), load()[2])], axis=1)
    if os.environ.get("CLEAN"):  # experiment: drop odd simulator states from training rows only
        odd = ((d.batter_runs + d.non_striker_runs > d.score) | (d.bowler_balls > 23) | (d.score < 0)
               | (d.delivery > 12)).fillna(False).values
        print(f"  dropping {(tr & odd).sum()} odd training rows", flush=True)
        tr = tr & ~odd
    if os.environ.get("NO26") and val_fold is None:  # rebuilt 2026 balls feed the player features only, not training (wicket bias)
        tr = tr & (d.season.values != 2026)
        print(f"  training rows without rebuilt 2026 balls: {tr.sum()}", flush=True)
    w = None
    if os.environ.get("DECAY"):  # experiment: weight seasons by DECAY ** (2026 - season)
        w = float(os.environ["DECAY"]) ** (2026 - d.season.values[tr])
    if os.environ.get("TESTW"):  # teammate's recipe: weight each ball like the test samples it (1 innings, then 1 ball)
        key = d.group.astype(str).values + "_" + d.innings.astype(str).values
        n = pd.Series(key).map(pd.Series(key).value_counts()).values
        tw = (1.0 / n)[tr]; tw = tw / tw.mean()
        w = tw if w is None else w * tw
    if os.environ.get("W26"):  # experiment: weight the rebuilt 2026 balls W26 times
        w26 = np.where(d.season.values[tr] == 2026, float(os.environ["W26"]), 1.0)
        w = w26 if w is None else w * w26
    if os.environ.get("CW"):  # experiment: class-balanced training weights (1/prior)**CW, aimed at macro-F1
        prior = np.bincount(y[tr], minlength=7) / tr.sum()
        cw = (1 / prior[y[tr]]) ** float(os.environ["CW"])
        w = cw / cw.mean() if w is None else w * cw / cw.mean()
    dtr = lgb.Dataset(X2[tr], y[tr], weight=w, free_raw_data=False)
    valid = [lgb.Dataset(X2[te], y[te], reference=dtr)] if val_fold is not None else []
    ps = []
    for s in range(seeds):
        log = {}
        m = lgb.train({**params, "seed": s + 1 + int(os.environ.get("SEED_OFFSET", 0))}, dtr, rounds, valid_sets=valid,
                      callbacks=[lgb.record_evaluation(log), lgb.log_evaluation(0)])
        if valid:
            c = log["valid_0"]["multi_logloss"]
            print(f"  best iter {int(np.argmin(c)) + 1} logloss {min(c):.4f} final {c[-1]:.4f}", flush=True)
        ps.append(m.predict(X2[te]))
    imp = sorted(zip(m.feature_importance("gain"), X2.columns), reverse=True)[:30]
    print("  top:", ", ".join(f"{c}" for _, c in imp), f"\n  {time.time() - t:.0f}s", flush=True)
    return d[te], y[te], p0[te], np.mean(ps, 0)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    if sys.argv[1] in ("cv", "cv2026"):  # cv2026: validate on real 2026 outcomes rebuilt from test
        n = int(sys.argv[2])
        R = [run(f"r{f}" if sys.argv[1] == "cv2026" else f, seeds=int(os.environ.get("SEEDS", 1))) for f in range(n)]
        y = np.concatenate([r[1] for r in R])
        g = np.concatenate([r[0].group.values for r in R]).astype(str)
        for name, i in (("context only", 2), ("with history", 3)):
            p = np.concatenate([r[i] for r in R])
            ll = -np.log(p[np.arange(len(y)), y]).mean()
            print(f"{name}: logloss {ll:.4f} macro-F1 {honest_score(y, p, g):.4f} (argmax {macro_f1(y, p.argmax(1)):.4f})")
        np.savez(ART / ("cv_gbm2026.npz" if sys.argv[1] == "cv2026" else os.environ.get("OUT", "cv_gbm.npz")), id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g.astype(str))
    else:
        d, _, _, p = run(None, seeds=3)
        np.savez(ART / os.environ.get("TEST_OUT", "test_gbm.npz"), id=d.id.values.astype(str), p=p)
