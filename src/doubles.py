"""Class specialist on top of the blend: a binary LightGBM boosted from the blend's own logit for one class
(default double), with running-related encodings the main models do not have: non-striker, batting team,
fielding team, fielding team x field plan, venue x field plan.

Validation: cross-fitted over the four cvsim folds (train on three folds' scored rows, predict the fourth).
Usage: python src/doubles.py <out name|-> cvname:testname=weight ...      ("-" = validation only)
env CLS=double (or extra, or double,extra)
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from blend import geo, logloss
from data import ART, DATA, L2I, LABELS, ROOT
from metric import honest_score, match_weights, tune_weights_unlabeled

KEYS = [["non_striker_id"], ["batting_team"], ["bowling_team"], ["bowling_team", "field_plan"],
        ["venue_id", "field_plan"], ["batter_id", "non_striker_id"]]
BASE = ["over", "wickets", "balls_remaining", "batter_balls", "non_striker_balls", "ns_sr_now", "bat_sr_now",
        "req_rate", "field_plan", "pitch", "prev_ball", "boundary_m"]
M = 60.0  # shrinkage, in balls


def encodings(d, y, p0, tr, cls):
    out = {}
    for k in KEYS:
        name = "_".join(k)
        key = d[k[0]].astype(object).where(d[k[0]].notna(), "nan").map(str)
        for c2 in k[1:]:
            key = key + "|" + d[c2].astype(object).where(d[c2].notna(), "nan").map(str)
        for c in cls:
            ci = L2I[c]
            r = pd.Series(np.where(tr, (y == ci) - p0[:, ci], 0.0))
            n = pd.Series(tr.astype(float))
            s, cnt = r.groupby(key.values).sum(), n.groupby(key.values).sum()
            out[f"sp_{name}_{c}"] = key.map(s / (cnt + M)).values
    return pd.DataFrame(out, index=d.index)


def rows(table, cls):
    d, X, y, tr, te, p0 = pd.read_pickle(ART / table)
    p0 = np.asarray(p0)
    E = encodings(d, y, p0, tr, cls)
    F = pd.concat([X[[c for c in BASE if c in X.columns]], E], axis=1)[te].reset_index(drop=True)
    return d.id[te].astype(str).values, y[te], F


def blend(names, w, kind):
    Z = [np.load(ART / f"{kind}_{n}.npz", allow_pickle=True) for n in names]
    return Z[0], geo([z["p"] for z in Z], w / w.sum())


def adjust(pb, z, cls):
    """Replace each specialist class probability, rescale the rest."""
    p = pb.copy()
    for c in cls:
        ci = L2I[c]
        q = 1 / (1 + np.exp(-z[c]))
        rest = 1 - p[:, ci]
        p = p * ((1 - q) / rest)[:, None]
        p[:, ci] = q
    return p / p.sum(1, keepdims=True)


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=12)

if __name__ == "__main__":
    out, parts = sys.argv[1], [a.split("=") for a in sys.argv[2:]]
    cvn = [m.split(":")[0] for m, _ in parts]
    ten = [m.split(":")[1] for m, _ in parts]
    w = np.array([float(b) for _, b in parts])
    cls = os.environ.get("CLS", "double").split(",")
    z0, pb = blend(cvn, w, "cv")
    ids, y, g = z0["id"].astype(str), z0["y"], z0["g"]
    pos = pd.Series(np.arange(len(ids)), index=ids)
    R = [rows(f"table_s{f}_v2.pkl", cls) for f in range(4)]
    for i, (rid, ry, F) in enumerate(R):
        assert (y[pos[rid].values] == ry).all()
    sw = match_weights(g)
    wl = lambda p: float(-(sw * np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))).sum() / sw.sum())
    print(f"blend      logloss {logloss(y, pb):.4f} wll {wl(pb):.4f} F1 {honest_score(y, pb, g, tune_sw=True, eval_sw=True, reps=5):.4f}", flush=True)
    best = {}
    zcv = {c: logit(pb[:, L2I[c]]) for c in cls}
    for c in cls:
        ci = L2I[c]
        curves, preds = [], []
        for f in range(4):
            trF = pd.concat([R[j][2] for j in range(4) if j != f], ignore_index=True)
            tri = np.concatenate([pos[R[j][0]].values for j in range(4) if j != f])
            tei = pos[R[f][0]].values
            base_tr, base_te = logit(pb[tri, ci]), logit(pb[tei, ci])
            dtr = lgb.Dataset(trF, (y[tri] == ci).astype(int), init_score=base_tr)
            dte = lgb.Dataset(R[f][2], (y[tei] == ci).astype(int), init_score=base_te, reference=dtr)
            ev = {}
            m = lgb.train(PARAMS, dtr, 500, valid_sets=[dte], callbacks=[lgb.record_evaluation(ev)])
            curves.append(np.array(ev["valid_0"]["binary_logloss"]))
            preds.append((tei, base_te, m, R[f][2]))
        curve = np.mean(curves, 0)
        it = int(curve.argmin()) + 1
        print(f"{c}: best rounds {it}, binary logloss {curve[0]:.5f} -> {curve.min():.5f}", flush=True)
        best[c] = max(it, 1)
        for tei, base_te, m, F in preds:
            zcv[c][tei] = base_te + m.predict(F, num_iteration=best[c], raw_score=True)
    pa = adjust(pb, zcv, cls)
    print(f"specialist logloss {logloss(y, pa):.4f} wll {wl(pa):.4f} F1 {honest_score(y, pa, g, tune_sw=True, eval_sw=True, reps=5):.4f}", flush=True)
    np.savez(ART / f"cv_spec_{'_'.join(cls)}.npz", id=ids, y=y, p=pa, g=g)
    if out == "-":
        sys.exit()
    # test: train on all four folds' scored rows, apply to the test table
    zt, pt = blend(ten, w, "test")
    tid = zt["id"].astype(str)
    rid, _, Ft = rows("table_test.pkl", cls)
    tpos = pd.Series(np.arange(len(tid)), index=tid)[rid].values
    allF = pd.concat([r[2] for r in R], ignore_index=True)
    alli = np.concatenate([pos[r[0]].values for r in R])
    zt_ = {}
    for c in cls:
        ci = L2I[c]
        dtr = lgb.Dataset(allF, (y[alli] == ci).astype(int), init_score=logit(pb[alli, ci]))
        m = lgb.train(PARAMS, dtr, int(best[c] * 4 / 3))
        z = logit(pt[:, ci])
        z[tpos] = z[tpos] + m.predict(Ft, raw_score=True)
        zt_[c] = z
    pta = adjust(pt, zt_, cls)
    np.savez(ART / f"test_spec_{'_'.join(cls)}.npz", id=tid, p=pta)
    q = np.log(np.clip(pta, 1e-9, 1))
    cw, ef = tune_weights_unlabeled(pta)
    print("class weights", {l: round(float(np.exp(v)), 3) for l, v in zip(LABELS, cw)}, "expected F1", ef)
    print("mean test p before", dict(zip(LABELS, pt.mean(0).round(3))), "after", dict(zip(LABELS, pta.mean(0).round(3))))
    sub = pd.DataFrame({"id": tid, "label": np.array(LABELS)[(q + cw).argmax(1)]})
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    sub = test.merge(sub, on="id", how="left", validate="one_to_one")
    assert len(sub) == 30000 and sub.label.isin(LABELS).all()
    sub.to_csv(ROOT / "submissions" / f"{out}.csv", index=False)
    print("wrote", out, sub.label.value_counts(normalize=True).round(3).to_dict())
