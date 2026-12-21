"""Final team blend: our cvsim-tuned model blend x the teammate's FINAL_sub9 probabilities (geometric),
then label-free class weights by over band (16-17, 18-19, 20), tuned on the blended test probabilities.

Usage: python src/make_final.py <out name> <teammate weight> <sub9 test probs csv> <sub9 oof csv> testname=weight ...
The cv files for each model are cv_<testname-mapped>sim.npz (see CV below); validation uses the 2025 rows both
sets of out-of-fold probabilities share, scored with the teammate's test-like weights.
"""
import sys

import numpy as np
import pandas as pd

from blend import geo
from data import ART, DATA, L2I, LABELS, ROOT
from metric import macro_f1, tune_weights_unlabeled
from seg_rule import tune_segmented

CV = {"gbm": "base2sim", "xgb": "xgbsim", "gbm2": "gbm2sim", "sightd": "sightdsim", "tabm": "tabmsim",
      "tabm7": "tabm7sim", "tabm11": "tabm11sim", "tabm23": "tabm23sim", "sg2": "sg2sim", "rmlp": "rmlpsim"}


def band(over):
    return np.select([over <= 17, over <= 19], [0, 1], 2)


if __name__ == "__main__":
    out, a, tcsv, ocsv = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    parts = [x.split("=") for x in sys.argv[5:]]
    names, w = [n for n, _ in parts], np.array([float(b) for _, b in parts])
    w /= w.sum()
    # validation
    Z = [np.load(ART / f"cv_{CV[n]}.npz", allow_pickle=True) for n in names]
    ids, y = Z[0]["id"].astype(str), Z[0]["y"]
    pm = geo([z["p"] for z in Z], w)
    o = pd.read_csv(ocsv).set_index("id").loc[ids]
    assert (o.y.map(L2I).values == y).all()
    po, tw = o[LABELS].values, o.test_like_weight.values
    tr = pd.read_csv(DATA / "train.csv", usecols=["id", "over"]).set_index("id").loc[ids]
    seg = band(tr.over.values)
    for nm, p in [("ours", pm), ("teammate", po), (f"blend {a}", geo([pm, po], [1 - a, a]))]:
        lp = np.log(np.clip(p, 1e-9, 1))
        cw, _ = tune_weights_unlabeled(p, sw=tw)
        W, _ = tune_segmented(p, seg, sw=tw)
        ll = -(tw * lp[np.arange(len(y)), y]).sum() / tw.sum()
        print(f"{nm:12s} ll {ll:.4f} F1 global {macro_f1(y, (lp + cw).argmax(1), w=tw):.4f} "
              f"by over band {macro_f1(y, (lp + W[seg]).argmax(1), w=tw):.4f}", flush=True)
    # test
    T = [np.load(ART / f"test_{n}.npz", allow_pickle=True) for n in names]
    tid = T[0]["id"].astype(str)
    pt = geo([z["p"] for z in T], w)
    pteam = pd.read_csv(tcsv).set_index("id").loc[tid][LABELS].values
    p = geo([pt, pteam], [1 - a, a])
    test = pd.read_csv(DATA / "test.csv", usecols=["id", "over"])
    tseg = band(test.set_index("id").loc[tid].over.values)
    W, ef = tune_segmented(p, tseg)
    print("expected F1 on test", round(ef, 4))
    for s in range(3):
        print(f"band {s} class weights", dict(zip(LABELS, np.exp(W[s] - W[s].mean()).round(3))))
    lab = np.array(LABELS)[(np.log(np.clip(p, 1e-9, 1)) + W[tseg]).argmax(1)]
    sub = test[["id"]].merge(pd.DataFrame({"id": tid, "label": lab}), on="id", how="left", validate="one_to_one")
    assert len(sub) == 30000 and sub.label.isin(LABELS).all() and sub.label.nunique() == 7
    sub.to_csv(ROOT / "submissions" / f"{out}.csv", index=False)
    np.savez(ART / f"test_{out}.npz", id=tid, p=p)
    print("wrote", out, sub.label.value_counts(normalize=True).round(3).to_dict())
