"""Class weights by game situation, still label-free: maximise the expected macro-F1 of the whole set while
each segment (e.g. over band x innings) gets its own class-weight vector. Compared on cvsim against one
global vector, both scored with the real labels (match-weighted).

Usage: python src/seg_rule.py cvname=weight ...
"""
import sys

import numpy as np
import pandas as pd

from blend import geo
from data import DATA
from metric import expected_macro_f1, macro_f1, match_weights, tune_weights_unlabeled


def segments(ids, frame, how):
    f = frame.set_index("id").loc[ids]
    if how == "over":
        s = np.select([f.over <= 17, f.over <= 19], [0, 1], 2)
    elif how == "innings":
        s = (f.innings == 2).astype(int).values
    elif how == "over_inn":
        s = np.select([f.over <= 17, f.over <= 19], [0, 1], 2) * 2 + (f.innings == 2).astype(int).values
    elif how == "wkts":
        s = np.select([f.wickets <= 3, f.wickets <= 5], [0, 1], 2)
    return np.asarray(s)


def tune_segmented(p, seg, sw=None, rounds=3):
    lp = np.log(np.clip(p, 1e-9, 1))
    w0, _ = tune_weights_unlabeled(p, sw=sw)
    S = seg.max() + 1
    W = np.tile(w0, (S, 1))
    pred = lambda W: (lp + W[seg]).argmax(1)
    best = expected_macro_f1(p, pred(W), sw)
    for step in np.geomspace(0.3, 0.03, rounds * 2):
        for s in range(S):
            for j in range(p.shape[1]):
                for delta in (-step, step):
                    T = W.copy()
                    T[s, j] += delta
                    v = expected_macro_f1(p, pred(T), sw)
                    if v > best:
                        best, W = v, T
    return W, best


if __name__ == "__main__":
    parts = [a.split("=") for a in sys.argv[1:]]
    from data import ART
    Z = [np.load(ART / f"cv_{n}.npz", allow_pickle=True) for n, _ in parts]
    w = np.array([float(b) for _, b in parts])
    p = geo([z["p"] for z in Z], w / w.sum())
    ids, y, g = Z[0]["id"].astype(str), Z[0]["y"], Z[0]["g"]
    sw = match_weights(g)
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "over", "innings", "wickets"])
    lp = np.log(np.clip(p, 1e-9, 1))
    w0, e0 = tune_weights_unlabeled(p, sw=sw)
    base = macro_f1(y, (lp + w0).argmax(1), w=sw)
    print(f"global label-free rule: real F1 {base:.4f} (expected {e0:.4f})", flush=True)
    # halves by match, to see how stable the difference is
    rng = np.random.default_rng(0)
    u = np.unique(g)
    for how in ["over", "innings", "over_inn", "wkts"]:
        seg = segments(ids, train, how)
        W, e = tune_segmented(p, seg, sw=sw)
        f = macro_f1(y, (lp + W[seg]).argmax(1), w=sw)
        diffs = []
        for r in range(20):
            h = np.isin(g, rng.choice(u, len(u) // 2, replace=False))
            diffs.append(macro_f1(y[h], (lp[h] + W[seg[h]]).argmax(1), w=sw[h]) - macro_f1(y[h], (lp[h] + w0).argmax(1), w=sw[h]))
        print(f"{how:9s} real F1 {f:.4f} (expected {e:.4f}) gain {f - base:+.4f}  half-sample gain mean {np.mean(diffs):+.4f} sd {np.std(diffs):.4f}", flush=True)
