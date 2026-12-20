"""CatBoost on the shared feature table. Usage: python src/train_cat.py [cv|full] [n_folds] [iterations]"""
import sys
import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from data import ART
from features import CATS
from metric import honest_score
from train_gbm import build


def run(val_fold, iters):
    t = time.time()
    d, X, y, tr, te, _ = build(val_fold)
    X = X.copy()
    for c in CATS:
        X[c] = X[c].astype(str)
    m = CatBoostClassifier(loss_function="MultiClass", iterations=iters, learning_rate=0.08, depth=6, l2_leaf_reg=8,
                           rsm=0.3, border_count=128, random_seed=1, thread_count=8, verbose=0, allow_writing_files=False)
    ev = Pool(X[te], y[te], cat_features=list(CATS)) if val_fold is not None else None
    m.fit(Pool(X[tr], y[tr], cat_features=list(CATS)), eval_set=ev, use_best_model=False)
    if ev is not None:
        print(f"  best iter {m.get_best_iteration()} logloss {m.get_best_score()['validation']['MultiClass']:.4f}", end=" ")
    print(f"{time.time() - t:.0f}s", flush=True)
    return d[te], y[te], m.predict_proba(X[te])


if __name__ == "__main__":
    if sys.argv[1] == "cv":
        R = [run(f, int(sys.argv[3])) for f in range(int(sys.argv[2]))]
        y, p = (np.concatenate([r[i] for r in R]) for i in (1, 2))
        g = np.concatenate([r[0].match_id.values for r in R]).astype(str)
        print(f"catboost: logloss {-np.log(p[np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, p, g):.4f}")
        np.savez(ART / "cv_cat.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
    else:
        d, _, p = run(None, int(sys.argv[3]))
        np.savez(ART / "test_cat.npz", id=d.id.values.astype(str), p=p)
