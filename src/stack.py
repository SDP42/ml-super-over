"""Stack out-of-fold probabilities with a multinomial logistic regression (research idea 1).

Usage: python src/stack.py gbm4 xgb gbmtuned     (cv_<name>.npz files with the same ids)
The meta-model sees log p of every base model. It is scored by 5-fold cross-validation over
matches, so the reported macro-F1 is honest; then class weights are tuned as usual.
"""
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from data import ART
from metric import honest_score

Z = [np.load(ART / f"cv_{n}.npz") for n in sys.argv[1:]]
assert all((z["id"] == Z[0]["id"]).all() for z in Z), "base models must share the same rows"
y, g = Z[0]["y"], Z[0]["g"]
F = np.hstack([np.log(np.clip(z["p"], 1e-6, 1)) for z in Z])
oof = np.zeros((len(y), 7))
for a, b in GroupKFold(5).split(F, y, g):
    m = LogisticRegression(C=1.0, max_iter=2000).fit(F[a], y[a])
    oof[b] = m.predict_proba(F[b])
for n, z in zip(sys.argv[1:], Z):
    print(f"{n:10s} logloss {-np.log(z['p'][np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, z['p'], g):.4f}")
print(f"{'stack':10s} logloss {-np.log(oof[np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, oof, g):.4f}")
np.savez(ART / "cv_stack.npz", id=Z[0]["id"], y=y, p=oof, g=g)
