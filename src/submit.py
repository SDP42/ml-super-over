"""Write a submission. Usage: python src/submit.py <output name> model=weight [model=weight ...]

Class weights are tuned on the 2025 validation predictions of the same blend.
"""
import sys

import numpy as np
import pandas as pd

from blend import geo, logloss
from data import ART, DATA, LABELS, ROOT
from metric import honest_score, tune_weights

name, parts = sys.argv[1], [a.split("=") for a in sys.argv[2:]]
w = np.array([float(b) for _, b in parts])
w /= w.sum()
cv = [np.load(ART / f"cv_{m}.npz") for m, _ in parts]
te = [np.load(ART / f"test_{m}.npz") for m, _ in parts]
assert all((z["id"] == cv[0]["id"]).all() for z in cv) and all((z["id"] == te[0]["id"]).all() for z in te)
y, p = cv[0]["y"], geo([z["p"] for z in cv], w)
cw, _ = tune_weights(y, p)
print(f"cv logloss {logloss(y, p):.4f} macro-F1 {honest_score(y, p, cv[0]['g']):.4f}")
print("class weights", {l: round(float(np.exp(v)), 3) for l, v in zip(LABELS, cw)})
q = np.log(np.clip(geo([z["p"] for z in te], w), 1e-9, 1))
sub = pd.DataFrame({"id": te[0]["id"], "label": np.array(LABELS)[(q + cw).argmax(1)]})
test = pd.read_csv(DATA / "test.csv", usecols=["id"])
sub = test.merge(sub, on="id", how="left", validate="one_to_one")
assert len(sub) == 30000 and sub.label.isin(LABELS).all() and list(sub.columns) == ["id", "label"]
out = ROOT / "submissions" / f"{name}.csv"
sub.to_csv(out, index=False)
cvd = pd.Series(np.array(LABELS)[(np.log(p) + cw).argmax(1)]).value_counts(normalize=True)
print(pd.DataFrame({"test share": sub.label.value_counts(normalize=True), "cv share": cvd}).round(3))
shift = (pd.Series(sub.label).value_counts(normalize=True) - cvd).abs().max()
print("wrote", out, f"(largest class share gap test vs cv: {shift:.3f})")
assert shift < 0.03, "test predictions look unlike validation: check for a train/test feature mismatch"
