"""Write a submission. Usage: python src/submit.py <output name> model=weight [model=weight ...]

Class weights maximise expected macro-F1 on the blended test probabilities themselves (no labels), so the
rule follows the 2026 class mix; validation showed this matches or beats weights tuned on 2025 labels.
RULE=cv switches back to weights tuned on the validation labels.
"""
import os
import sys

import numpy as np
import pandas as pd

from blend import geo, logloss
from data import ART, DATA, LABELS, ROOT
from metric import honest_score, match_weights, tune_weights, tune_weights_unlabeled

# model=weight, or cvname:testname=weight when the validation and test files are named apart
name, parts = sys.argv[1], [a.split("=") for a in sys.argv[2:]]
parts = [(m.split(":") if ":" in m else (m, m), b) for m, b in parts]
w = np.array([float(b) for _, b in parts])
w /= w.sum()
cv = [np.load(ART / f"cv_{m[0]}.npz", allow_pickle=True) for m, _ in parts]
te = [np.load(ART / f"test_{m[1]}.npz", allow_pickle=True) for m, _ in parts]
assert all((z["id"] == cv[0]["id"]).all() for z in cv) and all((z["id"] == te[0]["id"]).all() for z in te)
y, p = cv[0]["y"], geo([z["p"] for z in cv], w)
sw = match_weights(cv[0]["g"])  # test holds one random ball per match
cw_cv, _ = tune_weights(y, p, sw=sw)
print(f"cv logloss {logloss(y, p):.4f} macro-F1 {honest_score(y, p, cv[0]['g'], tune_sw=True, eval_sw=True):.4f}")
pt = geo([z["p"] for z in te], w)
q = np.log(np.clip(pt, 1e-9, 1))
cw, exp_f1 = (cw_cv, None) if os.environ.get("RULE") == "cv" else tune_weights_unlabeled(pt)
print("class weights (cv labels)", {l: round(float(np.exp(v)), 3) for l, v in zip(LABELS, cw_cv)})
print("class weights (used)     ", {l: round(float(np.exp(v)), 3) for l, v in zip(LABELS, cw)}, "expected F1", exp_f1)
print("mean test probability", dict(zip(LABELS, pt.mean(0).round(3))))
sub = pd.DataFrame({"id": te[0]["id"], "label": np.array(LABELS)[(q + cw).argmax(1)]})
test = pd.read_csv(DATA / "test.csv", usecols=["id"])
sub = test.merge(sub, on="id", how="left", validate="one_to_one")
assert len(sub) == 30000 and sub.label.isin(LABELS).all() and list(sub.columns) == ["id", "label"]
out = ROOT / "submissions" / f"{name}.csv"
sub.to_csv(out, index=False)
cvd = pd.Series(np.array(LABELS)[(np.log(p) + cw_cv).argmax(1)]).value_counts(normalize=True)
print(pd.DataFrame({"test share": sub.label.value_counts(normalize=True), "cv share": cvd}).round(3))
shift = (pd.Series(sub.label).value_counts(normalize=True) - cvd).abs().max()
print("wrote", out, f"(largest class share gap test vs cv: {shift:.3f})")
assert shift < 0.03, "test predictions look unlike validation: check for a train/test feature mismatch"
