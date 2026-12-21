"""Riskier variant (submission 9): v4 share 0.85, and label-free class weights fitted separately for each
over band x innings cell of the test set itself (6 weight vectors instead of 1). It follows this test set's
own mix more tightly; on 2025 this finer split was neutral (+0.0000, experiment 49), so treat it as a gamble.
Usage (from src/): python make_aggressive.py
"""
import numpy as np
import pandas as pd

from blend import geo
from data import ART, DATA, LABELS, ROOT
from make_final3 import OURS, TEAM
from seg_rule import tune_segmented

test = pd.read_csv(DATA / "test.csv", usecols=["id", "over", "innings"])
Z = [np.load(ART / f"test_{n}.npz", allow_pickle=True) for n in OURS]
w = np.array(list(OURS.values()))
ours = pd.DataFrame(geo([z["p"] for z in Z], w / w.sum()), index=Z[0]["id"].astype(str)).loc[test.id].values
sub9 = pd.read_csv(TEAM / "FINAL_sub9_test_probs.csv").set_index("id").loc[test.id][LABELS].values
v4 = pd.read_csv(TEAM / "v4_blend_probabilities.csv").set_index("id").loc[test.id][[f"p_{l}" for l in LABELS]].values
p = geo([v4, sub9, ours], [0.85, 0.075, 0.075])
seg = np.select([test.over <= 17, test.over <= 19], [0, 1], 2) * 2 + (test.innings == 2).astype(int).values
W, ef = tune_segmented(p, seg, rounds=4)
print("expected F1", round(ef, 4))
sub = pd.DataFrame({"id": test.id, "label": np.array(LABELS)[(np.log(p) + W[seg]).argmax(1)]})
assert len(sub) == 30000 and sub.label.isin(LABELS).all() and sub.label.nunique() == 7
sub.to_csv(ROOT / "submissions" / "submission_9_aggressive.csv", index=False)
print("wrote submission_9_aggressive.csv", sub.label.value_counts(normalize=True).round(3).to_dict())
