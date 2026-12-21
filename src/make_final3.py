"""Final three-pipeline blend: v4 (captain features + neural net, public 0.4559) 0.5, teammate FINAL_sub9 0.25,
our 9-model cvsim blend 0.25, geometric, then label-free class weights on the blended test probabilities.

The ours/sub9 50/50 split was validated on shared 2025 rows (0.4492 vs 0.4474 / 0.4457). v4 has no 2025
out-of-fold run, so its share follows the public scores: half the weight, the other two splitting the rest.
Usage (from src/): python make_final3.py [v4 share] [out name]   (default 0.5, submission_7_team3_blend)
"""
import sys
import numpy as np
import pandas as pd

from blend import geo
from data import ART, DATA, LABELS, ROOT
from metric import tune_weights_unlabeled

TEAM = ROOT / "submissions" / "team_inputs"
OURS = dict(gbm=0.081, xgb=0.05, gbm2=0.151, sightd=0.215, tabm=0.103, tabm7=0.065, tabm11=0.146, tabm23=0.05, sg2=0.138)

if __name__ == "__main__":
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    Z = [np.load(ART / f"test_{n}.npz", allow_pickle=True) for n in OURS]
    w = np.array(list(OURS.values()))
    ours = pd.DataFrame(geo([z["p"] for z in Z], w / w.sum()), index=Z[0]["id"].astype(str)).loc[test.id].values
    sub9 = pd.read_csv(TEAM / "FINAL_sub9_test_probs.csv").set_index("id").loc[test.id][LABELS].values
    v4 = pd.read_csv(TEAM / "v4_blend_probabilities.csv").set_index("id").loc[test.id][[f"p_{l}" for l in LABELS]].values
    a = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    out = sys.argv[2] if len(sys.argv) > 2 else "submission_7_team3_blend"
    p = geo([v4, sub9, ours], [a, (1 - a) / 2, (1 - a) / 2])
    cw, ef = tune_weights_unlabeled(p)
    print("class weights", dict(zip(LABELS, np.exp(cw).round(3))), "expected F1", round(ef, 4))
    sub = pd.DataFrame({"id": test.id, "label": np.array(LABELS)[(np.log(p) + cw).argmax(1)]})
    assert len(sub) == 30000 and sub.label.isin(LABELS).all() and sub.label.nunique() == 7 and sub.id.is_unique
    sub.to_csv(ROOT / "submissions" / f"{out}.csv", index=False)
    print("wrote", out, sub.label.value_counts(normalize=True).round(3).to_dict())
