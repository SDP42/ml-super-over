import os
"""Rebuild the earlier deliveries of an over from a single row.

`this_over` lists the outcomes already seen in the over. Strike rotation and the
bowler/batter counters are deterministic, so walking backwards from a row gives the
exact state before each earlier ball, together with its known outcome.
The batter who got out is not recorded, so that player becomes missing.
"""
import numpy as np
import pandas as pd

TOK2LAB = {".": "dot", "1": "single", "2": "double", "3": "double",
           "4": "four", "6": "six", "W": "wicket", "wd": "extra"}
RUNS = {".": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "W": 0, "wd": 1}


def reconstruct(d):
    cur = d.drop(columns=["label"], errors="ignore").copy()
    cur["src_id"] = cur["id"]
    num = ["batter_runs", "batter_balls", "non_striker_runs", "non_striker_balls", "fielders_out"]
    cur[num] = cur[num].astype(float)
    cur["_tok"] = cur.this_over.fillna("").str.split()
    out = []
    while True:
        cur = cur[cur._tok.str.len() > 0].copy()
        if cur.empty:
            break
        last = cur._tok.str[-1]
        runs, legal = last.map(RUNS), (last != "wd").astype(int)
        wkt = last == "W"
        swap = last.isin(["1", "3"])
        a = cur.loc[swap, ["batter_id", "batter_runs", "batter_balls"]].values
        b = cur.loc[swap, ["non_striker_id", "non_striker_runs", "non_striker_balls"]].values
        cur.loc[swap, ["non_striker_id", "non_striker_runs", "non_striker_balls"]] = a
        cur.loc[swap, ["batter_id", "batter_runs", "batter_balls"]] = b
        cur.loc[wkt, "batter_id"] = np.nan
        cur.loc[wkt, ["batter_runs", "batter_balls"]] = np.nan
        for c in ["batter_runs", "batter_balls", "non_striker_runs", "non_striker_balls"]:
            cur[c] = cur[c].astype(float)
        cur["batter_runs"] -= runs * (last != "wd")
        cur["batter_balls"] -= legal
        cur["score"] -= runs
        cur["bowler_runs"] -= runs
        cur["wickets"] -= wkt.astype(int)
        cur["bowler_wickets"] -= wkt.astype(int)
        cur["bowler_balls"] -= legal
        cur["ball"] -= legal
        cur["balls_remaining"] += legal
        cur["delivery"] -= 1
        cur["_tok"] = cur._tok.str[:-1]
        cur["fielders_out"] = np.nan  # can change ball to ball
        cur["this_over"] = cur._tok.str.join(" ").where(lambda s: s != "")
        cur["prev_ball"] = cur._tok.str[-1].replace("3", "2")
        cur["label"] = last.map(TOK2LAB)
        cur["id"] = cur.src_id + "_" + cur.delivery.astype(str)
        out.append(cur.drop(columns="_tok").copy())
    h = pd.concat(out, ignore_index=True)
    if os.environ.get("MASK"):  # blank batter/non-striker on every rebuilt row, so a missing batter no longer signals a wicket
        h[["batter_id", "batter_runs", "batter_balls", "non_striker_id", "non_striker_runs", "non_striker_balls"]] = np.nan
    return h


if __name__ == "__main__":
    from data import load
    train, test, _, _ = load()
    key = ["match_id", "innings", "over"]
    truth = train.set_index(key + ["delivery"])
    r = reconstruct(train.groupby(key).tail(1)).set_index(key + ["delivery"])
    truth = truth.loc[r.index]
    print("rebuilt train deliveries checked:", len(r))
    for c in ["label", "ball", "score", "wickets", "balls_remaining", "batter_id", "non_striker_id", "batter_runs",
              "batter_balls", "non_striker_runs", "non_striker_balls", "bowler_balls", "bowler_runs",
              "bowler_wickets", "this_over", "prev_ball", "field_plan"]:
        known = r[c].notna()
        print(f"{c:20s} known {known.mean():.3f}  exact {(r[c][known] == truth[c][known]).mean():.5f}")
    h = reconstruct(test)
    print("rebuilt 2026 deliveries:", len(h), "striker known:", round(h.batter_id.notna().mean(), 3))
    print(h.label.value_counts(normalize=True).round(3).to_dict())
