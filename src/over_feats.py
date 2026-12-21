"""Whole-over history features from the this_over token string: counts of each outcome so far,
the current streak (length and outcome), boundaries and dots in a row. Test rows only see
their own over, so this is the in-match history the model can use."""
import numpy as np
import pandas as pd

TOK = {".": 0, "1": 1, "2": 2, "3": 2, "4": 3, "6": 4, "W": 5}


def tok_class(t):
    return TOK.get(t, 6 if t[:2] in ("wd", "nb", "lb") or t in ("b", "5") or not t[0].isdigit() and t != "W" else 1)


def over_features(this_over):
    rows = []
    for s in this_over.fillna("").values:
        c = [tok_class(t) for t in s.split()]
        n = np.bincount(c, minlength=7) if c else np.zeros(7, int)
        streak, sc = 0, -1
        for k in reversed(c):
            if sc in (-1, k):
                sc, streak = k, streak + 1
            else:
                break
        bnd = 0
        for k in reversed(c):
            if k in (3, 4):
                bnd += 1
            else:
                break
        rows.append([*n, len(c), streak, sc, bnd, (n[3] + n[4]) / max(len(c), 1), n[0] / max(len(c), 1)])
    cols = [f"ov_n_{k}" for k in ["dot", "single", "double", "four", "six", "wicket", "extra"]] + [
        "ov_len", "ov_streak", "ov_streak_cls", "ov_bnd_run", "ov_bnd_frac", "ov_dot_frac"]
    return pd.DataFrame(rows, columns=cols, index=this_over.index)
