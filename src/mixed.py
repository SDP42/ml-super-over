"""Mixed-effects multinomial model: log p = log p0(context) + shrunk player and matchup effects.

All effects are estimated jointly with a Gaussian prior (ridge) whose strength per group
reflects how much that group really varies. Called as a script by train_gbm.build.
"""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import LABELS
from features import WKT, _join, key_frame, no_wicket_rows

torch.set_num_threads(8)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# name: (key columns, prior sd of the effect on the logit scale, which side it belongs to)
GROUPS = {
    "bat": (("batter_id",), 0.50, "bat"), "bowl": (("bowler_id",), 0.45, "bowl"),
    "ns": (("non_striker_id",), 0.04, "bat"),
    "bat_style": (("batter_id", "style"), 0.25, "bat"), "bat_plan": (("batter_id", "field_plan"), 0.25, "bat"),
    "bat_season": (("batter_id", "season"), 0.15, "bat"), "bowl_season": (("bowler_id", "season"), 0.12, "bowl"),
    "role_style": (("role", "style"), 0.15, "bowl"), "role_plan": (("role", "field_plan"), 0.15, "bat"),
}


def index_keys(d, players, groups=GROUPS):
    k = key_frame(d, players)
    cols, sizes = [], []
    for c, _, _ in groups.values():
        codes, u = pd.factorize(_join(k, *c))
        cols.append(codes + 1)  # 0 = missing
        sizes.append(len(u) + 1)
    return np.stack(cols, 1), sizes


def fit(I, sizes, sds, logp0, y, train, iters=60, cond=None):
    """MAP estimate by L-BFGS. Returns one effect table per group."""
    off = np.cumsum([0] + sizes[:-1])
    J = torch.as_tensor(I[train] + off, device=DEV)
    sd = torch.cat([torch.full((s, 1), float(v)) for s, v in zip(sizes, sds)]).to(DEV)
    L = torch.as_tensor(logp0[train], dtype=torch.float32, device=DEV)
    Y = torch.as_tensor(y[train], device=DEV)
    if cond is not None:  # conditional likelihood: these rows are known not to be wickets
        L = L.clone()
        L[torch.as_tensor(cond[train], device=DEV), WKT] = -1e4
    live = torch.ones(sum(sizes), 1, device=DEV)
    live[torch.as_tensor(off, device=DEV)] = 0
    z = torch.zeros(sum(sizes), 7, device=DEV, requires_grad=True)
    b = torch.zeros(7, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([z, b], max_iter=iters, history_size=8, line_search_fn="strong_wolfe",
                            tolerance_change=1e-7)
    n = len(Y)

    def closure():
        opt.zero_grad()
        W = z * sd * live
        loss = (F.cross_entropy(L + b + F.embedding_bag(J, W, mode="sum"), Y, reduction="sum") + 0.5 * (z ** 2).sum()) / n
        loss.backward()
        return loss

    opt.step(closure)
    W = (z * sd * live).detach().cpu().numpy()
    return [W[o:o + s] for o, s in zip(off, sizes)], b.detach().cpu().numpy()


def effects(W, I):
    return np.stack([w[I[:, j]] for j, w in enumerate(W)], 1)  # rows x groups x 7


def oof_effects(d, y, p0, fold, hist_mask, players, n_split=5):
    """Effects for every row from a fit that never saw the row's match fold."""
    I, sizes = index_keys(d, players)
    sds = [v[1] for v in GROUPS.values()]
    lp = np.log(np.clip(p0, 1e-6, 1))
    out = np.zeros((len(d), len(GROUPS), 7), "float32")
    bias = np.zeros((len(d), 7), "float32")
    for k in range(n_split):
        hold = fold % n_split == k
        W, b = fit(I, sizes, sds, lp, y, hist_mask & ~hold, cond=no_wicket_rows(d.reset_index(drop=True)))
        out[hold] = effects(W, I[hold])
        bias[hold] = b
    return out, bias


def mixed_features(d, y, p0, fold, hist_mask, players):
    """Batter side, bowler side and total log-odds as features."""
    e, b = oof_effects(d, y, p0, fold, hist_mask, players)
    side = np.array([v[2] for v in GROUPS.values()])
    bat, bowl = e[:, side == "bat"].sum(1), e[:, side == "bowl"].sum(1)
    tot = np.log(np.clip(p0, 1e-6, 1)) + b + bat + bowl
    tot -= np.log(np.exp(tot).sum(1, keepdims=True))
    return pd.concat([pd.DataFrame(v, columns=[f"{n}_{l}" for l in LABELS]).astype("float32")
                      for n, v in (("mxBat", bat), ("mxBowl", bowl), ("mxTot", tot))], axis=1)


def nll(y, logit):
    logit = logit - logit.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(logit).sum(1)) - logit[np.arange(len(y)), y]))


if __name__ == "__main__":
    pd.to_pickle(mixed_features(*pd.read_pickle(sys.argv[1])), sys.argv[2])
