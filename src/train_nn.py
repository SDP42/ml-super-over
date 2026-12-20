"""Neural net with learned player embeddings. Usage: python src/train_nn.py [cv|full] [n] [seeds]

Batter and bowler each get a latent vector that feeds both an additive path and the
interaction network. IDs are randomly hidden in training so that the net also learns to
rely on career stats, which is all it has for debutants.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import ART
from dataset import assemble
from features import CATS, TOKENS
from metric import honest_score

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
MAXLEN = 12


def matrices(d, X, tr):
    num = X.drop(columns=list(CATS)).astype("float32")
    for c in ["runs_needed", "req_rate", "rr_gap", "batter_balls", "non_striker_balls"]:
        num[c + "_log"] = np.sign(num[c]) * np.log1p(num[c].abs())
    na = num.isna()
    flags = na.loc[:, na.any()].astype("float32").add_suffix("_na")
    mu, sd = num[tr].mean(), num[tr].std().replace(0, 1)
    num = ((num - mu) / sd).clip(-5, 5).fillna(0)
    levels = [pd.get_dummies(X[c], dtype="float32", prefix=c) for c in CATS]
    oh = [pd.get_dummies(X[c].astype(int), dtype="float32", prefix=c) for c in ["over", "ball", "wickets"]]
    A = pd.concat([num, flags] + levels + oh, axis=1).values.astype("float32")
    tok = {t: i + 1 for i, t in enumerate(TOKENS)}
    seq = np.zeros((len(d), MAXLEN), dtype="int64")
    for i, s in enumerate(d.this_over.fillna("").str.split()):
        for j, t in enumerate(s[::-1][:MAXLEN]):  # position 0 is the latest ball
            seq[i, j] = tok[t]
    ids = []
    for c in ["batter_id", "bowler_id", "non_striker_id", "venue_id"]:
        seen = set(d[c][tr].dropna())
        lut = {p: i + 1 for i, p in enumerate(sorted(seen))}
        ids.append(d[c].map(lut).fillna(0).astype("int64").values)
    return A, seq, np.stack(ids, 1)


class Net(nn.Module):
    def __init__(self, n_in, sizes, emb=12, hid=192, drop=0.25):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(n + 1, k, padding_idx=0) for n, k in zip(sizes, (emb, emb, 4, 4))])
        for e in self.emb:
            nn.init.normal_(e.weight, 0, 0.02)
            e.weight.data[0] = 0
        self.tok = nn.Embedding(len(TOKENS) + 1, 8, padding_idx=0)
        n = n_in + 2 * emb + 8 + 8 * MAXLEN
        self.f = nn.Sequential(nn.Linear(n, hid), nn.SiLU(), nn.Dropout(drop),
                               nn.Linear(hid, hid), nn.SiLU(), nn.Dropout(drop))
        self.out = nn.Linear(hid, 7)
        self.lin = nn.Linear(n, 7)

    def forward(self, a, s, i, hide=0.0):
        if self.training and hide:
            i = i * (torch.rand(i.shape, device=i.device) > hide)
        e = [m(i[:, k]) for k, m in enumerate(self.emb)]
        x = torch.cat([a, self.tok(s).flatten(1)] + e, 1)
        return self.out(self.f(x)) + self.lin(x)


def fit_predict(A, S, I, y, tr, te, seed, epochs=12, bs=1024, lr=2e-3, emb_wd=0.15, y_te=None, **kw):
    torch.manual_seed(seed)
    T = lambda v: torch.as_tensor(v, device=DEV)
    a, s, i, yy = T(A), T(S), T(I), T(y)
    net = Net(A.shape[1], I.max(0), **kw).to(DEV)
    ids = [p for e in net.emb for p in e.parameters()]
    rest = [p for n, p in net.named_parameters() if not n.startswith("emb.")]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": 0.02}, {"params": ids, "weight_decay": emb_wd}], lr=lr)
    idx = np.where(tr)[0]
    steps = epochs * (len(idx) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr * 2], total_steps=steps, pct_start=0.15)
    tei = T(np.where(te)[0])
    rng = np.random.default_rng(seed)

    def predict():
        net.eval()
        with torch.no_grad():
            return torch.cat([net(a[b], s[b], i[b]).softmax(1) for b in tei.split(8192)]).cpu().numpy()

    for ep in range(epochs):
        net.train()
        perm = T(rng.permutation(idx)[: steps // epochs * bs])
        for b in perm.split(bs):
            loss = F.cross_entropy(net(a[b], s[b], i[b], hide=0.1), yy[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        if y_te is not None and ep >= epochs - 5:
            p = predict()
            print(f"   ep {ep + 1} logloss {-np.log(p[np.arange(len(p)), y_te]).mean():.4f}", flush=True)
    return predict()


def run(val_fold, seeds, **kw):
    t = time.time()
    d, X, y, tr, te, _ = assemble(val_fold)
    A, S, I = matrices(d, X, tr)
    ps = [fit_predict(A, S, I, y, tr, te, s, y_te=y[te] if val_fold is not None and s == 0 else None, **kw)
          for s in range(seeds)]
    print(f"  {time.time() - t:.0f}s", flush=True)
    return d[te], y[te], np.mean(ps, 0)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    n, seeds = int(sys.argv[2]), int(sys.argv[3])
    if sys.argv[1] == "cv":
        R = [run(f, seeds) for f in range(n)]
        y, p = (np.concatenate([r[i] for r in R]) for i in (1, 2))
        g = np.concatenate([r[0].match_id.values for r in R])
        print(f"nn: logloss {-np.log(p[np.arange(len(y)), y]).mean():.4f} macro-F1 {honest_score(y, p, g):.4f}")
        np.savez(ART / "cv_nn.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g.astype(str))
    else:
        d, _, p = run(None, seeds)
        np.savez(ART / "test_nn.npz", id=d.id.values.astype(str), p=p)
