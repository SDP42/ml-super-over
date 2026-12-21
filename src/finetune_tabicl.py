"""Fine-tune TabICLv2 on our data (GPU). Usage: python src/finetune_tabicl.py [context_rows] [epochs]

Plain TabICLv2 scored 0.424 against LightGBM's 0.433 on Colab. Fine-tuning adapts its weights
to cricket deliveries. Scores fold 0 and 1 of 2025 like the other models, then predicts test.
"""
import sys
import time

import numpy as np
from tabicl import FinetunedTabICLClassifier, TabICLClassifier

from data import ART
from metric import honest_score
from train_gbm import build
from train_tabicl import compact

N_CTX = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def tuned(val_fold, rng):
    d, X, y, tr, te, _ = build(val_fold)
    Z = compact(X).values
    idx = rng.permutation(np.where(tr)[0])
    fit_idx, hold = idx[:N_CTX], idx[N_CTX:N_CTX + 5000]
    clf = FinetunedTabICLClassifier(epochs=EPOCHS, learning_rate=1e-5, n_estimators_finetune=2,
                                    n_estimators_validation=2, n_estimators_inference=4,
                                    early_stopping=True, patience=3, eval_metric="log_loss", random_state=0)
    clf.fit(Z[fit_idx], y[fit_idx], X_val=Z[hold], y_val=y[hold], output_dir=str(ART / f"tabicl_ft_{val_fold}"))
    best = ART / f"tabicl_ft_{val_fold}" / "best.ckpt"
    inf = TabICLClassifier(model_path=str(best), n_estimators=4, batch_size=2) if best.exists() else clf
    if inf is not clf:
        inf.fit(Z[fit_idx], y[fit_idx])
    rows = np.where(te)[0]
    p = np.concatenate([inf.predict_proba(Z[b]) for b in np.array_split(rows, max(1, len(rows) // 4000))])
    return d[te], y[te], p


if __name__ == "__main__":
    t, rng = time.time(), np.random.default_rng(0)
    R = [tuned(f, rng) for f in (0, 1)]
    y, p = (np.concatenate([r[i] for r in R]) for i in (1, 2))
    g = np.concatenate([r[0].match_id.values for r in R]).astype(str)
    print(f"tabicl fine-tuned: logloss {-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean():.4f} "
          f"macro-F1 {honest_score(y, p, g):.4f} {time.time() - t:.0f}s", flush=True)
    np.savez(ART / "cv_tabicl_ft.npz", id=np.concatenate([r[0].id.values for r in R]).astype(str), y=y, p=p, g=g)
    d, _, p = tuned(None, rng)
    np.savez(ART / "test_tabicl_ft.npz", id=d.id.values.astype(str), p=p)
