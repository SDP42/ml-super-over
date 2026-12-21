"""Run a pytabkit model on 4 folds and the test set, saving after every fold.
Usage: python src/run_pytabkit_folds.py MLP_PLR_D_Classifier short_name"""
import sys

import numpy as np

import train_pytabkit as T
from data import ART

name, short = sys.argv[1], sys.argv[2]
for f in range(4):
    d, y, p = T.run(name, f)
    np.savez(ART / f"cv_{short}_f{f}.npz", id=d.id.values.astype(str), y=y, p=p, g=d.group.values.astype(str))
    print("saved fold", f, flush=True)
d, _, p = T.run(name, None)
np.savez(ART / f"test_{short}.npz", id=d.id.values.astype(str), p=p)
print("saved test", flush=True)
