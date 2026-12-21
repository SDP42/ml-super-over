"""Optuna search over LightGBM settings on 2025 fold 0, by validation log loss.

Usage: python src/optuna_gbm.py [trials]. Uses lr 0.08 and early stopping so a trial takes about 1-2 minutes;
the best settings are then rerun at lr 0.03 on all folds before they are trusted.
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import optuna

from train_gbm import P1, build

d, X, y, tr, te, _ = build(0)
dtr = lgb.Dataset(X[tr], y[tr], free_raw_data=False)
dva = lgb.Dataset(X[te], y[te], reference=dtr)


def objective(t):
    p = {**P1, "learning_rate": 0.08, "num_threads": 4, "verbose": -1,
         "num_leaves": t.suggest_int("num_leaves", 8, 96, log=True),
         "min_data_in_leaf": t.suggest_int("min_data_in_leaf", 50, 2000, log=True),
         "feature_fraction": t.suggest_float("feature_fraction", 0.1, 0.7),
         "bagging_fraction": t.suggest_float("bagging_fraction", 0.5, 1.0), "bagging_freq": 1,
         "lambda_l2": t.suggest_float("lambda_l2", 0.1, 100, log=True),
         "lambda_l1": t.suggest_float("lambda_l1", 1e-3, 10, log=True),
         "min_gain_to_split": t.suggest_float("min_gain_to_split", 0, 1),
         "max_bin": t.suggest_categorical("max_bin", [63, 127, 255]),
         "path_smooth": t.suggest_float("path_smooth", 0, 50)}
    log = {}
    lgb.train(p, dtr, 1500, valid_sets=[dva],
              callbacks=[lgb.record_evaluation(log), lgb.early_stopping(50, verbose=False)])
    c = log["valid_0"]["multi_logloss"]
    t.set_user_attr("rounds", int(np.argmin(c)) + 1)
    return min(c)


if __name__ == "__main__":
    s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    s.enqueue_trial({"num_leaves": 24, "min_data_in_leaf": 300, "feature_fraction": 0.3, "bagging_fraction": 0.8,
                     "lambda_l2": 10, "lambda_l1": 1e-3, "min_gain_to_split": 0, "max_bin": 255, "path_smooth": 0})
    t0 = time.time()
    s.optimize(objective, n_trials=int(sys.argv[1]) if len(sys.argv) > 1 else 25,
               callbacks=[lambda st, tr: print(f"trial {tr.number} logloss {tr.value:.4f} best {st.best_value:.4f} "
                                               f"{time.time() - t0:.0f}s", flush=True)])
    print("best", s.best_value, s.best_params, s.best_trial.user_attrs)
