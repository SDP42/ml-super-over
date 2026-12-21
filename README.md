# ML Super Over

Predicting the outcome of T20 death-over deliveries (7 classes, macro-F1) for the Hack4Hack ML Super Over challenge.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Unzip the competition data into `ml-super-over-dataset/` (not committed), or set `DATA_DIR`.

## Data quality

`python src/data_quality.py` runs the audit and writes `reports/data_quality.csv`.

- No duplicates, bad labels, unknown ids or broken over/ball arithmetic.
- About 3% of temperature and humidity values are missing, unrelated to the label.
- Other blanks are structural: `target` in innings 1, `this_over` on the first ball, bowling stats of non-bowlers.
- Some match states are impossible in real cricket (negative scores, batter runs above the team score, bowlers past 24 balls). They occur in train and test alike, so rows are kept.

## Reproduce submission 1

```bash
.venv/bin/python src/train_gbm.py cv 2
.venv/bin/python src/train_gbm.py full
.venv/bin/python src/submit.py submission_1 gbm=1
```

About 10 minutes on an 8 GB laptop. LightGBM and PyTorch deadlock if they share a process on macOS, so the mixed-effects step runs separately.

## Final candidates (21 Dec)

| File | What it is | Validation | Public |
|---|---|---|---|
| `submissions/candidate_final_no26.csv` | 6-seed LightGBM + TabM (50/50 geometric), both trained without the rebuilt 2026 balls, label-free class weights | blend 0.4416 (4 folds, before the fix) | – |
| `submissions/candidate_teammate_v3_final.csv` | teammate's pipeline: captain-view features, rebuilt-row bias fix, test-like weights, 4-seed LightGBM (branch `captain-features-rebuilt-bias-fix`) | 0.4463 (simulated full mode) | – |
| `submissions/friend_sub7_v2_masked_public_04517.csv` | teammate's earlier file | 0.4474 (weighted) | 0.4517 |
| `submissions/candidate_blend_gbm_tabm.csv` | LightGBM + TabM before the wicket fix | 0.4416 | – |

**Why the fix matters.** A rebuilt 2026 ball whose batter is known is never a wicket, because the dismissed batter cannot be recovered from `this_over`. A final model trained on those balls learns that a 2026 ball with a known batter is not a wicket, and every real test row has a known batter. Training the final models on real 2022–2025 rows only (the rebuilt balls still feed the player features) raises the mean predicted wicket rate on test from 8.1% to 9.3%.

## Reproduce `candidate_final_no26.csv`

```bash
# Mac (CPU): 6-seed LightGBM without rebuilt 2026 balls
NO26=1 TEST_OUT=test_gbm_no26.npz .venv/bin/python src/train_gbm.py full
NO26=1 SEED_OFFSET=10 TEST_OUT=test_gbm_no26_b.npz .venv/bin/python src/train_gbm.py full
# average the two npz files -> test_gbm_no26.npz (see docs/EXPERIMENTS.md #71)
# GPU (Colab T4): TabM without rebuilt 2026 balls, then the blend
NO26=1 SEED=0 TEST_OUT=test_tabm_no26.npz python src/train_pytabkit.py tabm full
python src/final_no26.py                                  # 50/50 blend + label-free weights -> final_no26.csv
```

The 4-fold validation of the LightGBM + TabM blend: `python src/train_pytabkit.py tabm cv 4` on the GPU, then `src/blend_tabm.py`.

## Docs

- [Data insights](docs/DATA_INSIGHTS.md): trends that drive the features
- [Experiment log](docs/EXPERIMENTS.md): every model tried, scores, class weights, next ideas
- [Handover](docs/HANDOVER.md): how it works, contest rules, what to avoid
