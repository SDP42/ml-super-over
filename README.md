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

## Docs

- [Data insights](docs/DATA_INSIGHTS.md): trends that drive the features
- [Experiment log](docs/EXPERIMENTS.md): every model tried, scores, class weights, next ideas
- [Handover](docs/HANDOVER.md): how it works, contest rules, what to avoid

## Reproduce submission 4 (final, 21 Dec)

Six-model blend tuned on the test-like validation (`cvsim`); about 1.5 hours on a laptop with an RTX 4060.
GPU: CUDA PyTorch (`pip install torch --index-url https://download.pytorch.org/whl/cu128`), XGBoost `device="cuda"`.
On Windows set `PYTHONUTF8=1` (pytabkit prints emoji). Run from `src/` with `DATA_DIR` pointing at the data.

```bash
python train_gbm.py full                                  # test_gbm      (cvsim: TAG=base2 python train_gbm.py cvsim 4)
GBMV=2 TAG=gbm2 python train_gbm.py full                  # test_gbm2     (and cvsim 4)
SIGHT=1 TAG=sightd python train_gbm.py full               # test_sightd   (and cvsim 4)
python train_xgb.py full                                  # test_xgb      (and cvsim 4)
TAG=tabm python train_pytabkit.py tabm full               # test_tabm     (and cvsim 4)
SEED=7 TAG=tabm7 python train_pytabkit.py tabm full       # test_tabm7    (and cvsim 4)
python submit.py submission_4_final base2sim:gbm=0.089 xgbsim:xgb=0.064 gbm2sim:gbm2=0.235 \
    sightdsim:sightd=0.26 tabmsim:tabm=0.202 tabm7sim:tabm7=0.151
```

Blend weights come from `python blend_opt.py base2sim xgbsim gbm2sim sightdsim tabmsim tabm7sim` (log loss).
Class weights are tuned without labels on the blended test probabilities (`tune_weights_unlabeled`).

### Submission 5 (9-model blend)

Same as submission 4 plus three models:

```bash
SEED=11 TAG=tabm11 python train_pytabkit.py tabm full    # and cvsim 4
SEED=23 TAG=tabm23 python train_pytabkit.py tabm full    # and cvsim 4
SIGHT=1 GBMV=2 TAG=sg2 python train_gbm.py full          # and cvsim 4
python submit.py submission_5_blend9 base2sim:gbm=0.081 xgbsim:xgb=0.05 gbm2sim:gbm2=0.151 sightdsim:sightd=0.215 \
    tabmsim:tabm=0.103 tabm7sim:tabm7=0.065 tabm11sim:tabm11=0.146 tabm23sim:tabm23=0.05 sg2sim:sg2=0.138
```

### Submission 6 (team blend, final)

Our 9-model blend (submission 5) combined geometrically 50/50 with the teammate's FINAL_sub9 probabilities
(LightGBM + XGBoost with season-form and field-setting features, public 0.4548), then label-free class weights
per over band. The teammate's probability files are in `submissions/team_inputs/`.

```bash
python make_final.py submission_6_team_blend 0.5 ../submissions/team_inputs/FINAL_sub9_test_probs.csv \
    ../submissions/team_inputs/FINAL_sub9_oof2025_probs.csv gbm=0.081 xgb=0.05 gbm2=0.151 sightd=0.215 \
    tabm=0.103 tabm7=0.065 tabm11=0.146 tabm23=0.05 sg2=0.138
```

### Submission 7 (three-pipeline blend, final)

v4 (team branch `captain-features-rebuilt-bias-fix`, public 0.4559) 0.5 + FINAL_sub9 0.25 + our 9-model blend 0.25,
geometric, then label-free class weights. Inputs are in `submissions/team_inputs/`; our model files come from the
submission 5 commands above.

```bash
cd src && python make_final3.py                                    # submission 7 (v4 share 0.5)
cd src && python make_final3.py 0.7 submission_8_v4led_blend      # submission 8 (v4 share 0.7)
```
