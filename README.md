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
