# Handover for teammates

## How it works
1. `reconstruct.py` rebuilds about 77,000 earlier 2026 deliveries from the `this_over` column of the test file. Verified exact on 214,312 train deliveries.
2. `features.py` builds match state, over history and player features.
3. Player history = shrunk (observed - expected) outcome rates, always computed without the row's own match fold.
4. Models output probabilities. `metric.py` picks the class with the highest weight x probability, with weights tuned for macro-F1.

## Rules we must respect
- Only the provided data. No outside data and no hand labelling of test rows.
- Do not share code, predictions or labels with other teams. Keep the repo private until submission.
- The best upload must be reproducible from this repo.

## Do not do
- Random-split validation. It looks better than the real test because the test is a new season.
- Player averages computed with the row's own match included. That leaks the label.
- Dropping "impossible" rows (negative scores, bowlers past 24 balls). The test set has them too.
- Tuning to the public leaderboard. It is only 30% of the test.

## Not worth trying
- Venue or team identity features: measured signal is about zero.
- Fine-tuning a large language model: the inputs are numbers and categories, with no text to exploit.

## Lessons from 21 Dec
- **Rebuilt-row wicket bias.** A rebuilt 2026 ball whose batter is known is never a wicket (the dismissed batter cannot be recovered from `this_over`). Train the *final* models on real 2022–2025 rows only (`NO26=1`); the rebuilt balls still feed the player features. Our 2025 validation cannot see this bias, because its rows are 2025.
- **The test samples one innings, then one ball**, so it has more wickets (about 10%) than an average death-over ball (about 8%).
- **What added to LightGBM:** only TabM (+0.0013 F1 over 4 folds). Logistic regression and extra-trees lowered log loss but not F1. XGBoost, CatBoost, RealMLP, MLP-PLR, TabICL, EBM, one-vs-rest and DART did not help or were too slow.
- **Signals checked and already captured:** extras come in streaks (25% after an extra vs 3.3%), the captain's field reflects batter power (r = 0.82 with six rate), situational matchups, age and experience. No after-the-ball leaks.
- **Label-free class weights** (expected macro-F1 on the test probabilities) follow the test's class mix.
