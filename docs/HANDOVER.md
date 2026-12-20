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
