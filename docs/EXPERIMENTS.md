# Experiment log

Scores are macro-F1 on 2025 matches (folds 0 and 1 of 4, about 32,000 deliveries). Class weights are tuned on half the matches and scored on the other half. Differences under about 0.003 are noise.

| # | Model | Log loss | Macro-F1 | Notes |
|---|---|---|---|---|
| 0 | Starter notebook | - | 0.3277 | scored on all of 2025 |
| 1 | LightGBM, match context only | 1.3589 | 0.3990 | no player history |
| 2 | LightGBM + player history | 1.2666 | 0.4353 | single stage history |
| 3 | Neural net, player embeddings | 1.2807 | 0.4273 | |
| 4 | Neural net + history features | 1.2815 | 0.4263 | no gain over 3 |
| 5 | Blend 2 + 4 (50/50) | 1.2623 | 0.4360 | |
| 6 | LightGBM + two-stage matchup history | 1.2692 | 0.4315 | worse: second stage leaked the row's own label |
| 7 | Mixed-effects model alone (fold 0 only) | 1.2958 | - | fold 0 LightGBM was 1.2697 |
| 8 | LightGBM + matchup history + mixed effects | 1.2661 | 0.4351 | **submission_1**, no real gain over 2 |

## Submissions

| File | Model | Validation | Public | Class weights (dot, single, double, four, six, wicket, extra) |
|---|---|---|---|---|
| submission_1.csv | experiment 8, 3 seeds, 600 trees | 0.4351 | not uploaded yet | 0.597, 0.707, 1.661, 1.023, 0.862, 1.101, 1.470 |

## Next
- CatBoost and XGBoost, tuned, then blend with LightGBM and the neural net.
- TabICLv2, a pretrained model for tables, on a Colab T4. Confirm its weight licence first. Recent TabPFN weights are non-commercial, so avoid them in a prize contest.
