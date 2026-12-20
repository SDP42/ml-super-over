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
