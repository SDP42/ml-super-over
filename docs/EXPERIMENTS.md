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
| 9 | CatBoost, 1000 trees, depth 6 | 1.2710 | 0.4322 | about 10 minutes per fold on the laptop |
| 10 | Blend 8 + 9 (50/50) | 1.2660 | 0.4354 | no real gain over 8 |
| 11 | Blend 8 + 9 + neural net 4 (equal) | 1.2611 | 0.4358 | better probabilities, macro-F1 gain is within noise |
| 12 | Blend 2 + 4 + 8 + 9 (equal) | 1.2597 | 0.4353 | best log loss so far |

## Submissions

| File | Model | Validation | Public | Class weights (dot, single, double, four, six, wicket, extra) |
|---|---|---|---|---|
| submission_1.csv | experiment 8, 3 seeds, 600 trees | 0.4351 | 0.4494 (7th of 14 at 11:15 AM, leader 0.4590) | 0.597, 0.707, 1.661, 1.023, 0.862, 1.101, 1.470 |

## Next
- Doubles (F1 0.23) and extras (F1 0.32) are the weakest classes. See `src/report.py`.
- Not done yet: XGBoost, hyperparameter tuning, a Colab notebook.
- TabICLv2, a pretrained model for tables, on a Colab T4. Confirm its weight licence first. Recent TabPFN weights are non-commercial, so avoid them in a prize contest.

## 21 Dec
| # | Model | Log loss | Macro-F1 | Notes |
|---|---|---|---|---|
| 13 | LightGBM, up to 2500 rounds, early stopping | 1.2660 | 0.4342 | still peaks near round 585, so 600 is enough |
| 14 | LightGBM, 48 leaves | 1.2679 | 0.4311 | worse |
| 15 | LightGBM + ground, dew, ball-number history | 1.2668 | 0.4340 | no gain, kept out (`RUNNING` in features.py) |
| 16 | Neural net, current features | 1.2824 | 0.4291 | candidate_nn.csv |
| 17 | Blend LightGBM 0.6 + neural net 0.4 | 1.2625 | 0.4354 | candidate_gbm_nn.csv, no real gain |
| 18 | TabICLv2 pretrained, Colab T4, 40K context rows | 1.2857 | 0.4243 | worse; blend 70/30 with LightGBM gives 0.4328 (Colab's LightGBM 0.4327). Dropped |
| 19 | LightGBM + 2026 season form, first version | 1.2562 | 0.4378 | **not real**: a bug let one feature read the player's figures from a later ball of the same match. Test predictions showed 2.5% wickets against 7.4% in validation, so it was never uploaded |
| 20 | Season form, rates only, bug fixed | 1.2667 | 0.4326 | no gain |
| 21 | Season form, rates + counts scaled by matches per season | 1.2659 | 0.4356 | no gain, switched off (`USE_FORM` in train_gbm.py) |

Lesson: `submit.py` now refuses a file whose predicted class shares differ from validation by more than 3 points. That check is what caught experiment 19.

Season form idea: every test row shows the players' match figures so far (overs 1-15 included). Across 30,000 test matches that is each player's 2026 record, including debutants. Train uses one random visible row per match, so it sees the same kind of evidence, and the row's own match is always left out.

| File | Model | Validation | Public | Class weights (dot, single, double, four, six, wicket, extra) |
|---|---|---|---|---|
| submission_2.csv | experiment 21 (form, leak fixed, counts scaled), 3 seeds | 0.4356 | 0.4483 (no gain over submission 1) | 0.631, 0.705, 1.607, 1.125, 0.758, 1.144, 1.433 |

Why submission 2 despite no validation gain: validation sees 2025 form from about 1,150 matches, while test sees 2026 form from 30,000. The public score tells us whether that denser information helps.
| submission_3.csv | LightGBM 0.7 + XGBoost 0.3 (geometric blend), weights tuned on all 4 folds of 2025 | 0.4403 (4 folds) | 0.4445 (worse than submission 1) | tuned by submit.py |

### Later experiments (all 4 folds of 2025; baseline LightGBM 1.2632 / 0.4397)

| # | Experiment | Log loss | Macro-F1 | Verdict |
|---|---|---|---|---|
| 22 | XGBoost (depth 6, eta 0.05, best near 400 rounds) | 1.2657 | 0.4368 | weaker alone |
| 23 | LightGBM 0.7 + XGBoost 0.3 | 1.2626 | 0.4403 | within noise; uploaded as submission 3 |
| 24 | TabICLv2 fine-tuned on Colab T4 (2,000 rows; 8,000 and 30,000 ran out of GPU memory), folds 0-1 | 1.3078 | 0.4208 | worse than plain TabICLv2, dropped |
| 25 | Drop odd simulator rows from training only (`CLEAN=1`, about 26K rows) | 1.2637 | 0.4403 | no gain: odd rows also appear in test, so they stay |

**Lesson from submission 3:** validation +0.0006 became public -0.0049. The public split (about 9,000 balls) moves by about ±0.005 by chance, so only a validation gain of 0.01 or more is worth an upload. Recency weighting (decay 0.75 per season) gave 1.2633 / 0.4394: no gain.
| 26 | Recency decay 0.5 per season | 1.2654 | 0.4375 | worse: older seasons help |
| 27 | 2026 drift check: rebuild 2024/2025 the way test was sampled | – | – | 2026 has more wickets (8.5% vs about 7%) and fewer extras (6.0% vs about 7%) |
| 28 | Validate on held-out rebuilt 2026 deliveries (`train_gbm.py cv2026 4`) | 1.1616 | 0.4959 | **not usable as a score**: a blank batter on a rebuilt row means a wicket fell, which leaks the label. Labels are exact, so it still measures class rates: predictions match 2026 rates within 0.3 points, so the model already learns the drift from the rebuilt rows and no prior correction is needed |
| 29 | CatBoost with raw batter/bowler/non-striker/venue ids and batter x bowl style as categories (fold 0) | 1.2877 | – | much worse: overfits ids after 140 trees, stopped |

## 21 Dec afternoon: test-like validation and GPU ensemble

**Test-like validation (`cvsim`).** The other 2025 folds exist only as deliveries rebuilt from one random ball per
(match, innings, over), exactly like the 2026 rebuild, plus those seed rows as unlabeled sightings. Rebuilt wicket balls
lose their batter, so 2025 batter-season wicket history is blank, as it is for 2026 on test
(`batSeasonE_wicket` sd 0.024 on train rows, 0.0006 on test rows). All scores below are 4-fold `cvsim`;
macro-F1 is match-weighted (test holds one ball per match) with weights tuned on the other half.

| # | Model | Log loss | Macro-F1 | Notes |
|---|---|---|---|---|
| 30 | LightGBM baseline (`base2`) | 1.2745 | 0.4358 | |
| 31 | + FIXW (wicket column unobserved on rebuilt known-batter rows) | – | – | no-op: the context model already gives those rows p(wicket) 0.002 |
| 32 | + sightings (`SIGHT=1`, sparse) | 1.2745 | 0.4336 | balls faced when seen predicts batter wicket rate (Spearman -0.45), but no gain |
| 33 | + sightings, dense season like test (`sightd`) | 1.2743 | 0.4343 | no gain alone, useful blend member |
| 34 | LightGBM extra-trees variant (`GBMV=2`) | 1.2751 | 0.4345 | |
| 35 | XGBoost on GPU | 1.2751 | 0.4351 | |
| 36 | TabM (pytabkit, GPU) | 1.2758 | 0.4355 | largest blend weight |
| 37 | LightGBM boosted from mixed-effects logits (`INIT=1`) | ~1.279 | – | worse per fold |
| 38 | Mixed-effects prior tuning / 20 extra groups (`tune_mixed.py`) | – | – | 0.001 on the mixed model alone; not used |
| 39 | Blend 30+33+34+35+36, weights by log loss (`blend_opt.py`) | 1.2708 | ~0.437 | |

**Decision rule.** Class weights tuned with no labels, by maximising expected macro-F1 on the blended probabilities of
the rows being predicted (`tune_weights_unlabeled`), scored 0.4374 against 0.4363 for weights tuned on labels (same
halves, 5 repeats). On test this follows the 2026 class mix (more wickets, fewer extras). `submit.py` uses it by default.
| 40 | + TabM second seed (`SEED=7`) | 1.2707 | 0.4386 (label-free rule) / 0.4365 (label rule) | |
| – | CatBoost (1.2785), RealMLP (too slow), LightGBM from mixed logits | – | – | blend weight under 4%, dropped |

| File | Model | Validation (cvsim) | Public |
|---|---|---|---|
| submission_4_final.csv | blend: gbm .089, xgb .064, gbm2 .235, sightd .26, tabm .202, tabm7 .151; label-free class weights | log loss 1.2707, macro-F1 ~0.437-0.439 | pending |

### Evening experiments (cvsim, 4 folds)

| # | Experiment | Log loss | Macro-F1 | Note |
|---|---|---|---|---|
| 41 | Logistic stack of the 6 submission-4 models, cross-fitted by match (`stack_sim.py`) | 1.2700 (C=0.01) | 0.4373 vs blend 0.4371 | no gain over the geometric blend |
| 42 | Oracle: true batter restored on rebuilt wicket balls (`ORACLE=1`, LightGBM) | 1.2707 vs 1.2745 | 0.4371 vs 0.4348 | upper bound of the missing 2026 wicket information |
| 43 | Guess the dismissed batter from the team's at-crease pattern by wicket count | – | – | top-1 right 15%, mean p(true) 0.13: not recoverable, dropped |
| 44 | TabM seeds 11 and 23 | 1.2759 / 1.2776 | 0.4356 / 0.4355 | same as seeds 0 and 7 |
| 45 | LightGBM extra-trees + sightings (`SIGHT=1 GBMV=2`, `sg2`) | 1.2755 | 0.4342 | blend member |
| 46 | 9-model blend (adds tabm11, tabm23, sg2) | 1.2705 vs 1.2707 | 0.4372 vs 0.4371 | lower-variance version of submission 4, gain within noise: **submission_5_blend9.csv**, agrees 98.5% with submission 4 |
| 47 | Doubles specialist on top of the 9-model blend (`doubles.py`): binary LightGBM from the blend's logit, with non-striker, batting team, fielding team, fielding team x field plan, venue x field plan and batting pair encodings | 1.2704 vs 1.2705 | 0.4376 vs 0.4375 | stops after 40 trees: no running signal left. Dropped |
| 48 | Same for extras and wickets (`CLS=extra,wicket`) | 1.2701 | 0.4371 vs 0.4375 | log loss a hair better, F1 not. Dropped |
| 49 | Class weights by over band (16-17, 18-19, 20), label-free (`seg_rule.py`) | – | +0.0007 on cvsim (20/20 halves positive); ±0.0002 on the team blend | kept, effectively neutral |
| 50 | RealMLP, 48 epochs (GPU) | 1.2929 | 0.4339 | blend weight 0: dropped |
| 51 | Team blend: our 9-model blend x teammate's FINAL_sub9 (public 0.4548), geometric 50/50, on the 64,328 shared 2025 rows with test-like innings weights | ours 1.2567, sub9 1.2450, blend 1.2459 | ours 0.4457, sub9 0.4474, **blend 0.4492** (weights 0.4-0.6 all 0.4492-0.4496) | **submission_6_team_blend.csv**; agrees 95.5% with sub9, 95.3% with submission 5. Note sub9's out-of-fold run sees full 2025 history, so it is a little optimistic; 0.5 is below its log-loss optimum |
| 52 | Test-sampling calibration: 7 log-biases fitted on 2025 rows weighted test-like (ours predicts 8.5% wickets vs 10.0% actual), checked on held-out match halves (`calib.py`) | – | ours +0.0003, sub9 +0.0004, ours+sub9 blend −0.0001 (sd ~0.0005) | label-free class weights already absorb the shift: dropped |
| 53 | Majority vote v4 / ours / sub9, ties to v4 | – | – | changes 5.2% of v4; kept only as `candidate_vote_v4_ours_sub9.csv` (no probabilities, no validation) |
| 54 | **Three-pipeline blend**: v4 (captain features + net, public 0.4559) 0.5, sub9 0.25, ours 0.25, geometric, label-free weights (`make_final3.py`) | – | – | **submission_7_team3_blend.csv**; agrees 95.6% with v4, 95.2% with submission 6; wicket 9.5%. v4 has no 2025 out-of-fold run, so its share follows the public scores; the ours/sub9 half was validated (#51) |
| 55 | Submission 7 public score | – | public 0.4550 (v4 alone 0.4559) | differ on ~400 public balls: a 0.0009 gap is within noise (~±0.003 for files this close) |
| 56 | **v4-led blend**: v4 0.7, sub9 0.15, ours 0.15 (`make_final3.py 0.7 submission_8_v4led_blend`) | – | – | v4's own simulation puts it ~0.006 macro-F1 above LightGBM-only pipelines like sub9 and ours, so it gets the larger share; agrees 97.1% with v4. **submission_8_v4led_blend.csv** |
| 57 | **Riskier variant**: v4 0.85 + sub9/ours 0.075 each, label-free class weights per over band x innings on the test itself (`make_aggressive.py`) | – | – | **submission_9_aggressive.csv**, agrees 98.3% with v4; the finer split was neutral on 2025, so this is a gamble |
