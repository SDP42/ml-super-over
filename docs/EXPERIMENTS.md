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
| 30 | Optuna LightGBM (8 leaves, min_data 784, l2 47.5, path_smooth 31), lr 0.03, fold 0 | 1.2690 | – | fold-0 baseline is 1.2683: no gain, stopped |
| 31 | RealMLP (pytabkit, 64 epochs, Mac GPU), fold 0 | 1.2842 | 0.4344 | LightGBM fold 0: 0.4349. Logistic stack of both: 0.4368 (+0.002) |
| 32 | Missed-signal check: LightGBM on every raw column (ids, teams, match order, id characters) boosted on top of our out-of-fold predictions | 1.2632 → 1.2634 | – | stops at iteration 1 on all 4 folds: no raw column carries signal our model misses |
| 33 | Public-split noise: 400 random 9,000-row samples of our 2025 out-of-fold predictions | – | sd 0.0056 | 95% range 0.432–0.455; the luckiest of 30 equal teams gains up to +0.011 (upper bound, since teams share the same rows) |
| 34 | RealMLP (pytabkit, 64 epochs, Mac GPU), all 4 folds | 1.2799 | 0.4397 | ties LightGBM on F1 alone |
| 35 | Logistic stack LightGBM + RealMLP (4 folds) | 1.2619 | 0.4410 | +0.0013 over LightGBM; adding XGBoost gives 0.4406 |
| 36 | LightGBM with class-balanced training weights (1/prior)^0.5, 4 folds | 1.3056 | 0.4392 | no gain; plain argmax already 0.4376. Adding it to the LightGBM + RealMLP stack: 0.4401 (worse than 0.4410) |
| 37 | 3-seed LightGBM, 4 folds | 1.2623 | 0.4403 | +0.0006 over 1 seed |
| 38 | Whole-over history features (counts per outcome, streaks) boosted on top of 3-seed LightGBM | 1.2623 → 1.2622 | 0.4397 | no signal: prev_ball/prev2/prev3/over_runs already hold it |
| 39 | TabM (pytabkit) on the Colab T4, folds 0–2 | 1.2703 / 1.2668 / 1.2516 | – | best non-tree model so far; Colab runtime then hit its limit and the GPU quota ran out. Rerunning on the Mac GPU (30 epochs, batch 1024) |
| 40 | 2025 fold 0, LightGBM trained with the rebuilt 2026 balls added (as the final test model already is) | 1.2656 | 0.4393 | fold-0 baseline without them: 1.2683 / 0.4349. The rebuilt balls help |
| 41 | Same, with batter and non-striker blanked on every rebuilt row ("masked") | 1.2667 | 0.4353 | worse than unmasked: the shortcut does not hurt genuine rows, so keep the rows unmasked |
| 42 | 2025 fold 0, rebuilt 2026 balls weighted 3x | 1.2681 | 0.4398 | log loss worse than weight 1 (1.2656); F1 gap is noise. Keep weight 1 |
| 43 | One-vs-rest LightGBM (7 binary models), fold 0 | 1.2692 | 0.4370 | 3-seed LightGBM on fold 0: 1.2674 / 0.4378 |
| 44 | DART LightGBM, fold 0 | 1.2733 | 0.4346 | worse |
| 45 | Fold-0 stacks and geometric blends of 3-seed LightGBM, RealMLP, one-vs-rest, DART | 1.2666–1.2715 | 0.4319–0.4378 | none beats 3-seed LightGBM alone on fold 0 (0.4378). The logistic stack is worse within one fold, so the 4-fold +0.0013 is partly fold calibration |
| 46 | Test-sampling check: test is ~one ball per innings (innings 50/50 vs 54/46 in train; more over-16 and late-wicket rows) | – | – | – |
| 47 | Class weights tuned on 2025 rows reweighted to the test's innings x over x wickets mix | – | 0.4432 vs 0.4431 | no gain from re-tuning; test-like rows score ~0.003 higher, which explains part of the public > CV offset |
| 48 | TabM fold 0 blended with 3-seed LightGBM (60/30 + 10% RealMLP, geometric) | 1.2658 | 0.4374 | log loss improves 0.0016 over LightGBM (1.2674); F1 on one fold is noise. Waiting for 4 folds |
| 49 | Problem-statement check: test has players unseen in 2022–25 (batter 10.5%, bowler 11.5%), but every one appears in the rebuilt 2026 balls, so encodings cover them | – | – | – |
| 50 | Situational player matchups (batter/bowler x innings, pitch, over, wickets band, venue) boosted on top of 3-seed LightGBM, 2025-only encodings | 1.2623 → 1.2616 | 0.4403 → 0.4410 | first player-side gain; now added as the SITU block and run on 4 folds |
| 51 | Per-class diagnosis of 3-seed LightGBM (4 folds) | – | – | F1: dot 0.61, single 0.53, six 0.52, four 0.44, wicket 0.43, extra 0.33, **double 0.23**. Doubles are mostly lost to singles (35% of actual doubles predicted single); wickets to dots (29%). AUC is 0.77–0.88 for every class, so the weak F1 of doubles and extras is low base rate, not lack of signal |
| 52 | LightGBM + SITU situational matchup encodings (full history), 4 folds | 1.2644 | 0.4388 | worse than base (1.2632 / 0.4397): 64 extra noisy encodings overfit. The gain in experiment 50 only came from correcting the final model's residuals. Dropped |
| 53 | TabM (pytabkit TabM_D, Colab T4) blended geometrically with 3-seed LightGBM, 3 folds (48,433 rows) | gbm 1.2600 → 0.5/0.5 blend 1.2587 (0.7/0.3: 1.2585) | gbm 0.4405, tabm alone 0.4396, 0.5/0.5 blend **0.4415** | first model that adds to LightGBM on log loss and F1 together; fold 3 pending |
| 54 | TabM + 3-seed LightGBM geometric blend, all 4 folds (64,328 rows) | gbm 1.2623, tabm 1.2651, 0.7/0.3 1.2608, 0.5/0.5 1.2610 | gbm 0.4403, tabm 0.4384, 0.6/0.4 0.4413, **0.5/0.5 0.4416** | confirmed on 4 folds: +0.0013 F1. Adding RealMLP does not help. Chosen as final blend |
| 55 | Pattern hunt: batter/bowler age and years since debut vs out-of-fold residuals | – | – | all effects under 1 point, max t 2.8 over 60+ cells: noise |
| 56 | Pattern hunt: after-the-ball leaks (this_over length vs delivery, wides vs delivery−ball, balls_remaining, bowler_balls mod 6, prev_ball vs last token) | – | – | every check is exact in train and test: no leak |
| 57 | Test class mix: EM prior estimation says 1.2% extras, but on 2025 EM overshoots badly. Black-box shift estimation (validated on test-like 2025 samples, extras error sd 0.2 points) says extras 4.5%, dots ~38% | – | – | no missing-extras effect. Re-tuning class weights for 33–38% dots loses 0.0014–0.0018 F1, so a dot shift is not the gap either |
| 58 | LightGBM lr 0.015, 1,200 rounds (1 seed), 4 folds | 1.2626 | 0.4389 | 1 seed at lr 0.03: 1.2632 / 0.4397. Tiny log-loss gain, F1 within noise: not worth a 2x slower final model |
| 59 | Analyst residual scan: 3-seed LightGBM out-of-fold errors against 40 single signals and 20 interactions (venue, weather, field, pitch, styles, hands, ages, rates, chase pressure) | – | – | strongest: extras after an extra in the same over (25% vs 3.3% normally, every season). The model predicts 21.9% there, so it already holds ~90% of it. The rest are small 2025 calibration offsets (z < 6.5) |
| 60 | Over-streak correction (wides so far, prev wide, wides in last 2, balls since wide, wickets/boundaries/dots this over) boosted on top of LightGBM | 1.2623 → 1.2622 | 0.4403 → 0.4405 | stops after 3–20 trees: no usable signal left |
| 61 | Friend's submission_4_final.csv (6-model blend, cvsim validation, label-free class weights) | – | cvsim 0.4386 | valid file; agrees 95.8% with our LightGBM + TabM blend, 91.2% with sub7_v2_masked |
| 62 | CatBoost on the LightGBM feature table (600 trees, lr 0.15, depth 6), fold 0 | 1.2759 (LightGBM 1.2683) | – | blended with 3-seed LightGBM: best log loss 1.2671 vs 1.2674 at weight 0.2, F1 within noise. Stopped after fold 0 (15 min a fold for no gain) |
| 63 | Extra-trees LightGBM (extra_trees, 31 leaves, feature fraction 0.5), 4 folds | 1.2633 | 0.4379 | blended 0.7/0.3 with 3-seed LightGBM: 1.2616 / 0.4392 (gbm alone 1.2623 / 0.4403). Log loss gain 0.0007, F1 not better. Adding XGBoost: 1.2615 / 0.4390 |
| 64 | Multinomial logistic regression on the scaled feature table (one-hot categories, C 0.5), 4 folds, 9 s a fold | 1.2669 | 0.4390 | nearly ties LightGBM alone. Blended 0.7/0.3 with 3-seed LightGBM: **1.2604** / 0.4400, the largest log-loss gain of any addition |
| 65 | Blend search (Powell on log loss, honest F1), 4 TabM folds: gbm / linear / extra-trees / TabM seed 0 | best 1.2600 (gbm .44, linear .24, extra .14, tabm .18) | that blend 0.4400; gbm .63 + tabm .37: **0.4410**; gbm alone 0.4403 | linear and extra-trees lower log loss but not F1. TabM is the only addition that raises F1 |
| 66 | pytabkit MLP_PLR_D on the Mac GPU | – | – | no fold finished after 15 min, stopped (too slow for the deadline) |
| 67 | Final LightGBM trained without the rebuilt 2026 balls (`NO26=1`; they still feed the player features). Idea from the teammate's report: a rebuilt ball with a known batter is never a wicket, which biases every 2026-trained model | – | – | mean test wicket probability 8.1% → 9.3% (test-like sampling of 2025 has 9.2–10.2%). Written as candidate_gbm_no26.csv |
| 68 | Label-free class weights (maximise the model's own expected macro-F1 on the scored rows' probabilities), honest half-splits of 2025 | – | 0.4406 vs 0.4402 label-tuned | small gain on 2025 (sd 0.0013); should help more on 2026, whose class mix differs. Used for the corrected final |
| 69 | Captain-view signal (teammate's idea, own version): per batter / bowler / non-striker average of context-adjusted fielders_out and field-plan shares over all train, test and rebuilt balls (no labels), boosted on top of 3-seed LightGBM | 1.2623 → 1.2622 | 0.4403 → 0.4396 | signal is real (batter's adjusted fielders_out vs six rate: r = 0.82) but our label-based batter encodings already hold it; stops after 1–6 trees |
| 70 | TabM seed 1, 4 folds | 1.2718 / 1.2667 / 1.2640 / 1.2854 | – | clearly weaker than seed 0 on folds 2–3; not used |
| 71 | **Corrected final**: 6-seed LightGBM + TabM, both trained without rebuilt 2026 balls, geometric 50/50, label-free class weights (`final_no26.py` on Colab) | – | – | mean wicket probability 9.2%; predicted shares dot 31.2, single 24.1, four 11.6, six 11.0, wicket 9.5, double 7.7, extra 5.0 |
| 72 | Teammate file FINAL_sub9_lgb5_xgb4.csv | – | – | valid; 96.7% agreement with sub7_v2_masked (public 0.4517), so the same pipeline with LightGBM ×5 + XGBoost ×4; 9.5% wickets |
| 73 | Mitra-v2 (autogluon/mitra-classifier-2, Apache-2.0), no fine-tuning, 8,192-row stratified context, top 64 features by LightGBM gain, Colab T4, fold 0 | running | – | – |
| 74 | Majority vote of 3 models (labels only) on 2025, honest half-splits | – | best single 0.4404 → vote of gbm/linear/RealMLP **0.4418**; vote of 5: 0.4412 | voting diverse models adds ~+0.0014 |
| 75 | Vote of teammate v3_final + our corrected final_no26 + teammate sub9 (ties go to v3) → `vote_v3_no26_sub9.csv` | – | – | changes 3.1% of v3's labels; wicket 9.6%. Alternative with sub4: `vote_v3_no26_sub4.csv` (4.4% changed) |
| 76 | Blend of our LightGBM with teammate's FINAL_sub9 probabilities, weight chosen on 2025 out-of-fold rows scored test-like (honest half-splits) | – | ours alone 0.4466, theirs 0.4476, **50/50 0.4480** | gain over theirs is within noise (both LightGBM-based). Test: 6-seed corrected LightGBM + sub9, label-free weights → candidate_blend_ours_sub9.csv |
| 77 | Three-way blend: corrected LightGBM 0.25 + corrected TabM 0.25 + teammate sub9 0.5 (weights from the 50/50 results of #53 and #76), label-free weights → candidate_blend3_tabm.csv | – | – | wicket 9.8%; agrees 95.5% with the vote file, 92.5% with v3_final |
| 78 | LightGBM trained with test-like weights (teammate's recipe) vs unweighted, 4 folds, 1 seed, scored test-like | 1.2485 vs **1.2477** (test-like) | 0.4474 vs **0.4489** (label-free) | weighting does not help our pipeline; dropped |
| 79 | Teammate v4 probabilities (public 0.4559) + our corrected TabM: 0.7/0.3 → candidate_v4_tabm30.csv; v4 0.6 + TabM 0.2 + sub9 0.2 → candidate_v4_tabm20_sub9_20.csv | – | – | both agree 96.4% with v4; no out-of-fold check possible for v4 |
| 80 | TabM share on top of teammate's captain-feature LightGBM (sub9 out-of-fold file), 2025 scored test-like, 8 honest half-splits, label-free weights | LGB 1.2450 → .7/.3 **1.2434** | LGB 0.4472; TabM 0.4480; .8/.2 0.4486; .7/.3 0.4490; .6/.4 0.4498; **.5/.5 0.4501** | TabM adds about +0.003 F1 on a stronger LightGBM too |
| 81 | v4 probabilities 0.65 + corrected TabM 0.35 (seeds 0–1 averaged) → candidate_v4_tabm35_2seeds.csv | – | – | agrees 96.3% with v4; wicket 9.6% |
| 82 | Mix check on teammate LightGBM + TabM + RealMLP, 2025 test-like, 10 new honest half-splits (seed 7), label-free weights | – | LGB 0.4474; .65/.35 TabM 0.4498; **.5/.5 TabM 0.4508**; .4/.3/.3 with RealMLP 0.4514 (±0.0009) | TabM 50/50 confirmed; RealMLP adds +0.0006, within one standard error |
| 83 | v4 probabilities 0.5 + TabM 0.5 (seeds 0–1) → candidate_v4_tabm50_2seeds.csv | – | – | recommended final upload; agrees 95.1% with v4 |
| 84 | Temperature calibration of the LightGBM + TabM 50/50 blend before label-free weights (x0.85–1.2), 2025 test-like | x1.00 best: 1.2438 | x1.00 **0.4508**; x0.95 0.4502; x1.05 0.4502; x0.85 0.4499 | the blend is already calibrated; no change |
| 85 | TabM seed 3 (new Colab account; best epoch 18, val −1.7200, normal like seeds 0–1). Final: v4 0.5 + TabM 0.5 averaged over seeds 0, 1, 3 (seed 2 left out: ran to epoch 146, overconfident) → candidate_v4_tabm50_3seeds.csv | – | – | **final upload**; agrees 99.2% with the 2-seed file, 95.2% with v4 |
| 86 | Logistic stacking (C=0.1, test-like weights) of teammate LightGBM + TabM (+ RealMLP) log-probs, fitted on half the 2025 matches, scored on the other half | – | fixed 50/50 **0.4508**; stack 2 models 0.4493; stack 3 models 0.4500 | stacking loses; fixed 50/50 stays final |
| 87 | Confidence-gated blend: per-ball TabM share = sigmoid(k × (entropy of LightGBM − entropy of TabM)), 2025 test-like, 10 half-splits | – | fixed 50/50 **0.4508**; k=2 0.4500; k=5 0.4504; k=10 0.4504 | gating does not help; fixed 50/50 stays final |
| 88 | Per-class TabM shares (learned by log loss on half the 2025 matches, scored on the other half) | – | fixed 50/50 **0.4508**; per-class 0.4504 | learned shares: TabM strong on doubles (0.74) and fours (0.56), weak on wickets (0.20); no F1 gain, fixed 50/50 stays final |
| 89 | Class weights for the 50/50 blend: label-free vs tuned on labelled 2025 halves vs their average | – | **label-free 0.4508**; label-tuned 0.4492; average 0.4503 | label-free stays final |
| 90 | Bootstrap-averaged label-free class weights (8 resamples) vs single tuning, 50/50 blend, 6 half-splits | – | **single 0.4509**; bootstrap 0.4504 | single tuning stays final |
| 91 | Power-mean blending (r = −0.5, 0, 0.5, 1) and shrinkage toward the class mix (0.05, 0.10), alone and combined, 6 half-splits | – | **geometric, no shrink 0.4509**; others 0.4502–0.4508 | final file's method stays best |
| 92 | Frank-Wolfe macro-F1 decoding (Narasimhan et al. 2015; full confusion-matrix gradient, warm-started from label-free weights) on the 50/50 blend, 2025 test-like | – | split set A: 0.4508 → **0.4512**; fresh split set B: **+0.0014, wins 10 of 10** | adopted. Test file: candidate_v4_tabm50_3seeds_fw.csv (agrees 95.8% with the non-FW file) |
| 93 | Expected-F1 local search (Ye et al. 2012) starting from Frank-Wolfe labels, 6 paired splits | – | changes 0.0% of labels; gain +0.0000 | Frank-Wolfe already sits at a local optimum of expected macro-F1; FW file stays final |
| 94 | Per-phase (innings × over) class-bias calibration, half strength, before Frank-Wolfe, 8 paired splits | – | −0.0004 on average, wins 1 of 8 | the blend is already calibrated by phase; FW file stays final |
| 95 | Residual boosting: 50-tree LightGBM with init_score = blend log-probs on 15 raw state features, half-strength and full offsets, then Frank-Wolfe, 4 paired splits | – | none 0.4516; half 0.4515; full 0.4498 (wins 0 of 4) | the blend already captures the raw state; FW file stays final |
| 96 | Our 3-seed LightGBM as a third member (10–20%) next to teammate LightGBM + TabM, Frank-Wolfe decoding, 10 paired splits | – | 50/50 0.4512; +our GBM 0.4510–0.4511 (wins 4 of 10) | no gain. A repo-wide review of all experiments found nothing else credible; FW file is final |
