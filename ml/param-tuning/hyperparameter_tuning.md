# Hyperparameter tuning: full XGBoost model

Every variant tried is one row of [`hyperparameter_tuning_log.csv`](hyperparameter_tuning_log.csv) (816 rows, in the order they ran). Run #1 is the setting the notebooks used before tuning. The search is [`tune_hyperparams.py`](tune_hyperparams.py); the chosen setting is `HYPERPARAMS` in [`trade_model.py`](../trade_model.py), which both notebooks import.

## Method

- **Model:** the full model of [`02-Full-XGBoost.ipynb`](../02-Full-XGBoost.ipynb) (all 43 features: player, team, contract/payroll).
- **Selection metric:** mean PR-AUC of the forward-chaining cross-validation on the training seasons (train on all earlier training seasons, validate on each of 2020 to 2024). PR-AUC is the project's main metric because only about 12% of players are traded.
- **The test seasons (2025, 2026) were never used to choose.** Test metrics are logged for every row for transparency only. Choosing on them would make the reported test result optimistic.
- **Also logged:** CV standard deviation, ROC-AUC, log loss and Brier score of the out-of-fold predictions, and the same metrics on the test seasons.
- **Time budget:** about 20 minutes, about 1.5 seconds per variant (5 CV fits plus 1 test fit).

| stage | variants | what it does |
|---|---|---|
| baseline | 1 | the pre-tuning setting |
| one-at-a-time | 55 | change one hyperparameter from the baseline, then combine the best value of each |
| random | 258 | random settings drawn from the whole search space |
| local | 490 | change 1 to 3 hyperparameters of one of the current top-5 settings by a small step |
| seed-check | 12 | re-score finalists with 4 more random seeds (1, 2, 3, 4) |

## Result

The selected setting is **run #456**: the best 5-seed CV PR-AUC among settings with `scale_pos_weight = 1`.

| hyperparameter | pre-tuning | selected |
|---|---|---|
| n_estimators | 300 | 360 |
| learning_rate | 0.03 | 0.0112 |
| max_depth | 3 | 2 |
| min_child_weight | 5 | 3.8 |
| subsample | 0.8 | 0.8 |
| colsample_bytree | 0.8 | 0.6 |
| gamma | 0 | 0.2 |
| reg_lambda | 1 | 1.125 |
| reg_alpha | 0 | 0.012 |
| scale_pos_weight | 1 | 1 |

| metric | pre-tuning (run #1) | selected (run #456) |
|---|---|---|
| CV PR-AUC (5 seeds) | 0.2179 | 0.2454 |
| CV ROC-AUC (seeds 1-4) | 0.6601 | 0.6849 |
| CV log loss (seeds 1-4) | 0.3628 | 0.3547 |
| CV Brier (seeds 1-4) | 0.107 | 0.1043 |
| test PR-AUC (seed 108) | 0.2662 | 0.2948 |
| test ROC-AUC (seed 108) | 0.7263 | 0.7468 |
| test log loss (seed 108) | 0.3431 | 0.3448 |
| test precision in top 10% (seed 108) | 0.2899 | 0.2899 |

The CV PR-AUC of one setting moves by about 0.01 to 0.02 between random seeds, and the 5 CV folds differ by about 0.05 (standard deviation), so differences smaller than about 0.01 between settings are noise.

### Why not the top-scoring setting

The highest 5-seed CV PR-AUC was run #595 (0.249), with `scale_pos_weight = 3`. That is only 0.003 above the selected setting, well within seed noise. Weighting traded players 3x pushes every predicted probability up, though: its CV log loss is 0.431 and Brier score 0.130, against 0.355 and 0.104 for the selected setting, worse than even the pre-tuning model. The notebooks show predicted trade probabilities and report log loss and Brier, so we kept `scale_pos_weight = 1`. The decision threshold is picked on the CV predictions either way, so precision, recall and F1 barely depend on this choice.

## Finalists (seed check)

The 8 best single-seed settings, the pre-tuning setting, and the 3 best settings with `scale_pos_weight = 1`.

| run | max_depth | min_child_weight | colsample_bytree | gamma | reg_alpha | scale_pos_weight | CV PR-AUC (seed 108) | CV PR-AUC (5 seeds) | CV log loss (seeds 1-4) | CV Brier (seeds 1-4) |
|---|---|---|---|---|---|---|---|---|---|---|
| 595 | 2 | 5.7 | 0.6 | 0.05 | 0.012 | 3 | 0.2629 | 0.2488 | 0.4306 | 0.13 |
| 585 | 2 | 5.7 | 0.6 | 0.1 | 0.012 | 3 | 0.2629 | 0.2488 | 0.4306 | 0.13 |
| 557 | 2 | 5.7 | 0.6 | 0.2 | 0.012 | 3 | 0.2629 | 0.2487 | 0.4307 | 0.13 |
| 792 | 2 | 5.7 | 0.6 | 0.2 | 0.024 | 3 | 0.2632 | 0.248 | 0.4306 | 0.13 |
| 681 | 2 | 5.7 | 0.6 | 0.1 | 0.024 | 3 | 0.2632 | 0.248 | 0.4306 | 0.13 |
| 657 | 2 | 5.7 | 0.6 | 0.05 | 0.012 | 3 | 0.2625 | 0.2476 | 0.4304 | 0.13 |
| 633 | 2 | 3.8 | 0.6 | 0.4 | 0.025 | 3 | 0.2625 | 0.2475 | 0.4305 | 0.13 |
| 684 | 2 | 3.8 | 0.6 | 0.4 | 0.012 | 3 | 0.2626 | 0.2472 | 0.4306 | 0.13 |
| 456 | 2 | 3.8 | 0.6 | 0.2 | 0.012 | 1 | 0.255 | 0.2454 | 0.3547 | 0.1043 |
| 432 | 2 | 3.8 | 0.6 | 0.2 | 0.025 | 1 | 0.2551 | 0.2453 | 0.3542 | 0.1043 |
| 734 | 2 | 3.8 | 0.65 | 0.4 | 0.024 | 1 | 0.2575 | 0.2449 | 0.3548 | 0.1043 |
| 1 | 3 | 5 | 0.8 | 0 | 0 | 1 | 0.2217 | 0.2179 | 0.3628 | 0.107 |

## One hyperparameter at a time (from the pre-tuning setting)

Pre-tuning CV PR-AUC: 0.2217. Combining the best value of each row gave CV PR-AUC 0.2301 (run #56).

| parameter | pre-tuning value | values tried | best value | CV PR-AUC at best | worst value | CV PR-AUC at worst |
|---|---|---|---|---|---|---|
| n_estimators | 300 | 100, 200, 400, 600, 800, 1200 | 100 | 0.2337 | 1200 | 0.1931 |
| learning_rate | 0.03 | 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 | 0.005 | 0.2428 | 0.1 | 0.1971 |
| max_depth | 3 | 1, 2, 4, 5, 6, 8 | 1 | 0.2395 | 8 | 0.2051 |
| min_child_weight | 5 | 1, 2, 3, 10, 20, 40 | 10 | 0.2295 | 2 | 0.2193 |
| subsample | 0.8 | 0.5, 0.6, 0.7, 0.9, 1.0 | 0.5 | 0.2304 | 1.0 | 0.2112 |
| colsample_bytree | 0.8 | 0.3, 0.4, 0.5, 0.6, 0.7, 0.9, 1.0 | 0.5 | 0.2383 | 0.3 | 0.2139 |
| gamma | 0 | 0.1, 0.5, 1.0, 2.0, 5.0 | 5.0 | 0.236 | 2.0 | 0.2202 |
| reg_lambda | 1 | 0.0, 0.5, 2.0, 5.0, 10.0, 30.0 | 10.0 | 0.2359 | 0.5 | 0.2218 |
| reg_alpha | 0 | 0.1, 0.5, 1.0, 5.0 | 5.0 | 0.2308 | 0.1 | 0.2199 |
| scale_pos_weight | 1 | 2.0, 4.0, 7.0 | 7.0 | 0.2288 | 4.0 | 0.216 |

## What the search showed

By tree depth (all 804 single-seed variants):

| max_depth | variants | best_cv_pr_auc | median_cv_pr_auc |
|---|---|---|---|
| 1 | 90 | 0.2486 | 0.2345 |
| 2 | 352 | 0.2632 | 0.2508 |
| 3 | 153 | 0.2531 | 0.2353 |
| 4 | 74 | 0.2566 | 0.241 |
| 5 | 30 | 0.2514 | 0.2301 |
| 6 | 38 | 0.2479 | 0.2283 |
| 7 | 29 | 0.2488 | 0.2238 |
| 8 | 38 | 0.2421 | 0.2206 |

By `scale_pos_weight`:

| scale_pos_weight | variants | best_cv_pr_auc | median_cv_log_loss |
|---|---|---|---|
| 1 | 413 | 0.2575 | 0.358 |
| 1.5 | 24 | 0.2563 | 0.3655 |
| 2 | 118 | 0.2582 | 0.3836 |
| 3 | 191 | 0.2632 | 0.4299 |
| 4 | 56 | 0.2504 | 0.4445 |
| 7 | 2 | 0.2301 | 0.6106 |

- **Shallow trees win.** Depth 2 holds every top setting. Deeper trees fit the training seasons more closely but generalize worse to later seasons.
- **Slow learning with a moderate number of trees** (learning rate about 0.01, about 360 trees) beat the pre-tuning 0.03 x 300 trees, which was fitting too much.
- **Column subsampling around 0.6** helped: with 43 features, many of them correlated (e.g. points, minutes, and their 3-year averages), sampling fewer features per tree regularizes the model.
- `gamma`, `reg_lambda` and `reg_alpha` changed CV PR-AUC very little within the ranges tried.
- `scale_pos_weight` above 1 barely changed PR-AUC but made the probabilities worse (log loss rises with it).

## Top 15 variants by single-seed CV PR-AUC

| run | stage | n_estimators | learning_rate | max_depth | min_child_weight | subsample | colsample_bytree | gamma | reg_lambda | reg_alpha | scale_pos_weight | cv_pr_auc | cv_log_loss | test_pr_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 792 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.2 | 1.125 | 0.024 | 3 | 0.2632 | 0.4297 | 0.294 |
| 681 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.1 | 1.125 | 0.024 | 3 | 0.2632 | 0.4297 | 0.2939 |
| 585 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.1 | 1.125 | 0.012 | 3 | 0.2629 | 0.4297 | 0.2942 |
| 595 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.05 | 1.125 | 0.012 | 3 | 0.2629 | 0.4297 | 0.2942 |
| 557 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.2 | 1.125 | 0.012 | 3 | 0.2629 | 0.4297 | 0.2942 |
| 684 | local | 360 | 0.0112 | 2 | 3.8 | 0.8 | 0.6 | 0.4 | 1.125 | 0.012 | 3 | 0.2626 | 0.43 | 0.2951 |
| 633 | local | 360 | 0.0112 | 2 | 3.8 | 0.8 | 0.6 | 0.4 | 1.125 | 0.025 | 3 | 0.2625 | 0.4299 | 0.2946 |
| 657 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.05 | 0.562 | 0.012 | 3 | 0.2625 | 0.4296 | 0.2964 |
| 652 | local | 360 | 0.0112 | 2 | 3.8 | 0.8 | 0.6 | 0.1 | 1.125 | 0.025 | 3 | 0.2624 | 0.4299 | 0.2946 |
| 383 | local | 360 | 0.0112 | 2 | 3.8 | 0.8 | 0.6 | 0.2 | 1.125 | 0.025 | 3 | 0.2624 | 0.4299 | 0.2946 |
| 651 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.025 | 1.125 | 0.006 | 3 | 0.2623 | 0.4298 | 0.2943 |
| 644 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.1 | 1.125 | 0.006 | 3 | 0.2623 | 0.4298 | 0.2943 |
| 723 | local | 360 | 0.0112 | 2 | 3.8 | 0.8 | 0.6 | 0.4 | 1.125 | 0.006 | 3 | 0.262 | 0.43 | 0.2951 |
| 738 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.1 | 2.25 | 0.024 | 3 | 0.2614 | 0.4294 | 0.2936 |
| 692 | local | 360 | 0.0112 | 2 | 5.7 | 0.8 | 0.6 | 0.4 | 0.844 | 0.012 | 3 | 0.2607 | 0.4296 | 0.2962 |
