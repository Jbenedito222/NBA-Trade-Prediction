# ml: Offseason Trade Models (XGBoost)

Trains and evaluates the XGBoost models for our research question (see `02-EDACheckpoint.ipynb`): for players under contract for the next season, can we predict who is traded in the offseason?

## Notebooks (run in this order)

| Notebook | What it does | Writes (`results/ml/`) |
|---|---|---|
| [01-Baseline-RegularSeason-XGBoost](01-Baseline-RegularSeason-XGBoost.ipynb) | Two baselines: chance (the trade rate) and XGBoost on the 9 regular-season player stats only | `baseline_rs_test_predictions.csv`, `baseline_rs_metrics.json` |
| [02-Full-XGBoost](02-Full-XGBoost.ipynb) | XGBoost on all three feature groups (player, team, contract/payroll), compared against both baselines, with SHAP | `full_test_predictions.csv`, `full_metrics.json`, `full_shap_importance.csv` |

`02` reads the baseline's predictions, so run `01` first. Both import [`trade_model.py`](trade_model.py), which loads and joins the tables from `data/02-processed/`, builds the trade label, and holds the cross-validation and metric helpers. That keeps the sample, split and evaluation identical between the two notebooks.

## Setup

- **Split by season:** train on 2015-16 to 2023-24, test on the 2024-25 and 2025-26 offseasons.
- **Main metric:** PR-AUC, because trades are rare (about 12.6% of test rows). Chance level equals the trade rate.
- **Tuning:** both notebooks use `HYPERPARAMS` from `trade_model.py`, so they always share the same values. They were chosen by [`tune_hyperparams.py`](param-tuning/tune_hyperparams.py), which scored 816 variants of the full model by forward-chaining cross-validation PR-AUC (training seasons only, never the test PR-AUC). Every variant is in [`hyperparameter_tuning_log.csv`](param-tuning/hyperparameter_tuning_log.csv); [`hyperparameter_tuning.md`](param-tuning/hyperparameter_tuning.md) summarizes the search and the choice. Rerun with `python ml/param-tuning/tune_hyperparams.py --minutes 20` (it appends to the log).
- **Features:** edit `FEATURES` (01) or `FEATURE_GROUPS` (02) in the setup cell.

## Requirements

On top of `Data-Cleaning/requirements.txt` (tested with Python 3.14):

```bash
pip install xgboost==3.4.1 scikit-learn==1.9.1 shap==0.54.1
```
