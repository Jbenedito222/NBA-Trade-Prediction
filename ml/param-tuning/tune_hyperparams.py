"""Hyperparameter search for the full XGBoost model (02-Full-XGBoost.ipynb, all features).

Every variant is scored with the same forward-chaining season CV the notebook uses (train on earlier
training seasons, validate on each of the last 5 training seasons). Variants are SELECTED on mean CV
PR-AUC only; the test seasons (2025, 2026) are never used to choose. Test metrics are still computed
and logged for every variant so the log is transparent, but they play no part in the ranking.

Each variant is appended to hyperparameter_tuning_log.csv as soon as it finishes. The first row is the
hyperparameter setting the notebooks used before tuning.

Search stages (time-budgeted):
  0  baseline      the pre-tuning setting
  1  one-at-a-time  vary one hyperparameter at a time around the baseline
  2  random         random search over the whole space
  3  local          perturb the best settings found so far
  4  seed-check     re-run the top settings with 4 more random seeds; the final pick is the best
                    mean CV PR-AUC over 5 seeds, so a lucky subsample draw can't win

Run from anywhere:  python ml/param-tuning/tune_hyperparams.py --minutes 20
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss

HERE = Path(__file__).resolve().parent              # ml/param-tuning/
sys.path.insert(0, str(HERE.parent))                # trade_model.py lives in ml/
import trade_model as tm  # noqa: E402
LOG = HERE / 'hyperparameter_tuning_log.csv'

TRAIN_SEASONS = list(range(2016, 2025))
TEST_SEASONS = [2025, 2026]
CV_VAL_SEASONS = 5
RANDOM_STATE = 108
SEED_CHECK_SEEDS = [1, 2, 3, 4]

# same features as FEATURE_GROUPS in 02-Full-XGBoost.ipynb
FEATURES = [
    'rs_ppg', 'rs_rpg', 'rs_apg', 'rs_bpg', 'rs_spg', 'rs_ts_pct', 'rs_gp', 'rs_mpg', 'rs_bpm',
    'po_ppg', 'po_rpg', 'po_apg', 'po_bpg', 'po_spg', 'po_ts_pct', 'po_mpg', 'po_bpm',
    'age', 'years_in_nba',
    'avg_ppg_last_3', 'avg_rpg_last_3', 'avg_apg_last_3', 'avg_bpm_last_3', 'avg_mpg_last_3', 'avg_gp_last_3',
    'win_pct', 'conference_seed', 'made_playoffs', 'furthest_playoff_round',
    'playoff_appearances_last_5', 'avg_playoff_round_last_5',
    'salary_pct_of_cap', 'years_remaining', 'min_salary_contract', 'min_salary_over_cap', 'is_two_way',
    'payroll_pct_of_cap', 'over_cap', 'over_tax', 'over_first_apron',
    'dollars_vs_cap_pct_cap', 'dollars_vs_tax_pct_cap', 'dollars_vs_first_apron_pct_cap',
]

BASELINE = {
    'n_estimators': 300, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 5,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'gamma': 0.0, 'reg_lambda': 1.0, 'reg_alpha': 0.0,
    'scale_pos_weight': 1.0,
}
PARAMS = list(BASELINE)

# values tried in the one-at-a-time sweep
SWEEP = {
    'n_estimators': [100, 200, 400, 600, 800, 1200],
    'learning_rate': [0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
    'max_depth': [1, 2, 4, 5, 6, 8],
    'min_child_weight': [1, 2, 3, 10, 20, 40],
    'subsample': [0.5, 0.6, 0.7, 0.9, 1.0],
    'colsample_bytree': [0.3, 0.4, 0.5, 0.6, 0.7, 0.9, 1.0],
    'gamma': [0.1, 0.5, 1.0, 2.0, 5.0],
    'reg_lambda': [0.0, 0.5, 2.0, 5.0, 10.0, 30.0],
    'reg_alpha': [0.1, 0.5, 1.0, 5.0],
    'scale_pos_weight': [2.0, 4.0, 7.0],
}


def sample_random(rng):
    return {
        'n_estimators': int(rng.choice([100, 200, 300, 400, 500, 700, 1000, 1500])),
        'learning_rate': float(np.round(10 ** rng.uniform(np.log10(0.005), np.log10(0.2)), 4)),
        'max_depth': int(rng.integers(1, 9)),
        'min_child_weight': float(rng.choice([1, 2, 3, 5, 8, 10, 15, 20, 30, 50])),
        'subsample': float(np.round(rng.uniform(0.5, 1.0), 2)),
        'colsample_bytree': float(np.round(rng.uniform(0.3, 1.0), 2)),
        'gamma': float(rng.choice([0.0, 0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0])),
        'reg_lambda': float(np.round(10 ** rng.uniform(-1, 1.5), 3)),
        'reg_alpha': float(rng.choice([0.0, 0.0, 0.01, 0.1, 0.5, 1.0, 5.0])),
        'scale_pos_weight': float(rng.choice([1.0, 1.0, 1.0, 2.0, 4.0])),
    }


def perturb(hp, rng):
    """Change 1-3 hyperparameters of `hp` by a small step."""
    hp = dict(hp)
    for name in rng.choice(PARAMS, size=int(rng.integers(1, 4)), replace=False):
        v = hp[name]
        if name == 'n_estimators':
            hp[name] = int(max(50, round(v * rng.choice([0.67, 0.8, 1.25, 1.5]))))
        elif name == 'max_depth':
            hp[name] = int(np.clip(v + rng.choice([-1, 1]), 1, 10))
        elif name == 'learning_rate':
            hp[name] = float(np.round(np.clip(v * rng.choice([0.67, 0.8, 1.25, 1.5]), 0.002, 0.3), 4))
        elif name in ('subsample', 'colsample_bytree'):
            hp[name] = float(np.round(np.clip(v + rng.choice([-0.1, -0.05, 0.05, 0.1]), 0.2, 1.0), 2))
        elif name == 'min_child_weight':
            hp[name] = float(max(0.5, np.round(v * rng.choice([0.5, 0.75, 1.5, 2.0]), 1)))
        elif name in ('gamma', 'reg_alpha'):
            hp[name] = float(np.round(v * rng.choice([0.5, 2.0]), 3)) if v > 0 else float(rng.choice([0.0, 0.1, 0.5]))
        elif name == 'reg_lambda':
            hp[name] = float(np.round(max(0.0, v * rng.choice([0.5, 0.75, 1.5, 2.0])), 3)) if v > 0 else 0.5
        elif name == 'scale_pos_weight':
            hp[name] = float(rng.choice([1.0, 1.5, 2.0, 3.0]))
    return hp


def key(hp):
    return json.dumps({k: float(hp[k]) for k in PARAMS}, sort_keys=True)


class Tuner:
    def __init__(self):
        self.df = tm.load_model_table()
        self.train = self.df[self.df['season'].isin(TRAIN_SEASONS)]
        self.test = self.df[self.df['season'].isin(TEST_SEASONS)]
        self.results = []        # one dict per logged variant
        self.seen = set()
        self.n = 0
        self.new_log = not LOG.exists()

    def score(self, hp, seed):
        folds, oof = tm.season_cv(self.df, FEATURES, hp, TRAIN_SEASONS, CV_VAL_SEASONS, seed)
        model = tm.make_model(hp, seed).fit(self.train[FEATURES], self.train[tm.TARGET])
        p = model.predict_proba(self.test[FEATURES])[:, 1]
        y = self.test[tm.TARGET].to_numpy()
        k = int(round(0.10 * len(p)))
        return {
            'cv_pr_auc': folds['pr_auc'].mean(), 'cv_pr_auc_std': folds['pr_auc'].std(),
            'cv_pr_auc_lift': folds['pr_auc_lift'].mean(), 'cv_roc_auc': folds['roc_auc'].mean(),
            'cv_log_loss': log_loss(oof[tm.TARGET], oof['pred']), 'cv_brier': brier_score_loss(oof[tm.TARGET], oof['pred']),
            'test_pr_auc': average_precision_score(y, p), 'test_roc_auc': roc_auc_score(y, p),
            'test_log_loss': log_loss(y, p), 'test_brier': brier_score_loss(y, p),
            'test_precision_top10pct': y[np.argsort(-p)[:k]].mean(),
        }

    def run(self, hp, stage, note='', seeds=(RANDOM_STATE,)):
        if stage != 'seed-check':
            if key(hp) in self.seen:
                return None
            self.seen.add(key(hp))
        t0 = time.time()
        scores = pd.DataFrame([self.score(hp, s) for s in seeds]).mean().to_dict()
        self.n += 1
        row = {'run': self.n, 'stage': stage, 'note': note, 'seeds': len(seeds), **hp,
               **{k: round(v, 5) for k, v in scores.items()}, 'seconds': round(time.time() - t0, 1)}
        self.results.append(row)
        with open(LOG, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if self.new_log:
                w.writeheader()
                self.new_log = False
            w.writerow(row)
        best = max((r['cv_pr_auc'] for r in self.results if r['stage'] != 'seed-check'), default=float('nan'))
        print(f"#{self.n:4d} {stage:13s} cv_pr_auc={row['cv_pr_auc']:.4f} (best {best:.4f}) "
              f"test_pr_auc={row['test_pr_auc']:.4f}  {note}", flush=True)
        return row

    def top(self, n):
        rows = [r for r in self.results if r['stage'] != 'seed-check']
        return sorted(rows, key=lambda r: -r['cv_pr_auc'])[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=20)
    args = ap.parse_args()
    deadline = time.time() + args.minutes * 60
    seed_check_reserve = 0.15 * args.minutes * 60
    rng = np.random.default_rng(2026)
    t = Tuner()

    # 0: the setting the notebooks used before tuning
    t.run(BASELINE, 'baseline', 'pre-tuning notebook setting')

    # 1: one hyperparameter at a time
    for name, values in SWEEP.items():
        for v in values:
            t.run({**BASELINE, name: v}, 'one-at-a-time', f'{name}={v}')

    # combine the best value of each hyperparameter from the sweep
    sweep = [r for r in t.results if r['stage'] == 'one-at-a-time']
    combo = dict(BASELINE)
    base_score = t.results[0]['cv_pr_auc']
    for name in PARAMS:
        rows = [r for r in sweep if r['note'].startswith(name + '=')]
        best = max(rows, key=lambda r: r['cv_pr_auc'])
        if best['cv_pr_auc'] > base_score:
            combo[name] = best[name]
    t.run(combo, 'one-at-a-time', 'best value of each sweep combined')

    # 2 + 3: alternate random search and local perturbation of the current top settings
    i = 0
    while time.time() < deadline - seed_check_reserve:
        if i % 3 == 0:
            t.run(sample_random(rng), 'random')
        else:
            parents = t.top(5)
            parent = parents[int(rng.integers(len(parents)))]
            t.run(perturb({k: parent[k] for k in PARAMS}, rng), 'local', f"perturbed run #{parent['run']}")
        i += 1

    # 4: re-score the top settings with extra seeds and pick the best 5-seed average
    finalists = t.top(8)
    if not any(r['stage'] == 'baseline' for r in finalists):
        finalists.append(t.results[0])
    checked = []
    for r in finalists:
        if time.time() > deadline + 120:
            break
        hp = {k: r[k] for k in PARAMS}
        extra = t.run(hp, 'seed-check', f"run #{r['run']} with seeds {SEED_CHECK_SEEDS}", seeds=SEED_CHECK_SEEDS)
        mean5 = (r['cv_pr_auc'] + len(SEED_CHECK_SEEDS) * extra['cv_pr_auc']) / (1 + len(SEED_CHECK_SEEDS))
        checked.append({'run': r['run'], 'stage': r['stage'], 'cv_pr_auc_seed108': r['cv_pr_auc'],
                        'cv_pr_auc_5_seeds': mean5, 'test_pr_auc_seed108': r['test_pr_auc'], **hp})

    checked = pd.DataFrame(checked).sort_values('cv_pr_auc_5_seeds', ascending=False)
    print('\nfinalists (ranked by mean CV PR-AUC over 5 seeds):')
    print(checked.to_string(index=False))
    print('\nselected:', json.dumps({k: checked.iloc[0][k] for k in PARAMS}, default=float))


if __name__ == '__main__':
    main()
