"""Shared helpers for the offseason-trade models in ml/.

Both notebooks (01 baseline, 02 full model) import this module, so they use the
same sample, the same trade label, the same train/test split and the same metrics.
The modeling itself (features, hyperparameters, training, SHAP) stays in the notebooks.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss, log_loss,
    precision_recall_curve, precision_score, recall_score, f1_score,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = REPO_ROOT / 'data' / '02-processed'
RESULTS = REPO_ROOT / 'results' / 'ml'
TARGET = 'traded'
KEYS = ['season', 'nba_player_id', 'player_name', 'team']

# True/False columns from the cleaned tables; converted to 1.0/0.0 (NaN stays NaN for XGBoost)
BOOL_COLS = ['is_two_way', 'min_salary_contract', 'min_salary_over_cap', 'over_cap', 'over_tax',
             'over_first_apron', 'over_second_apron', 'played_in_playoffs', 'made_playoffs']

# Chart style, shared with 02-EDACheckpoint: recessive grid/axes, text in ink colors,
# categorical hues in this fixed order (CVD-validated)
INK, INK_2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e3e2de', '#fcfcfb'
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'


def set_chart_style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.edgecolor': GRID, 'axes.labelcolor': INK_2, 'xtick.color': INK_2, 'ytick.color': INK_2,
        'axes.titlecolor': INK, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.labelsize': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
        'legend.frameon': False, 'legend.labelcolor': INK_2, 'font.size': 10, 'axes.axisbelow': True,
    })


# ---------------------------------------------------------------- data

def _to_float_bool(s):
    return s.map({True: 1.0, False: 0.0, 'True': 1.0, 'False': 0.0}).astype(float)


def load_model_table():
    """One row per player + season (+ team), with every feature and the `traded` label.

    Base: salary_features_combined.csv (only players under contract for the next season).
    Left-joins player_stats_combined.csv on season + nba_player_id and
    team_performance_combined.csv on season + team, as described in Data-Cleaning/README.md.

    Label: traded = 1 if the player appears in offseason_traded_players.csv for the offseason
    right after this season. That file names an offseason by the season's START year
    (offseason_after_season), so its season (END year) is offseason_after_season + 1.
    """
    salary = pd.read_csv(PROCESSED / 'salary_features_combined.csv')
    stats = pd.read_csv(PROCESSED / 'player_stats_combined.csv').drop(columns=['player_name', 'name_key'])
    team = pd.read_csv(PROCESSED / 'team_performance_combined.csv')
    trades = pd.read_csv(PROCESSED / 'offseason_traded_players.csv')

    # a player paid by two teams in one season would have two rows; keep his main (largest-salary) row
    salary = (salary.sort_values('cap_salary', ascending=False)
                    .drop_duplicates(['season', 'nba_player_id']))

    df = (salary.merge(stats, on=['season', 'nba_player_id'], how='left', validate='one_to_one')
                .merge(team, on=['season', 'team'], how='left', validate='many_to_one'))

    labels = (trades[['offseason_after_season', 'player_id']].drop_duplicates()
              .assign(season=lambda d: d['offseason_after_season'] + 1, **{TARGET: 1})
              .rename(columns={'player_id': 'nba_player_id'})
              [['season', 'nba_player_id', TARGET]])
    df = df.merge(labels, on=['season', 'nba_player_id'], how='left', validate='one_to_one')
    df[TARGET] = df[TARGET].fillna(0).astype(int)

    for col in BOOL_COLS:
        df[col] = _to_float_bool(df[col])

    return df.sort_values(['season', 'nba_player_id']).reset_index(drop=True)


def split_summary(df, train_seasons, test_seasons):
    """Rows, trades and trade rate per season, marked train or test."""
    out = (df.groupby('season')[TARGET].agg(rows='size', trades='sum', trade_rate='mean')
             .assign(split=lambda d: np.where(d.index.isin(test_seasons), 'test',
                                              np.where(d.index.isin(train_seasons), 'train', 'unused'))))
    out['trade_rate'] = out['trade_rate'].round(3)
    return out


# ---------------------------------------------------------------- model

# XGBoost settings shared by both notebooks, so the baseline and the full model are compared fairly.
# Chosen by param-tuning/tune_hyperparams.py (log: param-tuning/hyperparameter_tuning_log.csv, summary: param-tuning/hyperparameter_tuning.md):
# 816 variants of the full model, ranked on mean forward-chaining CV PR-AUC over the training seasons
# only (never the test seasons). This is run #456: the best 5-seed CV PR-AUC among settings with
# scale_pos_weight = 1 (0.245 vs 0.218 for the pre-tuning setting).
HYPERPARAMS = {
    'n_estimators': 360,        # boosting rounds (trees)
    'learning_rate': 0.0112,    # shrinkage per tree; lower = needs more trees
    'max_depth': 2,             # depth of each tree; deeper = more feature interactions, more overfitting
    'min_child_weight': 3.8,    # min (hessian-weighted) rows in a leaf; higher = more conservative
    'subsample': 0.8,           # share of rows sampled per tree
    'colsample_bytree': 0.6,    # share of features sampled per tree
    'gamma': 0.2,               # min loss reduction needed to split
    'reg_lambda': 1.125,        # L2 regularization on leaf weights
    'reg_alpha': 0.012,         # L1 regularization on leaf weights
    'scale_pos_weight': 1.0,    # weight on traded rows. 3.0 scored about the same CV PR-AUC (0.249 vs 0.245,
                                # within seed noise) but inflated predicted probabilities (CV log loss 0.431 vs 0.355)
}

# The setting used before tuning (run #1 in the tuning log), kept for reference
PRE_TUNING_HYPERPARAMS = {
    'n_estimators': 300, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 5,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'gamma': 0.0, 'reg_lambda': 1.0, 'reg_alpha': 0.0,
    'scale_pos_weight': 1.0,
}


def make_model(hyperparams, random_state):
    """An XGBClassifier for a binary label. Everything tunable comes from `hyperparams`."""
    return xgb.XGBClassifier(objective='binary:logistic', eval_metric='aucpr', tree_method='hist',
                             random_state=random_state, n_jobs=-1, **hyperparams)


def season_cv(df, features, hyperparams, train_seasons, n_val_seasons, random_state):
    """Forward-chaining cross-validation inside the training seasons.

    For each of the last `n_val_seasons` training seasons, train on every earlier training
    season and predict that season. This copies the real setup (past seasons predict a later
    one) and never touches the test seasons, so it is the place to tune hyperparameters.

    Returns (per-fold table, out-of-fold predictions for the validation seasons).
    """
    train_seasons = sorted(train_seasons)
    folds, oof = [], []
    for val_season in train_seasons[-n_val_seasons:]:
        fit = df[df['season'].isin([s for s in train_seasons if s < val_season])]
        val = df[df['season'] == val_season]
        model = make_model(hyperparams, random_state).fit(fit[features], fit[TARGET])
        p = model.predict_proba(val[features])[:, 1]
        folds.append({'val_season': val_season, 'train_rows': len(fit), 'val_rows': len(val),
                      'val_trades': int(val[TARGET].sum()), 'chance_pr_auc': val[TARGET].mean(),
                      'pr_auc': average_precision_score(val[TARGET], p),
                      'roc_auc': roc_auc_score(val[TARGET], p)})
        oof.append(val[['season', 'nba_player_id', TARGET]].assign(pred=p))
    folds = pd.DataFrame(folds).set_index('val_season')
    folds['pr_auc_lift'] = folds['pr_auc'] / folds['chance_pr_auc']
    return folds, pd.concat(oof, ignore_index=True)


# ---------------------------------------------------------------- metrics

def best_f1_threshold(y, p):
    """The probability cutoff that maximizes F1. Choose it on validation predictions, never on test."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y, p, threshold, top_frac=0.10):
    """Threshold-free metrics (PR-AUC first) plus metrics at a decision threshold."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    k = max(1, int(round(top_frac * len(p))))
    top_k = np.argsort(-p)[:k]
    chance = y.mean()
    return {
        'PR-AUC': average_precision_score(y, p),
        'chance PR-AUC (trade rate)': chance,
        'PR-AUC lift over chance': average_precision_score(y, p) / chance,
        'ROC-AUC': roc_auc_score(y, p),
        'Brier score': brier_score_loss(y, p),
        'log loss': log_loss(y, p),
        f'precision in top {top_frac:.0%}': y[top_k].mean(),
        'threshold': threshold,
        'flagged as traded': int(pred.sum()),
        'precision': precision_score(y, pred, zero_division=0),
        'recall': recall_score(y, pred, zero_division=0),
        'F1': f1_score(y, pred, zero_division=0),
    }


def bootstrap_ci(y, p, metric=average_precision_score, n_boot=2000, level=0.95, random_state=0):
    """Percentile bootstrap confidence interval for a metric over resampled test rows."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(random_state)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():      # a resample with one class has no PR-AUC
            continue
        stats.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(stats, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, p_a, p_b, metric=average_precision_score, n_boot=2000, random_state=0):
    """Bootstrap of metric(p_a) - metric(p_b) on the same resampled rows.

    Returns (observed difference, 95% CI low, 95% CI high, share of resamples where the difference <= 0).
    """
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    rng = np.random.default_rng(random_state)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(metric(y[idx], p_a[idx]) - metric(y[idx], p_b[idx]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(metric(y, p_a) - metric(y, p_b)), float(lo), float(hi), float((diffs <= 0).mean())


def per_season_pr_auc(df_pred, pred_col='pred'):
    """PR-AUC and chance level for each test season separately."""
    rows = []
    for season, g in df_pred.groupby('season'):
        rows.append({'season': season, 'rows': len(g), 'trades': int(g[TARGET].sum()),
                     'chance_pr_auc': g[TARGET].mean(),
                     'pr_auc': average_precision_score(g[TARGET], g[pred_col])})
    return pd.DataFrame(rows).set_index('season').round(3)


def offseason_label(season):
    """season 2025 (= 2024-25) -> 'summer 2025 offseason (after 2024-25)'."""
    return f'summer {season} offseason (after {season - 1}-{str(season)[2:]})'


def top_x_traded(df_pred, top_x, pred_col='pred'):
    """For each offseason, rank its players by predicted trade probability and count how many
    of the top x were actually traded. Ties are broken by nba_player_id so the result is reproducible."""
    rows = []
    for season, g in df_pred.groupby('season'):
        ranked = g.sort_values([pred_col, 'nba_player_id'], ascending=[False, True])
        for x in top_x:
            top = ranked.head(x)
            rows.append({'season': season, 'top x': x, 'traded in top x': int(top[TARGET].sum()),
                         'share traded': top[TARGET].mean(), 'offseason trade rate': g[TARGET].mean()})
    out = pd.DataFrame(rows)
    out['lift over trade rate'] = out['share traded'] / out['offseason trade rate']
    return out.set_index(['season', 'top x'])


def describe_top_x(table):
    """One sentence per row of top_x_traded()."""
    for (season, x), r in table.iterrows():
        print(f"Out of the top {x} players ranked by trade probability, {r['share traded']:.0%} "
              f"({int(r['traded in top x'])} of {x}) were actually traded that offseason "
              f"[{offseason_label(season)}; trade rate {r['offseason trade rate']:.1%}].")


def load_player_trades():
    """Every trade a player was part of, in-season and offseason (seasons 2016-2026), built by
    Data-Cleaning/Offseason-Trade-Labels.ipynb. Unlike the model sample, it includes players who later left the
    sample (e.g. free agents who signed elsewhere)."""
    return pd.read_csv(PROCESSED / 'player_trades.csv', parse_dates=['trade_date'])


def later_trades(df_pred, season, trades=None):
    """The players of one offseason (the one after `season`), with their first trade AFTER it, if any.

    'After' = any trade in a later season, in either phase: the next season's in-season trades (up to the
    deadline) and every later offseason. Adds later_trade_date (NaT = never traded later in the data),
    later_phase, later_season, later_from_team and later_to_team.
    """
    trades = load_player_trades() if trades is None else trades
    later = (trades[trades['season'] > season].sort_values(['trade_date', 'transaction_id'])
             .drop_duplicates('nba_player_id')
             .set_index('nba_player_id')[['trade_date', 'phase', 'season', 'from_team', 'to_team']]
             .add_prefix('later_'))
    return df_pred[df_pred['season'] == season].join(later, on='nba_player_id')


def describe_later_window(season, trades=None):
    """Plain-language list of the later periods covered by later_trades() for one offseason."""
    trades = load_player_trades() if trades is None else trades
    t = trades[trades['season'] > season]
    parts = []
    for s in sorted(t['season'].unique()):
        if (t.loc[t['season'].eq(s), 'phase'] == 'in_season').any():
            parts.append(f'the {s - 1}-{str(s)[2:]} season')
        if (t.loc[t['season'].eq(s), 'phase'] == 'offseason').any():
            parts.append(f'summer {s}')
    return ', '.join(parts) or 'none'


def top_x_traded_now_or_later(df_pred, top_x, season, pred_col='pred', trades=None):
    """For one offseason: of the top x players by predicted probability, how many were traded that offseason,
    and how many that offseason OR at any point after it (in-season or offseason). The 'all players' columns are
    the same shares for everyone that offseason, the rate random picks would reach."""
    g = later_trades(df_pred, season, trades)
    now, later = g[TARGET].eq(1), g['later_trade_date'].notna()
    g = g.assign(now=now, now_or_later=now | later)
    ranked = g.sort_values([pred_col, 'nba_player_id'], ascending=[False, True])
    rows = []
    for x in top_x:
        top = ranked.head(x)
        rows.append({'top x': x,
                     'traded that offseason': int(top['now'].sum()), 'share traded that offseason': top['now'].mean(),
                     'traded now or later': int(top['now_or_later'].sum()), 'share traded now or later': top['now_or_later'].mean(),
                     'all players: that offseason': g['now'].mean(), 'all players: now or later': g['now_or_later'].mean()})
    return pd.DataFrame(rows).set_index('top x')


def describe_top_x_now_or_later(table, season, trades=None):
    """One sentence per row of top_x_traded_now_or_later()."""
    window = describe_later_window(season, trades)
    for x, r in table.iterrows():
        print(f"Out of the top {x} players ranked by trade probability, {r['share traded that offseason']:.0%} "
              f"({int(r['traded that offseason'])} of {x}) were actually traded that offseason, and "
              f"{r['share traded now or later']:.0%} ({int(r['traded now or later'])} of {x}) were traded that offseason "
              f"or later [{offseason_label(season)}; later trades checked: {window}; all players: "
              f"{r['all players: that offseason']:.1%} that offseason, {r['all players: now or later']:.1%} now or later].")


# ---------------------------------------------------------------- plots

def plot_pr_curves(y, preds, ax=None, colors=(BLUE, ORANGE, AQUA, YELLOW)):
    """Precision-recall curves for {name: predicted probabilities}, with the chance line."""
    ax = ax or plt.gca()
    for (name, p), color in zip(preds.items(), colors):
        precision, recall, _ = precision_recall_curve(y, p)
        ax.step(recall, precision, where='post', color=color, lw=2,
                label=f'{name} (PR-AUC {average_precision_score(y, p):.3f})')
    chance = np.mean(y)
    ax.axhline(chance, color=INK_2, lw=1.2, ls='--', label=f'chance: trade rate ({chance:.3f})')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('recall (share of actual trades found)')
    ax.set_ylabel('precision (share of flagged players actually traded)')
    ax.legend(loc='upper right')
    return ax


def plot_confusion(y, p, threshold, ax=None, title=None):
    """2x2 confusion matrix at a decision threshold, with counts in each cell."""
    ax = ax or plt.gca()
    y, pred = np.asarray(y), (np.asarray(p) >= threshold).astype(int)
    cm = np.array([[((y == 0) & (pred == 0)).sum(), ((y == 0) & (pred == 1)).sum()],
                   [((y == 1) & (pred == 0)).sum(), ((y == 1) & (pred == 1)).sum()]])
    ax.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13,
                    color=SURFACE if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ['predicted: kept', 'predicted: traded'])
    ax.set_yticks([0, 1], ['actual: kept', 'actual: traded'])
    ax.grid(False)
    ax.set_title(title or f'Test seasons at threshold {threshold:.3f}')
    return ax
