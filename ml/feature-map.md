# Feature Map

The column name of each feature used by the XGBoost models in `ml/`, and what it measures. **B** = used by the baseline (`01`), **F** = used by the full model (`02`). For sources, scope and the columns that were built but left out, see [`Data-Cleaning/ListOfFeatures.md`](../Data-Cleaning/ListOfFeatures.md).

All values are for one player in one season (`season` = end year, so 2026 = 2025-26). Prefixes: `rs_` = regular season, `po_` = playoffs, `_last_3` / `_last_5` = average over the 3 or 5 seasons *before* this one.

## Player performance

| Column | Full name | Model |
|---|---|---|
| `rs_ppg` | Regular Season Points Per Game | B, F |
| `rs_rpg` | Regular Season Rebounds Per Game | B, F |
| `rs_apg` | Regular Season Assists Per Game | B, F |
| `rs_bpg` | Regular Season Blocks Per Game | B, F |
| `rs_spg` | Regular Season Steals Per Game | B, F |
| `rs_ts_pct` | Regular Season True Shooting Percentage | B, F |
| `rs_gp` | Regular Season Games Played | B, F |
| `rs_mpg` | Regular Season Minutes Per Game | B, F |
| `rs_bpm` | Regular Season Box Plus/Minus | B, F |
| `po_ppg` | Playoff Points Per Game | F |
| `po_rpg` | Playoff Rebounds Per Game | F |
| `po_apg` | Playoff Assists Per Game | F |
| `po_bpg` | Playoff Blocks Per Game | F |
| `po_spg` | Playoff Steals Per Game | F |
| `po_ts_pct` | Playoff True Shooting Percentage | F |
| `po_mpg` | Playoff Minutes Per Game | F |
| `po_bpm` | Playoff Box Plus/Minus | F |
| `age` | Player Age | F |
| `years_in_nba` | Years in the NBA (a rookie is 1) | F |
| `avg_ppg_last_3` | Average Points Per Game, Previous 3 Seasons | F |
| `avg_rpg_last_3` | Average Rebounds Per Game, Previous 3 Seasons | F |
| `avg_apg_last_3` | Average Assists Per Game, Previous 3 Seasons | F |
| `avg_bpm_last_3` | Average Box Plus/Minus, Previous 3 Seasons (weighted by minutes) | F |
| `avg_mpg_last_3` | Average Minutes Per Game, Previous 3 Seasons | F |
| `avg_gp_last_3` | Average Games Played, Previous 3 Seasons | F |

## Team performance

| Column | Full name | Model |
|---|---|---|
| `win_pct` | Team Regular Season Win Percentage | F |
| `conference_seed` | Team Final Conference Seed, after the play-in (1-15) | F |
| `made_playoffs` | Team Made the Playoffs (1 = yes, 0 = no) | F |
| `furthest_playoff_round` | Team Furthest Playoff Round (0 = missed, 1-3 = lost in that round, 4 = lost in the Finals, 5 = champion) | F |
| `playoff_appearances_last_5` | Team Playoff Appearances, Previous 5 Seasons (0-5) | F |
| `avg_playoff_round_last_5` | Team Average Furthest Playoff Round, Previous 5 Seasons (missed = 0) | F |

## Contract and payroll

| Column | Full name | Model |
|---|---|---|
| `salary_pct_of_cap` | Player Salary as a Percentage of the Salary Cap | F |
| `years_remaining` | Years Remaining on Contract, counting the current season (2 = one season left after this one) | F |
| `min_salary_contract` | Minimum-Salary Contract (1 = yes, 0 = no) | F |
| `min_salary_over_cap` | Minimum-Salary Contract on a Team Over the Cap (1 = yes, 0 = no) | F |
| `is_two_way` | Two-Way Contract (1 = yes, 0 = no) | F |
| `payroll_pct_of_cap` | Team Payroll as a Percentage of the Salary Cap | F |
| `over_cap` | Team Payroll Over the Salary Cap (1 = yes, 0 = no) | F |
| `over_tax` | Team Payroll Over the Luxury Tax Line (1 = yes, 0 = no) | F |
| `over_first_apron` | Team Payroll Over the First Apron (1 = yes, 0 = no) | F |
| `dollars_vs_cap_pct_cap` | Team Payroll Above (+) or Below (-) the Salary Cap, as a Percentage of the Cap | F |
| `dollars_vs_tax_pct_cap` | Team Payroll Above (+) or Below (-) the Luxury Tax Line, as a Percentage of the Cap | F |
| `dollars_vs_first_apron_pct_cap` | Team Payroll Above (+) or Below (-) the First Apron, as a Percentage of the Cap | F |

## Label

| Column | Full name |
|---|---|
| `traded` | Traded in the Offseason Right After This Season (1 = yes, 0 = no) |
