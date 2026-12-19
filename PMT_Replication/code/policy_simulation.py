"""
Utility-optimizing reassessment policies (shared by Figure 4, Table 4, Figure S3).

Setting. A program builds its registry with one full PMT survey and trains its
PMT model on a consumption survey, both in year 0, and runs for a lifecycle of
H = 10 years. Every policy is scored by the program's utility averaged over
the 10 years, net of the survey costs it pays over the 10 years.

Policies compared
  1. Full-sweep (periodic) reassessment: retrain the model every M years and
     re-survey the whole registry every D years.
  2. Selective reassessment: retrain the model every M years; every D years
     re-survey only the share s of registry households predicted to be most
     likely to change eligibility. There is never a full sweep: households not
     selected keep their year-0 data (or the data from the last time they were
     selected).
  3. Selective reassessment + multi-wave training: as 2, with the Multi-wave
     Lasso model.
  Status quo: full sweep with M = D = 4.

Decay model: one regression for every share x model (Lasso or Multi-wave
Lasso) x coverage x benefit level, estimating model and data decay together:

    utility ~ model age + registry age + years since the last round
              + country FE + evaluation-year FE      (no interaction)

fit on the selective-only results for that share
(selective_reassessment/run_pipeline.py: registry from a full survey at
one wave, then the top s re-surveyed at every later wave; evaluated just
before and just after each round). Years since the last round counts the
registry survey as a round. In year t of the lifecycle, model age = t mod M,
registry age = t and years since the last round = t mod D. Utility starts from
the mean observed utility at model age 0 and registry age 0.
The full sweep is the share-1.0 regression (a round that re-surveys
everyone), so full sweeps and selective rounds are scored the same way.
Because each share has its own regression, the model-decay slope can differ
across shares.

Costs (2015 USD PPP per registry household; medians of Tables S2, S1): consumption survey COST_SPS per
model retraining, PMT survey COST_SWEEP per household surveyed. Over the
lifecycle the program pays ceil(H/M) consumption surveys, one initial full
registry survey, and ceil(H/D) - 1 later rounds that each survey all
households (full sweep) or the share s (selective). Yearly cost = total / H.
Benefits per eligible household = (budget per household screened x (1 -
ADMIN_SHARE) - yearly cost) / coverage: 11% of each budget first goes to
administrative costs (Ortiz et al. 2017). Budgets are gross of these costs. Refresh intervals run from 1 to 10 years; 10 means never
within the lifecycle.

Inputs : TargetedReassessment/selective_only_aggregated/Prediction_PMT/
           {Lasso, Multi-wave Lasso}/<country>_targeted_difference_<cov>_<share>.csv
Outputs: output/intermediate/policy_utility.csv               (Figure 4, Figure S3)
         output/intermediate/targeted_reassessment_utility.csv (Table 4)
         output/intermediate/policy_decay_coefficients.csv     (decay slopes used)
Source : TargetedReassessment.ipynb, cell 17 (rewritten; see README)
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
import numpy as np
import pandas as pd
from pathlib import Path

countries = COUNTRIES
coverages = QUOTAS
require_costs()
cost_sps = COST_SPS
cost_sweep = COST_SWEEP

HORIZON = 10                                  # program lifecycle, years
INTERVALS = np.arange(1, 11)                  # refresh every 1..10 years
update_shares = np.round(np.arange(0.1, 1.01, 0.1), 1)
benefit_budgets = np.arange(10, 510, 10)  # $10-500 per household screened (gross)
ADMIN_SHARE = 0.11                            # share of budget spent on administration
# CHANGED (2026-12-19): 4 years (was 6), close to the 3.7-year average
# update interval in Guven, Yeachuri and Almenfi (2025).
STATUS_QUO = 4                                # model and data refresh, years

SELECTIVE_ROOT = Path('TargetedReassessment/selective_only_aggregated/Prediction_PMT')
SELECTIVE_DIRS = {'Lasso': SELECTIVE_ROOT / 'Lasso',
                  'Multi-wave Lasso': SELECTIVE_ROOT / 'Multi-wave Lasso'}

years = np.arange(HORIZON)


# ============================================================
# 1. Data
# ============================================================

def utility_columns(df, coverage):
    cols = [c for c in df.columns
            if c.startswith(f'Utility({coverage}, ') and c.endswith(' mean')]
    benefits = np.array([float(c.split(', ')[1].split(')')[0]) for c in cols])
    order = np.argsort(benefits)
    return [cols[i] for i in order], benefits[order]


def load_selective(model_name, coverage, share):
    dfs = []
    for country in countries:
        df = pd.read_csv(SELECTIVE_DIRS[model_name]
                         / f'{country}_targeted_difference_{coverage}_{share}.csv')
        df['country'] = country
        # Years since the last selective round: 0 just after a round (or at
        # the registry wave); otherwise the gap to the previous survey wave.
        waves = np.sort(df['Evaluation year'].unique())
        prev = {w: (waves[i - 1] if i else w) for i, w in enumerate(waves)}
        before = (df['Timing'] == 'before') & (df['Evaluation year'] > df['Registry year'])
        df['since_round'] = np.where(
            before, df['Evaluation year'] - df['Evaluation year'].map(prev), 0)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    # At the registry wave "before" and "after" are the same evaluation.
    df = df[~((df['Timing'] == 'before') & (df['Evaluation year'] == df['Registry year']))]
    df['model_age'] = df['Model time gap']
    df['registry_age'] = df['Data time gap']   # years since the registry survey
    df['baseline'] = (df['model_age'] == 0) & (df['registry_age'] == 0)
    return df.reset_index(drop=True)


# ============================================================
# 2. Decay regressions (all benefit levels at once)
# ============================================================

def fe_decay_all(df, ycols, gaps):
    """
    OLS of every column in ycols on gaps + country FE + evaluation-year FE
    (same specification as common.fe_decay_fit).
    Returns (baseline utility by benefit, {gap: slope by benefit}).
    """
    X = pd.concat([
        pd.Series(1.0, index=df.index, name='const'),
        df[list(gaps)].astype(float),
        pd.get_dummies(df['country'], prefix='c', drop_first=True, dtype=float),
        pd.get_dummies(df['Evaluation year'], prefix='y', drop_first=True, dtype=float),
    ], axis=1)
    Y = df[ycols].to_numpy(dtype=float)
    ok = ~np.isnan(Y).any(axis=1)
    beta, *_ = np.linalg.lstsq(X.to_numpy()[ok], Y[ok], rcond=None)
    slopes = {g: beta[1 + i] for i, g in enumerate(gaps)}
    baseline = np.nanmean(Y[df['baseline'].to_numpy()], axis=0)
    return baseline, slopes


# ============================================================
# 3. Lifecycle utility and cost of each policy
# ============================================================

def lifecycle_average(x):
    return float(np.mean(x))


def yearly_cost(model_interval, data_interval, share):
    n_model = np.ceil(HORIZON / model_interval)
    n_rounds = np.ceil(HORIZON / data_interval) - 1
    return (cost_sps * n_model + cost_sweep * (1 + share * n_rounds)) / HORIZON


def evaluate_policies(benefit_grid, utility_at, share, coverage):
    """
    utility_at(M, D) -> lifecycle-average utility at each benefit in
    benefit_grid. Returns every (M, D, budget) option with its utility.
    """
    rows = []
    for M in INTERVALS:
        for D in INTERVALS:
            u = utility_at(M, D)
            cost = yearly_cost(M, D, share)
            for budget in benefit_budgets:
                # CHANGED (2026-12-16): subtract administrative costs first.
                benefits = (budget * (1 - ADMIN_SHARE) - cost) / (coverage / 100)
                util = np.interp(benefits, benefit_grid, u, left=np.nan, right=np.nan)
                rows.append((M, D, share, cost, budget, benefits, util))
    return pd.DataFrame(rows, columns=['Model refresh', 'Data refresh', 'refresh share',
                                       'Yearly cost', 'Benefit', 'Benefits', 'utility'])


def full_sweep_options(coverage, coefs):
    # A full sweep is a selective round that re-surveys everyone, so it is
    # scored with the selective-only results at share 1.0: the same sample and
    # regression as the selective policies, so the comparison is like for like.
    return selective_options('Lasso', coverage, 1.0, coefs, label='Full sweep')


def selective_options(model_name, coverage, share, coefs, label='Selective only'):
    df = load_selective(model_name, coverage, share)
    ycols, grid = utility_columns(df, coverage)
    base, s = fe_decay_all(df, ycols, ['model_age', 'registry_age', 'since_round'])
    coefs.append(dict(Model=model_name, Design=label, Coverage=coverage, share=share,
                      **{f'{k} slope (median over benefits)': np.median(v) for k, v in s.items()}))

    def utility_at(M, D):
        return (base
                + s['model_age'] * np.mean(years % M)
                + s['registry_age'] * np.mean(years)
                + s['since_round'] * np.mean(years % D))

    return evaluate_policies(grid, utility_at, share, coverage)


def best_by_budget(options):
    # With a 10-year data interval nobody is re-surveyed within the lifecycle,
    # so the share is irrelevant (all shares tie): report it as 0.
    options = options.copy()
    options.loc[options['Data refresh'] >= HORIZON, 'refresh share'] = 0.0
    return (options.dropna(subset=['utility'])
            .sort_values(['utility', 'Data refresh', 'Model refresh'],
                         ascending=[False, False, False])
            .drop_duplicates(['Coverage', 'Benefit']))


# ============================================================
# 4. Optimize
# ============================================================

coefs = []
naive, targeted, multiwave, status = [], [], [], []

for coverage in coverages:
    print(f'Coverage {coverage}%')

    full = full_sweep_options(coverage, coefs)
    full['Coverage'] = coverage
    naive.append(best_by_budget(full))
    sq = full[(full['Model refresh'] == STATUS_QUO) & (full['Data refresh'] == STATUS_QUO)]
    status.append(sq[['Coverage', 'Benefit', 'utility']].rename(
        columns={'utility': 'utility_status_quo'}))

    for model_name, store in [('Lasso', targeted), ('Multi-wave Lasso', multiwave)]:
        opts = []
        for share in update_shares:
            o = selective_options(model_name, coverage, share, coefs)
            o['Coverage'] = coverage
            opts.append(o)
        store.append(best_by_budget(pd.concat(opts, ignore_index=True)))


def tidy(frames, suffix, with_share=True):
    df = pd.concat(frames, ignore_index=True)
    cols = ['Coverage', 'Benefit', 'Model refresh', 'Data refresh'] \
        + (['refresh share'] if with_share else []) + ['Yearly cost', 'utility']
    return df[cols].rename(columns={
        'Model refresh': f'Model refresh {suffix}',
        'Data refresh': f'Data refresh {suffix}',
        'refresh share': f'refresh share {suffix}',
        'Yearly cost': f'Yearly cost {suffix}',
        'utility': f'utility_{suffix}'})


utility = (tidy(naive, 'naive', with_share=False)
           .merge(tidy(targeted, 'targeted'), on=['Coverage', 'Benefit'], how='inner')
           .merge(tidy(multiwave, 'multiwave'), on=['Coverage', 'Benefit'], how='inner')
           .merge(pd.concat(status, ignore_index=True), on=['Coverage', 'Benefit'], how='left'))


# ============================================================
# 5. Utility improvements
# ============================================================

def pct_improvement(new, baseline):
    return np.where(baseline.notna() & (baseline != 0), (new / baseline - 1) * 100, np.nan)


utility['improvement_multiwave_vs_standard'] = pct_improvement(
    utility['utility_multiwave'], utility['utility_naive'])
utility['improvement_multiwave_vs_status_quo'] = pct_improvement(
    utility['utility_multiwave'], utility['utility_status_quo'])
utility['improvement_standard_vs_status_quo'] = pct_improvement(
    utility['utility_naive'], utility['utility_status_quo'])
utility['improvement_targeted_vs_standard'] = pct_improvement(
    utility['utility_targeted'], utility['utility_naive'])

# Fractions (kept for compatibility with the notebook's variable names)
utility['utility_improvement'] = utility['utility_targeted'] / utility['utility_naive'] - 1
utility['utility_improvement_multiwave'] = utility['utility_multiwave'] / utility['utility_naive'] - 1
utility['utility_improvement_multiwave_incremental'] = (
    utility['utility_multiwave'] / utility['utility_targeted'] - 1)


# ============================================================
# 6. Summary table
# ============================================================

cols = ['Coverage', 'Benefit',
        'Model refresh naive', 'Data refresh naive',
        'Model refresh targeted', 'Data refresh targeted', 'refresh share targeted',
        'Model refresh multiwave', 'Data refresh multiwave', 'refresh share multiwave',
        'improvement_targeted_vs_standard',
        'improvement_multiwave_vs_standard',
        'improvement_multiwave_vs_status_quo',
        'improvement_standard_vs_status_quo',
        'utility_naive', 'utility_targeted', 'utility_multiwave', 'utility_status_quo']

table = utility[cols].sort_values(['Coverage', 'Benefit']).copy()
for col in ['refresh share targeted', 'refresh share multiwave']:
    table[col] = table[col].apply(lambda x: f'{x * 100:.0f}%' if pd.notna(x) else '')
for col in [c for c in cols if c.startswith('improvement_')]:
    table[col] = table[col].apply(lambda x: f'{x:.1f}%' if pd.notna(x) else '')
for col in [c for c in cols if 'refresh' in c and 'share' not in c]:
    table[col] = table[col].astype(int)
for col in [c for c in cols if c.startswith('utility_')]:
    table[col] = table[col].round(4)

display(table[table["Benefit"].isin([10, 50, 100, 190, 250, 300, 400, 500])].to_string())

table.to_csv(INTERMEDIATE / 'targeted_reassessment_utility.csv', index=False)
utility.to_csv(INTERMEDIATE / 'policy_utility.csv', index=False)
pd.DataFrame(coefs).to_csv(INTERMEDIATE / 'policy_decay_coefficients.csv', index=False)
print('Saved policy_utility.csv, targeted_reassessment_utility.csv, policy_decay_coefficients.csv')
