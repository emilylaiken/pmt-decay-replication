"""
Table S6 (new): Pre-decay accuracy and annual model decay rates for the five
PMT models of Table S5. The same layout and method as Table S8 (the
distributionally robust models), applied to Lasso, OLS, Stepwise, Random
Forest and Gradient Boosting.

Inputs : Results/<model>/bootstrap_parts/<country>/seed_<n>.csv
         (ML/run_all_local.py; one file per model, country and bootstrap)
Output : output/tables/Table_S6.tex, Table_S6.csv,
         output/intermediate/Table_S6_coefficients.csv

Method (as Tables 3 and S8): keep evaluations with current household data
(data time gap 0), so only the model ages, and average performance over the
100 bootstraps. Pre-decay accuracy is the mean at zero years elapsed; annual
model decay is the coefficient on years elapsed in a regression with country
and evaluation-year fixed effects, with conventional OLS standard errors.
Laid out like Table 3 (metrics in rows), via common.model_decay_table.
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import os
import numpy as np
import pandas as pd


# ============================================================
# 1. Settings
# ============================================================

countries = ['Ethiopia', 'Ghana', 'Nigeria', 'Peru', 'Tanzania', 'Uganda']

# Same order as Table S5.
models = ['Lasso', 'OLS', 'Stepwise', 'Random_Forest', 'Gradient_Boosting']
model_labels = {
    'Lasso': 'LASSO',
    'OLS': 'OLS',
    'Stepwise': 'Stepwise',
    'Random_Forest': r'\makecell{Random\\Forest}',
    'Gradient_Boosting': r'\makecell{Gradient\\Boosting}',
}

# Same metrics as Table S8.
metrics = {
    'R2': r'$R^2$',
    'Spearman': 'Spearman',
    'EER/TER(10)': 'TER(10)',
    'EER/TER(30)': 'TER(30)',
}

results_root = 'Results'
n_bootstraps = 100


# ============================================================
# 2. Load per-bootstrap results (model decay only)
# ============================================================

frames = []
missing = 0
for model in models:
    for country in countries:
        for seed in range(n_bootstraps):
            path = os.path.join(results_root, model, 'bootstrap_parts', country,
                                f'seed_{seed}.csv')
            if not os.path.exists(path):
                missing += 1
                continue
            d = pd.read_csv(path)
            # Model decay: household data current, only the model ages.
            d = d[d['Data time gap'] == 0].copy()
            d['Years elapsed'] = d['Model time gap']
            d['Country'] = country
            d['Bootstrap'] = seed
            d['Model'] = model
            frames.append(d)

if not frames:
    raise ValueError('No five-model bootstrap results found under Results/.')
if missing:
    print(f'Warning: {missing} bootstrap files missing')

df = pd.concat(frames, ignore_index=True)
df = df[(df['Years elapsed'] >= 0) & df['Evaluation year'].notna()]

print('Observations:', len(df))
print('Bootstraps per model:', df.groupby('Model')['Bootstrap'].nunique().to_dict())


# ============================================================
# 3. Estimate and write the table
# ============================================================

notes = (
    r"For each of the five PMT models in Table \ref{tab:accuracy_by_model}, "
    r"the table reports pre-decay accuracy and the annual rate of model decay, "
    r"with household data held current so that only the model ages. "
    r"Performance is averaged over 100 bootstrap train-test splits. Pre-decay "
    r"accuracy is mean performance at zero years between model training and "
    r"evaluation, with its standard error in parentheses. Annual model decay "
    r"is the coefficient on years elapsed in an OLS regression with separate "
    r"country and evaluation-year fixed effects, with conventional OLS "
    r"standard errors in parentheses. Statistical significance is denoted by "
    r"*** $p<0.01$, ** $p<0.05$, and * $p<0.10$."
)

latex, results_df = model_decay_table(
    df, 'Model', models, model_labels, metrics,
    caption='Pre-decay accuracy and annual model decay rates for alternative ML models',
    label='tab:model_decay_ml', notes=notes, row_header='Evaluation Metric',
    tabcolsep='2pt')

results_df.to_csv(INTERMEDIATE / 'Table_S6_coefficients.csv', index=False)
(results_df.assign(Model=results_df['Model'].map(
    {'Lasso': 'LASSO', 'OLS': 'OLS', 'Stepwise': 'Stepwise',
     'Random_Forest': 'Random Forest', 'Gradient_Boosting': 'Gradient Boosting'}))
 .to_csv(TABLES / 'Table_S6.csv', index=False))
(TABLES / 'Table_S6.tex').write_text(latex)
print(latex)
