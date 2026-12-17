"""
Table S5: Predictive Accuracy by Model and Years Elapsed.

Inputs : Results/{Lasso,OLS,Stepwise,Random_Forest,Gradient_Boosting}/<country>.csv
         (ML/ SLURM runs; see README on the provenance of OLS)
Output : output/tables/Table_S5.tex
Source : Decay Parameterization.ipynb, cell 13
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
countries = COUNTRIES
get_results = get_model_results

# ============================================================
# Predictive accuracy by model and decay horizon
# Stars indicate significance relative to Lasso
# Conventional OLS SEs; country x evaluation-wave FE
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

# ============================================================
# 1. Settings
# ============================================================

models = [
    'Lasso',
    'OLS',
    'Stepwise',
    'Random_Forest',
    'Gradient_Boosting'
]

model_labels = {
    'OLS': 'OLS',
    'Stepwise': 'Stepwise',
    'Lasso': 'LASSO',
    'Random_Forest': 'Random Forest',
    'Gradient_Boosting': 'Gradient Boosting'
}

metrics = {
    'R2': r'$R^2$',
    'Spearman': 'Spearman',
    'EER/TER(30)': 'TER(30)'
}

HIGHER_IS_BETTER = {'R2', 'Spearman'}

horizons = [
    '0 years',
    '1-3 years',
    '4-6 years',
    '7+ years'
]

output_dir = TABLES
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. Load data
# ============================================================

dfs = []

for model in models:

    d = get_results(countries, model).copy()

    # CHANGED (2026-12-16): model decay only, as in Table S6: household
    # data are current (data time gap 0) and only the model ages. Was
    # combined decay (model and data equally out of date).
    d = d.loc[
        d['Data time gap'] == 0
    ].copy()

    d['Model'] = model
    dfs.append(d)

df = pd.concat(dfs, ignore_index=True)

# Identify evaluation-wave column
eval_col = next(
    (
        c for c in [
            'Evaluation year',
            'Evaluation wave index',
            'Evaluation wave'
        ]
        if c in df.columns
    ),
    None
)

if eval_col is None:
    raise KeyError('Evaluation year/wave column not found.')

df['Model time gap'] = pd.to_numeric(
    df['Model time gap'], errors='coerce'
)

df['Horizon'] = pd.cut(
    df['Model time gap'],
    bins=[-0.001, 0.001, 3, 6, np.inf],
    labels=horizons
)

df['country_eval'] = (
    df['country'].astype(str)
    + '_'
    + df[eval_col].astype(str)
)

# ============================================================
# 3. Formatting functions
# ============================================================

def stars(p):
    if not np.isfinite(p):
        return ''
    if p < 0.01:
        return '***'
    if p < 0.05:
        return '**'
    if p < 0.10:
        return '*'
    return ''


def format_mean(x, p=np.nan):
    if not np.isfinite(x):
        return 'NA'
    return f'{x:.3f}{stars(p)}'


def format_se(x):
    if not np.isfinite(x):
        return '(NA)'
    return f'({x:.3f})'


# ============================================================
# 4. Calculate means, SEs, and significance tests
# ============================================================

results = []

for metric in metrics:

    outcome = metric + ' mean'

    for horizon in horizons:

        d = df.loc[
            df['Horizon'] == horizon,
            ['Model', 'country', eval_col, outcome]
        ].copy()

        d[outcome] = pd.to_numeric(
            d[outcome], errors='coerce'
        )

        d = d.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        # Regression with Lasso as reference category
        # and separate country and evaluation-year fixed effects
        pvalues = {model: np.nan for model in models}

        if (
            len(d) > 0
            and d['Model'].nunique() > 1
            and 'Lasso' in d['Model'].values
        ):

            formula = (
                f'Q("{outcome}") ~ '
                'C(Model, Treatment(reference="Lasso")) '
                f'+ C(country) + C(Q("{eval_col}"))'
            )

            fit = smf.ols(
                formula=formula,
                data=d
            ).fit()

            for model in models:

                if model == 'Lasso':
                    continue

                term = (
                    'C(Model, Treatment(reference="Lasso"))'
                    f'[T.{model}]'
                )

                if term in fit.tvalues:
                    # CHANGED (2026-12-16): two-sided test, so stars mark a
                    # model significantly above or below Lasso.
                    pvalues[model] = float(fit.pvalues[term])

        # Raw means and standard errors by model
        for model in models:

            values = df.loc[
                (df['Model'] == model)
                & (df['Horizon'] == horizon),
                outcome
            ]

            values = pd.to_numeric(
                values, errors='coerce'
            ).replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            n = len(values)

            mean = values.mean() if n > 0 else np.nan

            se = (
                values.std(ddof=1) / np.sqrt(n)
                if n > 1 else np.nan
            )

            results.append({
                'Metric': metric,
                'Model': model,
                'Horizon': horizon,
                'Mean': mean,
                'SE': se,
                'N': n,
                'p_vs_Lasso': pvalues[model]
            })

results_df = pd.DataFrame(results)
results_df.to_csv(INTERMEDIATE / 'table_s5_results.csv', index=False)

# ============================================================
# 5. Generate LaTeX (same layout as Table 5: models in columns,
#    one block per metric, one row per horizon with SEs beneath)
# ============================================================

horizon_labels = {
    '0 years': 'Same year',
    '1-3 years': '1--3 years',
    '4-6 years': '4--6 years',
    '7+ years': '7+ years',
}

header_labels = {
    'Lasso': 'LASSO',
    'OLS': 'OLS',
    'Stepwise': 'Stepwise',
    'Random_Forest': r'\makecell{Random\\Forest}',
    'Gradient_Boosting': r'\makecell{Gradient\\Boosting}',
}


def cell(mean, p):
    if not np.isfinite(mean):
        return 'NA'
    st = stars(p)
    return f'{mean:.3f}' + (f'$^{{{st}}}$' if st else '')


latex_rows = []
for i, (metric, metric_label) in enumerate(metrics.items()):
    if i > 0:
        latex_rows.append(r'\midrule')
    latex_rows.append(r'\multicolumn{%d}{l}{\textbf{%s}} \\' % (len(models) + 1, metric_label))
    latex_rows.append(r'\addlinespace[4pt]')
    for horizon in horizons:
        sub = results_df.loc[(results_df['Metric'] == metric)
                             & (results_df['Horizon'] == horizon)].set_index('Model')
        means = [cell(sub.loc[m, 'Mean'], sub.loc[m, 'p_vs_Lasso']) for m in models]
        ses = [format_se(sub.loc[m, 'SE']) for m in models]
        latex_rows.append(' & '.join([horizon_labels[horizon]] + means) + r' \\')
        latex_rows.append(' & '.join([''] + ses) + r' \\')
        latex_rows.append(r'\addlinespace[5pt]')

latex_body = '\n'.join(latex_rows)

latex = (
    r"""
\begin{table}[!htbp]
\centering
\scriptsize
\caption{Predictive Accuracy by Model and Years Elapsed}
\label{tab:accuracy_by_horizon}
\begin{tabular}{l""" + 'c' * len(models) + r"""}
\toprule
Evaluation gap & """ + ' & '.join(header_labels[m] for m in models) + r""" \\
\midrule
"""
    + latex_body
    + r"""
\bottomrule
\end{tabular}
\vspace{0.2cm}
\begin{minipage}{0.95\textwidth}
\footnotesize
\textit{Notes:} Entries report mean predictive accuracy for five PMT
models, pooled across six countries and grouped by years elapsed between
model training and evaluation. Household data are current at evaluation,
so only the model ages. Higher values indicate better performance for
$R^2$ and Spearman, while lower values indicate better performance for
TER(30). Conventional standard errors of the means are reported in
parentheses. Significance stars indicate that a model differs
significantly from Lasso in a two-sided test, estimated separately for each
decay horizon in a regression with country and evaluation-year fixed
effects and conventional OLS standard errors.
$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.
\end{minipage}
\end{table}
"""
)

# ============================================================
# 7. Save and print
# ============================================================

output_path = save_table(latex, 'S5')

print(latex)
print(f'\nSaved LaTeX table to: {output_path}')
