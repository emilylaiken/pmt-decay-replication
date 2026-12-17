"""
Table 3: Combined and Decomposed Decay in Predictive Performance Over Time.

Inputs : TargetedReassessment/ml_results_aggregated/Prediction_PMT/Lasso/
         <country>_targeted_difference_<coverage>_0.0.csv
Output : output/tables/Table_3.tex
Source : Decay Parameterization.ipynb, cell 4
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

#############################################
# Regression table: Combined & decomposed decay
# Lasso selective reassessment, 0% data updated
# Conventional OLS standard errors
# Country + evaluation-year fixed effects
#############################################

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ============================================================
# 1. Settings
# ============================================================

ROOT = ''
model = 'Lasso'
update_share = 0.0
benefit = 1000  # $1,000 benefits, as in the table note (notebook had 100)

model_dir = (
    Path(ROOT)
    / 'TargetedReassessment'
    / 'ml_results_aggregated'
    / 'Prediction_PMT'
    / model
)

countries = [
    'Ethiopia',
    'Ghana',
    'Nigeria',
    'Peru',
    'Tanzania',
    'Uganda'
]

coverages = QUOTAS

metrics = (
    ['R2', 'Spearman']
    + [f'EER/TER({k})' for k in coverages]
    + [f'Utility({k}, {benefit})' for k in coverages]
)

output_dir = TABLES
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. Load selective reassessment results
# ============================================================

coverage_dfs = {}

for coverage in coverages:
    dfs = []
    for country in countries:
        path = (
            model_dir
            / f'{country}_targeted_difference_{coverage}_{update_share}.csv'
        )
        if not path.exists():
            raise FileNotFoundError(path)

        d = pd.read_csv(path)
        d['country'] = country
        dfs.append(d)

    coverage_dfs[coverage] = pd.concat(dfs, ignore_index=True)

# R2 and Spearman are taken from the 10% coverage files.
# Each TER and Utility metric uses its corresponding coverage-specific results.
metric_dfs = {}

for metric in metrics:
    if metric in ['R2', 'Spearman']:
        coverage = 10
    else:
        coverage = int(
            metric.split('(')[1].split(',')[0].split(')')[0]
        )
    metric_dfs[metric] = coverage_dfs[coverage].copy()

# ============================================================
# 3. Formatting helpers
# ============================================================

def significance_stars(p):
    if pd.isna(p) or not np.isfinite(p):
        return ''
    if p < 0.01:
        return '***'
    if p < 0.05:
        return '**'
    if p < 0.10:
        return '*'
    return ''


def format_coef(coef, p=np.nan):
    if pd.isna(coef) or not np.isfinite(coef):
        return 'NA'
    return f'{coef:.4f}{significance_stars(p)}'


def format_se(se):
    if pd.isna(se) or not np.isfinite(se):
        return ''
    return f'({se:.4f})'


def format_n(values):
    values = pd.Series(values).dropna()
    if values.empty:
        return ''
    if values.nunique() == 1:
        return str(int(values.iloc[0]))
    return 'Varies'


def latex_format_value(value):
    """Convert significance stars into LaTeX superscripts."""
    value = str(value)
    for s in ['***', '**', '*']:
        if value.endswith(s):
            return value[:-len(s)] + r'$^{' + s + '}$'
    return value


# ============================================================
# 4. Estimate regressions and pre-decay accuracy
# ============================================================

results = []

for metric in metrics:
    df = metric_dfs[metric].copy()
    outcome = f'{metric} mean'

    if outcome not in df.columns:
        raise KeyError(f'Missing metric column: {outcome}')

    # Identify evaluation-year column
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
        raise KeyError(
            'Could not find evaluation-year/wave column. '
            f'Available columns: {list(df.columns)}'
        )

    # Full estimation sample (for decomposed decay & baseline)
    d_full = df[
        [outcome, 'Model time gap', 'Data time gap', 'country', eval_col]
    ].copy()
    d_full = d_full.rename(columns={eval_col: 'eval_year'})
    d_full = d_full.replace([np.inf, -np.inf], np.nan).dropna()

    if d_full.empty:
        raise ValueError(f'No valid observations for {metric}')

    # Combined decay sample: model and data equally out of date
    d_comb = d_full.loc[
        d_full['Model time gap'] == d_full['Data time gap']
    ].copy()

    # --------------------------------------------------------
    # A. Pre-decay accuracy: mean at zero time gap
    # --------------------------------------------------------
    baseline = d_full.loc[
        (d_full['Model time gap'] == 0) & (d_full['Data time gap'] == 0),
        outcome
    ]

    if len(baseline) > 1:
        baseline_fit = sm.OLS(
            baseline.to_numpy(),
            np.ones((len(baseline), 1))
        ).fit()
        baseline_mean = float(baseline_fit.params[0])
        baseline_se = float(baseline_fit.bse[0])
    elif len(baseline) == 1:
        baseline_mean = float(baseline.iloc[0])
        baseline_se = np.nan
    else:
        baseline_mean = np.nan
        baseline_se = np.nan

    # --------------------------------------------------------
    # B. Combined decay regression (Country + evaluation-year FE)
    # --------------------------------------------------------
    formula_comb = (
        f'Q("{outcome}") ~ Q("Model time gap") + C(country) + C(eval_year)'
    )
    fit_comb = smf.ols(formula=formula_comb, data=d_comb).fit()
    term_comb = 'Q("Model time gap")'

    # --------------------------------------------------------
    # C. Decomposed decay regression (Country + evaluation-year FE)
    # --------------------------------------------------------
    formula_decomp = (
        f'Q("{outcome}") ~ Q("Model time gap") + Q("Data time gap") '
        '+ C(country) + C(eval_year)'
    )
    fit_decomp = smf.ols(formula=formula_decomp, data=d_full).fit()
    term_model = 'Q("Model time gap")'
    term_data = 'Q("Data time gap")'

    results.append({
        'Metric': metric,
        'Pre-decay accuracy': baseline_mean,
        'Pre-decay SE': baseline_se,
        'Pre-decay N': len(baseline),
        'Combined coef': float(fit_comb.params[term_comb]),
        'Combined SE': float(fit_comb.bse[term_comb]),
        'Combined p': float(fit_comb.pvalues[term_comb]),
        'Combined N': int(fit_comb.nobs),
        'Model coef': float(fit_decomp.params[term_model]),
        'Model SE': float(fit_decomp.bse[term_model]),
        'Model p': float(fit_decomp.pvalues[term_model]),
        'Data coef': float(fit_decomp.params[term_data]),
        'Data SE': float(fit_decomp.bse[term_data]),
        'Data p': float(fit_decomp.pvalues[term_data]),
        'Decomposed N': int(fit_decomp.nobs)
    })

results_df = pd.DataFrame(results)
results_df.to_csv(INTERMEDIATE / 'table_3_results.csv', index=False)

# ============================================================
# 5. Build formatted pandas table
# ============================================================

columns = [
    'Evaluation Metric',
    'Pre-Decay Accuracy',
    'Combined Decay',
    'Model Decay',
    'Data Decay'
]

rows = []

for _, r in results_df.iterrows():
    metric_name = r['Metric'].replace(f', {benefit}', '')
    metric_name = {'R2': r'$R^2$'}.get(metric_name, metric_name)  # CHANGED: R^2 typeset

    coef_row = {
        'Evaluation Metric': metric_name,
        'Pre-Decay Accuracy': format_coef(r['Pre-decay accuracy']),
        'Combined Decay': format_coef(r['Combined coef'], r['Combined p']),
        'Model Decay': format_coef(r['Model coef'], r['Model p']),
        'Data Decay': format_coef(r['Data coef'], r['Data p'])
    }

    se_row = {
        'Evaluation Metric': '(SE)',
        'Pre-Decay Accuracy': format_se(r['Pre-decay SE']),
        'Combined Decay': format_se(r['Combined SE']),
        'Model Decay': format_se(r['Model SE']),
        'Data Decay': format_se(r['Data SE'])
    }

    rows.extend([coef_row, se_row])

# Observations row
n_row = {
    'Evaluation Metric': 'Observations',
    'Pre-Decay Accuracy': format_n(results_df['Pre-decay N']),
    'Combined Decay': format_n(results_df['Combined N']),
    'Model Decay': format_n(results_df['Decomposed N']),
    'Data Decay': format_n(results_df['Decomposed N'])
}

rows.append(n_row)

table = pd.DataFrame(rows, columns=columns)

with pd.option_context(
    'display.max_rows', None,
    'display.max_columns', None,
    'display.max_colwidth', None
):
    display(table)

# ============================================================
# 6. Export LaTeX table
# ============================================================

latex_rows = []

for _, row in table.iterrows():
    values = []
    for col in columns:
        value = str(row[col])
        if col == 'Evaluation Metric' and value == '(SE)':
            value = ''
        if col != 'Evaluation Metric':
            value = latex_format_value(value)
        values.append(value)

    spacing = r' \\[5pt]' if row['Evaluation Metric'] == '(SE)' else r' \\'
    latex_rows.append(' & '.join(values) + spacing)

latex_body = '\n'.join(latex_rows)

latex = r"""
\begin{table}[!htbp]
\centering
\scriptsize
\caption{Combined and Decomposed Decay in Predictive Performance Over Time}
\label{tab:combined_decomposed_decay}

\begin{tabular}{lcccc}
\toprule
& Pre-Decay & \multicolumn{3}{c}{Annual Decay} \\
\cmidrule(lr){3-5}
Evaluation Metric
& Accuracy
& Combined Decay
& Model Decay
& Data Decay \\
\midrule
""" + latex_body + r"""
\bottomrule
\end{tabular}

\vspace{0.2cm}

\begin{minipage}{0.95\textwidth}
\scriptsize
\noindent\emph{Notes}: The table reports average predictive
performance before model and data decay, alongside estimated
annual changes in predictive performance from combined decay
and its decomposition into model decay and data decay.
Results use Lasso predictions from the selective reassessment
analysis with 0\% of household data updated. Pre-decay accuracy
is calculated as mean predictive performance when both model
and data time gaps equal zero. Combined decay coefficients are
estimated via OLS on the subset of observations where model
and data time gaps are equal. Model decay and data decay
coefficients are estimated jointly via OLS using all available
combinations of model and data time gaps, assuming additive
effects. All regressions include separate country and
evaluation-year fixed effects. Utility is measured as the
proportional improvement in aggregate welfare from providing
benefits of \$1,000 (2015 USD PPP) per eligible household,
using a CRRA utility function with risk aversion parameter
$\rho=3$. Conventional OLS standard errors are reported in
parentheses. Statistical significance is denoted by
*** $p<0.01$, ** $p<0.05$, and * $p<0.10$.
\end{minipage}
\end{table}
"""

output_path = save_table(latex, '3')

print(latex)
print(f'\nSaved LaTeX table to: {output_path}')
