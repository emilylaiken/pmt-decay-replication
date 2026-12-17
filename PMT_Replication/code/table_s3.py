"""
Table S3: Decay in Predictive Performance Over Time, by Country.

Inputs : same as Table 3
Output : output/tables/Table_S3.tex
Source : Decay Parameterization.ipynb, cell 7
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

#############################################
# Regression table: Combined decay by country
# Selective reassessment, 0% data updated
# Evaluation-year fixed effects
# Conventional OLS standard errors
#############################################

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ============================================================
# 1. Settings
# ============================================================

root = ROOT = ''
model_dir = (
    Path(ROOT)
    / 'TargetedReassessment'
    / 'ml_results_aggregated'
    / 'Prediction_PMT'
    / 'Lasso'
)

update_share = 0.0
benefit = 1000

countries = [
    'Ethiopia', 'Ghana', 'Nigeria',
    'Peru', 'Tanzania', 'Uganda'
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
            / f'{country}_targeted_difference_'
              f'{coverage}_{update_share}.csv'
        )

        if not path.exists():
            raise FileNotFoundError(path)

        d = pd.read_csv(path)
        d['country'] = country

        dfs.append(d)

    coverage_dfs[coverage] = pd.concat(
        dfs,
        ignore_index=True
    )

# R2 and Spearman are taken from the 10% coverage files.
# TER and Utility use their corresponding coverage files.

metric_dfs = {}

for metric in metrics:

    if metric in ['R2', 'Spearman']:
        coverage = 10
    else:
        coverage = int(
            metric.split('(')[1]
            .split(',')[0]
            .split(')')[0]
        )

    d = coverage_dfs[coverage].copy()

    # Combined decay: model and data equally out of date
    d = d.loc[
        d['Model time gap'] == d['Data time gap']
    ].copy()

    metric_dfs[metric] = d

# ============================================================
# 3. Helper functions
# ============================================================

def significance_stars(p):
    if pd.isna(p):
        return ''
    if p < 0.01:
        return '***'
    if p < 0.05:
        return '**'
    if p < 0.10:
        return '*'
    return ''


def format_coefficient(coef, p=np.nan):
    if pd.isna(coef) or not np.isfinite(coef):
        return ''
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
# 4. Estimate regressions separately by country
# ============================================================

results = []

for country in countries:

    for metric in metrics:

        df = metric_dfs[metric]

        df_country = df.loc[
            df['country'] == country
        ].copy()

        outcome = f'{metric} mean'

        if outcome not in df_country.columns:
            raise KeyError(
                f'Missing column: {outcome} '
                f'for {country}'
            )

        # Identify evaluation-year column
        eval_col = next(
            (
                c for c in [
                    'Evaluation year',
                    'Evaluation wave index',
                    'Evaluation wave'
                ]
                if c in df_country.columns
            ),
            None
        )

        if eval_col is None:
            raise KeyError(
                f'Evaluation-year column not found '
                f'for {country}. '
                f'Available: {list(df_country.columns)}'
            )

        # Common estimation sample
        d = df_country[
            [outcome, 'Model time gap', eval_col]
        ].copy()

        d = d.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        # ----------------------------------------------------
        # Pre-decay accuracy
        # ----------------------------------------------------

        baseline = d.loc[
            d['Model time gap'] == 0,
            outcome
        ]

        if len(baseline) > 1:

            # Conventional OLS standard errors
            baseline_fit = sm.OLS(
                baseline.to_numpy(),
                np.ones((len(baseline), 1))
            ).fit()

            baseline_mean = baseline_fit.params[0]
            baseline_se = baseline_fit.bse[0]

        elif len(baseline) == 1:

            baseline_mean = baseline.iloc[0]
            baseline_se = np.nan

        else:

            baseline_mean = np.nan
            baseline_se = np.nan

        # ----------------------------------------------------
        # Annual decay with evaluation-year fixed effects
        # ----------------------------------------------------

        coef = np.nan
        se = np.nan
        p_value = np.nan

        if len(d) >= 3:

            # Check whether model age varies within
            # evaluation years.
            within_variation = (
                d['Model time gap']
                - d.groupby(eval_col)['Model time gap']
                   .transform('mean')
            )

            identified = (
                np.sum(within_variation ** 2) > 1e-10
            )

            if identified:

                formula = (
                    f'Q("{outcome}") ~ Q("Model time gap")'
                    f' + C(Q("{eval_col}"))'
                )

                # Conventional OLS standard errors
                fit = smf.ols(
                    formula=formula,
                    data=d
                ).fit()

                term = 'Q("Model time gap")'

                if fit.df_resid > 0:

                    coef = fit.params.get(
                        term, np.nan
                    )

                    se = fit.bse.get(
                        term, np.nan
                    )

                    p_value = fit.pvalues.get(
                        term, np.nan
                    )

        results.append({
            'Country': country,
            'Metric': metric,
            'Pre-decay accuracy': baseline_mean,
            'Pre-decay SE': baseline_se,
            'Pre-decay N': len(baseline),
            'Coefficient': coef,
            'SE': se,
            'P-value': p_value,
            'N': len(d)
        })

results_df = pd.DataFrame(results)
results_df.to_csv(INTERMEDIATE / 'table_s3_results.csv', index=False)

# ============================================================
# 5. Format table
# ============================================================

rows = []

for metric in metrics:

    display_metric = metric.replace(
        f', {benefit}', ''
    )
    display_metric = {'R2': r'$R^2$'}.get(display_metric, display_metric)  # CHANGED: R^2 typeset

    row_coef = {
        'Evaluation Metric': display_metric
    }

    row_se = {
        'Evaluation Metric': ''
    }

    for country in countries:

        r = results_df.loc[
            (results_df['Country'] == country)
            & (results_df['Metric'] == metric)
        ].iloc[0]

        row_coef[(country, 'Pre-decay')] = (
            format_coefficient(
                r['Pre-decay accuracy']
            )
        )

        row_se[(country, 'Pre-decay')] = (
            format_se(
                r['Pre-decay SE']
            )
        )

        row_coef[(country, 'Annual decay')] = (
            format_coefficient(
                r['Coefficient'],
                r['P-value']
            )
        )

        row_se[(country, 'Annual decay')] = (
            format_se(
                r['SE']
            )
        )

    rows.extend([row_coef, row_se])

# ------------------------------------------------------------
# Observations row
# ------------------------------------------------------------

n_row = {
    'Evaluation Metric': 'Observations'
}

for country in countries:

    subset = results_df.loc[
        results_df['Country'] == country
    ]

    n_row[(country, 'Pre-decay')] = format_n(
        subset['Pre-decay N']
    )

    n_row[(country, 'Annual decay')] = format_n(
        subset['N']
    )

rows.append(n_row)

ordered_columns = ['Evaluation Metric']

for country in countries:
    ordered_columns.extend([
        (country, 'Pre-decay'),
        (country, 'Annual decay')
    ])

table = pd.DataFrame(rows)[ordered_columns]

display(table)

# ============================================================
# 6. Export LaTeX — portrait orientation
# ============================================================

latex_rows = []

for i, row in table.iterrows():

    values = [
        str(row['Evaluation Metric']).replace('&', r'\&')
    ]

    for country in countries:
        values.extend([
            latex_format_value(row[(country, 'Pre-decay')]),
            latex_format_value(row[(country, 'Annual decay')])
        ])

    if (
        row['Evaluation Metric'] == ''
        and i < len(table) - 2
    ):
        ending = r' \\[5pt]'
    else:
        ending = r' \\'

    latex_rows.append(' & '.join(values) + ending)

latex_body = '\n'.join(latex_rows)

column_spec = 'l' + 'cc' * len(countries)

country_header = (
    ' & '
    + ' & '.join(
        rf'\multicolumn{{2}}{{c}}{{{country}}}'
        for country in countries
    )
    + r' \\'
)

cmidrules = ' '.join(
    rf'\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}'
    for i in range(len(countries))
)

subheader = (
    'Evaluation Metric'
    + ' & '
    + ' & '.join(
        [
            r'Pre-decay',
            r'\shortstack{Annual\\decay}'
        ] * len(countries)
    )
    + r' \\'
)

latex = (
    r"""
\begin{table}[!htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.05}
\caption{Decay in Predictive Performance Over Time, by Country}
\label{tab:combined_decay_by_country}

\begin{tabular}{"""
    + column_spec
    + r"""}
\toprule
"""
    + country_header + '\n'
    + cmidrules + '\n'
    + subheader + '\n'
    + r"""\midrule
"""
    + latex_body
    + r"""
\bottomrule
\end{tabular}

\vspace{0.2cm}

\begin{minipage}{0.95\linewidth}
\scriptsize
\noindent\emph{Notes}: The table reports average predictive
performance before model and data decay and estimated annual
changes in predictive performance, separately for each country.
Results use Lasso predictions from the selective reassessment
analysis with 0\% of household data updated. Pre-decay
accuracy is calculated as mean predictive performance when
both model and data time gaps equal zero. Annual decay
coefficients are estimated using OLS, restricting the sample
to observations where model and data time gaps are equal,
and including evaluation-year fixed effects.
Utility is measured as the proportional improvement in
aggregate welfare from providing benefits of \$1,000
(2015 USD PPP) per eligible household, using a CRRA utility
function with $\rho=3$. Conventional OLS standard errors
are reported in parentheses. Statistical significance is
denoted by *** $p<0.01$, ** $p<0.05$,
and * $p<0.10$. Blank estimates indicate coefficients
that could not be identified or standard errors that
could not be calculated.
\end{minipage}
\end{table}
"""
)

output_path = save_table(latex, 'S3')

print(latex)
print(f'\nSaved LaTeX table to: {output_path}')
