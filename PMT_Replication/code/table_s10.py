"""
Table S10: Comparison of Empirical and Synthetic Reassessment Results (Uganda
register decay, actual vs. simulated split-offs).

Inputs : RegisterDecay/Results/Lasso/Uganda_{actual,random}_{on-demand,fixed_cov,falling_cov}.csv
Output : output/tables/Table_S10.tex
Source : RegisterDecay.ipynb, cells 8-17 (the notebook calls this "Table S8")
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

# File paths and parameters for S8
REPO_ROOT = Path.cwd()
OUTPUT_DIR = TABLES
S8_RESULTS_DIR = Path("RegisterDecay/Results/Lasso")
S8_POLICIES = {
    "on-demand": "On-demand registration",
    "fixed_cov": "Survey sweep & steady coverage",
    "falling_cov": "Survey sweep",
}

# File paths and paramters for S9
S9_PATHS = {
    "on-demand": "RegisterDecay/Results/Lasso/{country}_random_on-demand.csv",
    "steady_coverage": "RegisterDecay/Results/Lasso/{country}_random_fixed_cov.csv",
    "survey_sweep": "RegisterDecay/Results/Lasso/{country}_random_falling_cov.csv",
}
S9_COLUMNS = {
    "on-demand": "On-demand registration",
    "steady_coverage": "Survey sweep & steady coverage",
    "survey_sweep": "Survey sweep",
}

# Metrics
METRICS = [
    "EER/TER(10) mean",
    "EER/TER(30) mean",
]

# Countries
COUNTRIES = ["Ethiopia", "Ghana", "Nigeria", "Peru", "Tanzania", "Uganda"]

def significance_stars(pvalue: float) -> str:
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.10:
        return "*"
    return ""

def prepare_regression_data(metric, paths, countries, restrict_uganda_register_window=False):
    rows = []

    if countries is not None and len(countries) != len(paths):
        raise ValueError("If provided, countries must have the same length as paths.")

    for i, path in enumerate(paths):
        df = pd.read_csv(path).copy()

        if restrict_uganda_register_window:
            df = df[(df["Model year"] > 2009) & (df["Model year"] < 2015)]
            df = df[(df["Data year"] > 2009) & (df["Data year"] < 2015)]
            df = df[(df["Evaluation year"] > 2010) & (df["Evaluation year"] < 2015)]

        # Combined decay: model and data equally out of date
        df = df[df["Model time gap"] == df["Data time gap"]].copy()

        df = df.rename(columns={metric: "metric_mean"})
        df["country"] = countries[i] if countries is not None else path.stem

        # Preserve evaluation year for fixed effects
        rows.append(df[
            [
                "country",
                "Evaluation year",
                "Model time gap",
                "Data time gap",
                "metric_mean"
            ]
        ])

    if not rows:
        return pd.DataFrame(columns=[
            "country",
            "Evaluation year",
            "Model time gap",
            "Data time gap",
            "metric_mean"
        ])

    return pd.concat(rows, ignore_index=True)

def fit_text_from_regression_data(df):
    """
    Coefficient on Model time gap with significance stars, from the standard
    decay regression: country + evaluation-year fixed effects (country FE drop
    out automatically for single-country regressions), conventional OLS SEs.
    """

    if df.empty:
        raise ValueError("No observations available for the regression.")

    fit = fe_decay_fit(df.dropna(subset=["Model time gap", "metric_mean"]),
                       "metric_mean", gaps=("Model time gap",),
                       country_col="country", year_col="Evaluation year")
    coef = fit.gap_params["Model time gap"]
    pvalue = fit.pvalues["_g0"]

    return f"{coef:.4f}{significance_stars(pvalue)}"


def fit_se_from_regression_data(df):
    """Conventional OLS standard error of the decay coefficient (same
    regression as fit_text_from_regression_data). Added 2026-12-16."""
    fit = fe_decay_fit(df.dropna(subset=["Model time gap", "metric_mean"]),
                       "metric_mean", gaps=("Model time gap",),
                       country_col="country", year_col="Evaluation year")
    return float(fit.gap_bse["Model time gap"])


def metric_label(metric):
    return metric.replace("EER/TER", "EER").replace(" mean", "")

def fit_text(path, metric, countries, restrict_uganda_register_window=False):
    df = prepare_regression_data(metric, [path], countries,
                                 restrict_uganda_register_window=restrict_uganda_register_window)
    return fit_text_from_regression_data(df)

def s8_table_values(repo_root=REPO_ROOT, s8_results_dir=S8_RESULTS_DIR):
    s8_dir = Path(s8_results_dir)
    if not s8_dir.is_absolute():
        s8_dir = repo_root / s8_dir

    rows = []
    for metric in METRICS:
        empirical = {"Metric": metric_label(metric), "Series": "Empirical"}
        synthetic = {"Metric": "", "Series": "Synthetic"}
        for policy, label in S8_POLICIES.items():
            actual_path = s8_dir / f"Uganda_actual_{policy}.csv"
            random_path = s8_dir / f"Uganda_random_{policy}.csv"
            for target, path in [(empirical, actual_path), (synthetic, random_path)]:
                df = prepare_regression_data(metric, [path], None,
                                             restrict_uganda_register_window=True)
                target[label] = fit_text_from_regression_data(df)
                target[label + " SE"] = fit_se_from_regression_data(df)
        rows.extend([empirical, synthetic])
    return pd.DataFrame(rows)

import pandas as pd
import html

# ============================================================
# 1. Get results
# ============================================================

s8 = s8_table_values()
s8.to_csv(INTERMEDIATE / 'table_s10_results.csv', index=False)

policy_cols = list(S8_POLICIES.values())

# ============================================================
# 2. Combine empirical and synthetic estimates
# ============================================================

rows = []

for i in range(0, len(s8), 2):

    empirical = s8.iloc[i]
    synthetic = s8.iloc[i + 1]

    row = {"Metric": empirical["Metric"]}

    for col in policy_cols:
        row[col] = (
            str(empirical[col]),
            str(synthetic[col])
        )

    rows.append(row)

formatted = pd.DataFrame(rows).set_index("Metric")

# ============================================================
# 3. Format cells with horizontal divider
# ============================================================

def format_cell(pair):

    empirical, synthetic = pair

    return f"""
    <div style="
        display:flex;
        flex-direction:column;
        align-items:stretch;
        min-width:75px;
        font-weight:normal;
        line-height:1.5;
    ">
        <div style="padding:4px 6px;text-align:center;">
            {html.escape(empirical)}
        </div>
        <div style="border-top:1px solid #ccc;"></div>
        <div style="padding:4px 6px;text-align:center;">
            {html.escape(synthetic)}
        </div>
    </div>
    """

styled = (
    formatted.style
    .format(format_cell, escape=None)
    .set_table_styles([
        {
            "selector": "table",
            "props": [
                ("border-collapse", "collapse"),
                ("font-family", "Arial, sans-serif"),
                ("font-size", "13px"),
                ("width", "100%")
            ]
        },
        {
            "selector": "th.col_heading",
            "props": [
                ("background-color", "#f3f4f6"),
                ("font-weight", "600"),
                ("text-align", "center"),
                ("padding", "10px 14px"),
                ("border-bottom", "2px solid #aaa")
            ]
        },
        {
            "selector": "th.row_heading",
            "props": [
                ("text-align", "left"),
                ("font-weight", "normal"),
                ("padding", "10px 14px"),
                ("border-bottom", "1px solid #ddd")
            ]
        },
        {
            "selector": "td",
            "props": [
                ("padding", "2px 8px"),
                ("text-align", "center"),
                ("vertical-align", "middle"),
                ("font-weight", "normal"),
                ("border-bottom", "1px solid #ddd")
            ]
        }
    ])
)

display(styled)

from pathlib import Path
# ============================================================
# 4. Generate LaTeX table: one row per split-off source within each
#    metric, plus pre-decay accuracy (identical across the three
#    registration policies, since nothing has decayed at zero years)
# ============================================================

def pre_decay(path, metric):
    df = pd.read_csv(path)
    df = df[(df["Model year"] > 2009) & (df["Model year"] < 2015)]
    df = df[(df["Data year"] > 2009) & (df["Data year"] < 2015)]
    df = df[(df["Evaluation year"] > 2010) & (df["Evaluation year"] < 2015)]
    base = df.loc[(df["Model time gap"] == 0) & (df["Data time gap"] == 0), metric]
    # CHANGED (2026-12-16): also the standard error of the mean, as in Table 3.
    return base.mean(), base.std(ddof=1) / np.sqrt(len(base))


def sup_stars(text):
    for st in ['***', '**', '*']:
        if text.endswith(st):
            return text[:-len(st)] + r'$^{' + st + '}$'
    return text


res_dir = REPO_ROOT / S8_RESULTS_DIR
first_policy = list(S8_POLICIES)[0]
latex_rows = []
for i, metric in enumerate(METRICS):
    if i > 0:
        latex_rows.append(r'\addlinespace[6pt]')
    latex_rows.append(r'\multicolumn{%d}{l}{\textit{%s}} \\' % (len(policy_cols) + 2, metric_label(metric)))
    for series, kind, label in [(0, 'actual', 'Observed split-offs'),
                                (1, 'random', 'Synthetic split-offs')]:
        pre, pre_se = pre_decay(res_dir / f'Uganda_{kind}_{first_policy}.csv', metric)
        cells = [r'\quad ' + label, f'{pre:.4f}']
        cells += [sup_stars(str(s8.iloc[2 * i + series][col])) for col in policy_cols]
        latex_rows.append(' & '.join(cells) + r' \\')
        # CHANGED (2026-12-16): standard errors beneath each row.
        se_cells = ['', f'({pre_se:.4f})']
        se_cells += [f'({s8.iloc[2 * i + series][col + " SE"]:.4f})' for col in policy_cols]
        latex_rows.append(' & '.join(se_cells) + r' \\')

latex_body = '\n'.join(latex_rows)

header_labels = {
    "On-demand registration": r"\makecell{On-demand\\registration}",
    "Survey sweep & steady coverage": r"\makecell{Survey sweep \&\\steady coverage}",
    "Survey sweep": "Survey sweep",
}

latex = (
    r"""
\begin{table}[!htbp]
\centering
\footnotesize
\caption{Comparison of Empirical and Synthetic Reassessment Results}
\label{tab:s8}

\begin{tabular}{lc"""
    + 'c' * len(policy_cols)
    + r"""}
\toprule
& Pre-Decay & \multicolumn{""" + str(len(policy_cols)) + r"""}{c}{Annual Combined Decay} \\
\cmidrule(lr){3-""" + str(len(policy_cols) + 2) + r"""}
Evaluation Metric & Accuracy & """
    + ' & '.join(header_labels.get(c, c.replace('&', r'\&')) for c in policy_cols)
    + r""" \\
\midrule
"""
    + latex_body
    + r"""
\bottomrule
\end{tabular}

\vspace{0.2cm}

\begin{minipage}{0.95\linewidth}
\footnotesize
\noindent\emph{Notes}: For each exclusion error rate, the first row uses
the empirically observed split-off households and the second row uses
synthetic split-offs. Pre-decay accuracy is the mean exclusion error rate
when model and data are both current; it is the same under all three
registration policies. Each decay estimate is the annual change in the
exclusion error rate when model and data are equally out of date, from an
OLS regression with evaluation-year fixed effects (Uganda, 2010--2014
register window). Conventional OLS standard errors.
*** $p<0.01$, ** $p<0.05$, * $p<0.10$.
\end{minipage}
\end{table}
"""
)

# ============================================================
# 5. Save and print
# ============================================================


output_path = TABLES / 'Table_S10.tex'
output_path.write_text(latex)

print(latex)
print(f'\nSaved LaTeX table to: {output_path}')
