"""
Table S11: Annual Decay in Predictive Performance Across Approaches (register
decay, all countries, simulated split-offs).

Inputs : RegisterDecay/Results/Lasso/<country>_random_{on-demand,fixed_cov,falling_cov}.csv
Output : output/tables/Table_S11.tex
Source : RegisterDecay.ipynb, cells 8-14, 19 (the notebook calls this "Table S9")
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

from pathlib import Path
import pandas as pd

def s9_table_values(repo_root=REPO_ROOT):

    # ========================================================
    # 1. Run regressions
    # ========================================================

    rows = []

    for metric in METRICS:

        row = {"Metric": metric_label(metric)}
        # Pre-decay accuracy: mean when model and data are both current
        # (identical under all three registration policies).
        pre = {}
        for column in S9_COLUMNS:
            base = pd.concat([
                pd.read_csv(repo_root / S9_PATHS[column].format(country=country))
                for country in COUNTRIES
            ])
            base = base.loc[(base["Model time gap"] == 0) & (base["Data time gap"] == 0), metric]
            pre[column] = base.mean()
            pre_se = base.std(ddof=1) / np.sqrt(len(base))  # CHANGED: SE of the mean
        assert max(pre.values()) - min(pre.values()) < 1e-9, pre
        row["Pre-decay"] = f"{pre['on-demand']:.4f}"
        row["Pre-decay SE"] = pre_se

        for column, label in S9_COLUMNS.items():

            paths = [
                repo_root / S9_PATHS[column].format(country=country)
                for country in COUNTRIES
            ]

            combined = prepare_regression_data(
                metric,
                paths,
                countries=COUNTRIES
            )

            row[label] = fit_text_from_regression_data(combined)
            row[label + " SE"] = fit_se_from_regression_data(combined)

        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(INTERMEDIATE / 'table_s11_results.csv', index=False)

    # ========================================================
    # 2. Display table
    # ========================================================

    display(table)

    # ========================================================
    # 3. Format LaTeX
    # ========================================================

    def latex_escape(value):
        return (
            str(value)
            .replace("\\", r"\textbackslash{}")
            .replace("&", r"\&")
            .replace("%", r"\%")
            .replace("_", r"\_")
        )

    def format_latex_coef(value):

        value = str(value)

        for stars in ["***", "**", "*"]:
            if value.endswith(stars):
                return (
                    latex_escape(value[:-len(stars)])
                    + r"$^{" + stars + "}$"
                )

        return latex_escape(value)

    policy_cols = list(S9_COLUMNS.values())

    latex_rows = []

    for _, row in table.iterrows():

        values = [latex_escape(row["Metric"]), row["Pre-decay"]]

        for col in policy_cols:
            values.append(format_latex_coef(row[col]))

        latex_rows.append(" & ".join(values) + r" \\")
        # CHANGED (2026-12-16): standard errors beneath each row.
        se_values = ["", f"({row['Pre-decay SE']:.4f})"] + [f"({row[c + ' SE']:.4f})" for c in policy_cols]
        latex_rows.append(" & ".join(se_values) + r" \\[4pt]")

    latex_body = "\n".join(latex_rows)

    column_spec = "lc" + "c" * len(policy_cols)
    header_labels = {
        "On-demand registration": r"\makecell{On-demand\\registration}",
        "Survey sweep & steady coverage": r"\makecell{Survey sweep \&\\steady coverage}",
        "Survey sweep": "Survey sweep",
    }
    k = len(policy_cols)
    header = (
        r"& Pre-Decay & \multicolumn{%d}{c}{Annual Combined Decay} \\" % k + "\n"
        + r"\cmidrule(lr){3-%d}" % (k + 2) + "\n"
        + "Evaluation Metric & Accuracy & "
        + " & ".join(header_labels.get(col, latex_escape(col)) for col in policy_cols)
        + r" \\"
    )

    latex = (
        r"""
\begin{table}[!htbp]
\centering
\footnotesize
\caption{Annual Decay in Predictive Performance Across Approaches}
\label{tab:s9}

\begin{tabular}{"""
        + column_spec
        + r"""}
\toprule
"""
        + header + "\n"
        + r"""\midrule
"""
        + latex_body
        + r"""
\bottomrule
\end{tabular}

\vspace{0.2cm}

\begin{minipage}{0.95\linewidth}
\footnotesize
\noindent\emph{Notes}: Pre-decay accuracy is the mean exclusion
error rate when model and data are both current; it is the same under all
three registration policies. The remaining columns report the estimated
annual change in predictive performance as the time since
model training and data collection increases. Regressions
are estimated separately for each approach, restricting
the sample to observations where model and data time gaps
are equal. All regressions include separate country and
evaluation-year fixed effects. Conventional OLS standard errors are used
to calculate statistical significance. Statistical
significance is denoted by *** $p<0.01$,
** $p<0.05$, and * $p<0.10$.
\end{minipage}
\end{table}
"""
    )

    # ========================================================
    # 4. Save and print LaTeX
    # ========================================================

    output_dir = Path("Tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = TABLES / 'Table_S11.tex'
    output_path.write_text(latex)

    print(latex)
    print(f"\nSaved LaTeX table to: {output_path}")

    return table

s9 = s9_table_values(repo_root=REPO_ROOT)
s9
