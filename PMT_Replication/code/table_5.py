"""
Table 5: Do distributionally-robust models reduce model drift?

Inputs : AddressingModelDecay/<country>/<seed>.csv  (100 bootstraps, server run)
         Data/<country>.csv                          (wave lists)
Output : output/tables/Table_5.tex  (+ Table_5.csv)
Source : AddressingModelDecay.ipynb, cell 38
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import os
import numpy as np
import pandas as pd
from scipy import stats

# ============================================================
# 1. Settings
# ============================================================

countries = [
    "Ethiopia",
    "Ghana",
    "Nigeria",
    "Peru",
    "Tanzania",
    "Uganda"
]

approaches = [
    "Vanilla LASSO",
    "Multi-wave LASSO",
    "GroupDRO",
    "IRM",
    "Importance reweighting",
    "Conditional shift correction",
    "Time series (lags+differences+variances)"
]

reference_method = "Vanilla LASSO"

metrics = {
    "R2": r"$R^2$",
    "Spearman": "Spearman",
    "EER/TER(10)": "TER(10)",
    "EER/TER(30)": "TER(30)"
}

horizon_order = [
    "Same year",
    "1–3 years",
    "4–6 years",
    "7+ years"
]

approach_labels = {
    "Vanilla LASSO": "Vanilla LASSO",
    "Multi-wave LASSO": "Multi-wave LASSO",
    "GroupDRO": "GroupDRO",
    "IRM": "IRM",
    "Importance reweighting": "Importance reweighting",
    "Conditional shift correction": "Conditional shift correction",
    "Time series (lags+differences+variances)": "Time series method"
}

# Shorter column headings for LaTeX
latex_labels = {
    "Vanilla LASSO": r"\makecell{Vanilla\\LASSO}",
    "Multi-wave LASSO": r"\makecell{Multi-wave\\LASSO}",
    "GroupDRO": "GroupDRO",
    "IRM": "IRM",
    "Importance reweighting": r"\makecell{Importance\\reweighting}",
    "Conditional shift correction": r"\makecell{Conditional shift\\correction}",
    "Time series (lags+differences+variances)":
        r"\makecell{Time series\\method}"
}

results_root = "AddressingModelDecay"
n_bootstraps = 100



metric_columns = [
    f"{approach} | {metric}"
    for metric in metrics
    for approach in approaches
]

# ============================================================
# 2. Load raw results
# ============================================================

all_results = []

for country in countries:

    waves = sorted(
        pd.read_csv(f"Data/{country}.csv")["Wave"]
        .dropna()
        .unique()
    )

    wave_to_year = dict(enumerate(waves))

    for seed in range(n_bootstraps):

        path = f"{results_root}/{country}/{seed}.csv"

        if not os.path.exists(path):
            print(f"Missing file: {path}")
            continue

        d = pd.read_csv(
            path,
            usecols=[
                "Model wave",
                "Data wave",
                "Evaluation wave"
            ] + metric_columns
        )

        # Keep actual evaluation-wave observations
        d = d[
            d["Data wave"] == d["Evaluation wave"]
        ].copy()

        # Include all training waves, including Model wave == 0

        # Force all methods to equal Vanilla LASSO
        # when Model wave == 0, consistent with figure

        first_wave = d["Model wave"] == 0

        for metric in metrics:

            vanilla_col = f"Vanilla LASSO | {metric}"

            for approach in approaches:

                if approach == "Vanilla LASSO":
                    continue

                method_col = f"{approach} | {metric}"

                d.loc[
                    first_wave,
                    method_col
                ] = d.loc[
                    first_wave,
                    vanilla_col
                ]

        # Convert wave indices to calendar years
        d["Model year"] = d["Model wave"].map(
            wave_to_year
        )

        d["Evaluation year"] = d["Evaluation wave"].map(
            wave_to_year
        )

        d["Years elapsed"] = (
            d["Evaluation year"] - d["Model year"]
        )

        d = d[
            d["Years elapsed"] >= 0
        ].copy()

        d["Country"] = country
        d["Bootstrap"] = seed

        all_results.append(d)

raw_df = pd.concat(
    all_results,
    ignore_index=True
)

# ============================================================
# 3. Define evaluation horizons
# ============================================================

d = raw_df.copy()

d["Horizon"] = pd.cut(
    d["Years elapsed"],
    bins=[-0.001, 0, 3, 6, np.inf],
    labels=horizon_order
)

d = d[
    d["Horizon"].notna()
].copy()

# ============================================================
# 4. Construct raw performance observations
# ============================================================

all_performance = []

for metric in metrics:

    for approach in approaches:

        temp = d[
            [
                "Country",
                "Bootstrap",
                "Model wave",
                "Evaluation wave",
                "Horizon"
            ]
        ].copy()

        temp["Metric"] = metric
        temp["Approach"] = approach

        temp["Performance"] = d[
            f"{approach} | {metric}"
        ]

        all_performance.append(temp)

long_df = pd.concat(
    all_performance,
    ignore_index=True
)

long_df = long_df.replace(
    [np.inf, -np.inf], np.nan
).dropna(subset=["Performance"])

# ============================================================
# 5. Average across country-wave observations
#    within each bootstrap and horizon
# ============================================================

wave_means = (
    long_df.groupby(
        [
            "Bootstrap",
            "Country",
            "Model wave",
            "Evaluation wave",
            "Metric",
            "Horizon",
            "Approach"
        ],
        observed=True,
        as_index=False
    )["Performance"]
    .mean()
)

bootstrap_means = (
    wave_means.groupby(
        [
            "Bootstrap",
            "Metric",
            "Approach",
            "Horizon"
        ],
        observed=True,
        as_index=False
    )["Performance"]
    .mean()
)

# ============================================================
# 6. Calculate means and bootstrap standard errors
# ============================================================

results = (
    bootstrap_means.groupby(
        ["Metric", "Approach", "Horizon"],
        observed=True
    )["Performance"]
    .agg(
        Mean="mean",
        SE=lambda x: x.std(ddof=1),
        N="count"
    )
    .reset_index()
)

# ============================================================
# 7. Paired significance tests vs Vanilla LASSO
# ============================================================

reference = (
    bootstrap_means[
        bootstrap_means["Approach"] == reference_method
    ][
        ["Bootstrap", "Metric", "Horizon", "Performance"]
    ]
    .rename(columns={
        "Performance": "Reference performance"
    })
)

paired = bootstrap_means.merge(
    reference,
    on=["Bootstrap", "Metric", "Horizon"],
    how="inner",
    validate="many_to_one"
)

paired["Difference vs reference"] = (
    paired["Performance"] -
    paired["Reference performance"]
)

def bootstrap_test(x):

    x = x.dropna().to_numpy()

    if len(x) < 2:
        return pd.Series({
            "Difference vs reference": np.nan,
            "p": np.nan
        })

    mean = x.mean()
    se = x.std(ddof=1)

    if se == 0:
        p = 0.0 if mean != 0 else 1.0
    else:
        p = 2 * stats.norm.sf(abs(mean / se))

    return pd.Series({
        "Difference vs reference": mean,
        "p": p
    })

tests = (
    paired.groupby(
        ["Metric", "Approach", "Horizon"],
        observed=True
    )["Difference vs reference"]
    .apply(bootstrap_test)
    .unstack()
    .reset_index()
)

results = results.merge(
    tests,
    on=["Metric", "Approach", "Horizon"],
    how="left"
)

results.loc[
    results["Approach"] == reference_method,
    "p"
] = np.nan

# ============================================================
# 8. Significance stars only for improvements
# ============================================================

def stars(p, difference, metric):

    if pd.isna(p) or pd.isna(difference):
        return ""

    # Higher R2 and Spearman = better
    # Lower TER = better
    if metric in ["R2", "Spearman"]:
        better = difference > 0
    else:
        better = difference < 0

    if not better:
        return ""

    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"

    return ""

results["Stars"] = results.apply(
    lambda r: stars(
        r["p"],
        r["Difference vs reference"],
        r["Metric"]
    ),
    axis=1
)

results["Cell"] = results.apply(
    lambda r: (
        f'{r["Mean"]:.3f}{r["Stars"]}\n'
        f'({r["SE"]:.3f})'
    ) if pd.notna(r["Mean"]) else "",
    axis=1
)

# ============================================================
# 9. Display tables in Python
#    Rows = horizons, columns = methods
# ============================================================

tables = {}

for metric, metric_label in metrics.items():

    metric_results = results[
        results["Metric"] == metric
    ]

    table = metric_results.pivot(
        index="Horizon",
        columns="Approach",
        values="Cell"
    )

    table = table.reindex(
        index=horizon_order,
        columns=approaches
    )

    table = table.rename(
        columns=approach_labels
    )

    tables[metric] = table

    print(f"\n{metric_label}")
    display(table)

# ============================================================
# 10. Export combined CSV
# ============================================================

combined_table = pd.concat(
    {
        metrics[metric]: tables[metric]
        for metric in metrics
    },
    names=["Metric", "Horizon"]
)

combined_table.to_csv(
    TABLES / "Table_5.csv"
)

# ============================================================
# 11. Export three-panel LaTeX table
# ============================================================

latex = [
    r"\begin{table}[!htbp]",
    r"\centering",
    r"\scriptsize",
    r"\caption{Predictive Performance Across Evaluation Horizons}",
    r"\label{tab:performance_by_horizon}",
    r"\begin{tabular}{lccccccc}",
    r"\toprule",
    "Evaluation gap & " +
    " & ".join(
        latex_labels[a] for a in approaches
    ) + r" \\",
    r"\midrule"
]

for metric_idx, (metric, metric_label) in enumerate(
    metrics.items()
):

    # Panel heading
    latex.append(
        rf"\multicolumn{{8}}{{l}}{{\textbf{{{metric_label}}}}} \\"
    )

    latex.append(r"\addlinespace[4pt]")

    for horizon in horizon_order:

        row = results[
            (results["Metric"] == metric) &
            (results["Horizon"] == horizon)
        ]

        coefficients = []
        standard_errors = []

        for approach in approaches:

            cell = row[
                row["Approach"] == approach
            ]

            if cell.empty or pd.isna(cell.iloc[0]["Mean"]):
                coefficients.append("")
                standard_errors.append("")
                continue

            r = cell.iloc[0]

            coefficient = f'{r["Mean"]:.3f}'

            if r["Stars"]:
                coefficient += rf'$^{{{r["Stars"]}}}$'

            coefficients.append(coefficient)

            standard_errors.append(
                f'({r["SE"]:.3f})'
            )

        # Mean performance
        latex.append(
            horizon.replace("–", "--") + " & " +
            " & ".join(coefficients) + r" \\"
        )

        # Bootstrap SEs
        latex.append(
            " & " +
            " & ".join(standard_errors) + r" \\"
        )

        latex.append(r"\addlinespace[5pt]")

    # Separator between panels
    if metric_idx < len(metrics) - 1:
        latex.append(r"\midrule")

latex.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\vspace{0.2cm}",
    r"\begin{minipage}{0.95\textwidth}",
    r"\footnotesize",
    r"\textit{Notes:} Table isolates the effect of model drift by "
    r"evaluating performance in wave $w_k$ with covariates from $w_k$ "
    r"but a model trained using data from an earlier wave $w_i$. "
    r"Entries report mean predictive "
    r"performance across country-wave observations, "
    r"grouped by the number of years between model "
    r"training and evaluation. "
    r"All country-wave observations receive equal weight. "
    r"Higher values indicate better performance for "
    r"R$^2$ and Spearman, while lower values indicate "
    r"better performance for TER(10) and TER(30). "
    r"Standard errors in parentheses are bootstrap "
    r"standard deviations. "
    r"Significance stars indicate that a method "
    r"significantly outperforms Vanilla LASSO, based "
    r"on paired bootstrap comparisons and two-sided tests. "
    r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$. "
    r"All training waves are included. "
    r"For models trained on the first survey wave, "
    r"all methods are assigned the Vanilla LASSO performance.",
    r"\end{minipage}",
    r"\end{table}"
])

latex_string = "\n".join(latex)

with open(
    TABLES / "Table_5.tex",
    "w"
) as f:
    f.write(latex_string)

print("\nLaTeX table:")
print(latex_string)
