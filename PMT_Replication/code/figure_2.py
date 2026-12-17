"""
Figure 2: Decay of distributionally-robust methods (model decay only).

Inputs : AddressingModelDecay/<country>/<seed>.csv, Data/<country>.csv
Output : output/figures/Figure_2.pdf
Source : AddressingModelDecay.ipynb, cell 36 (savefig was commented out in the
         notebook; the paper's robust_performance_decay.pdf had no writer)
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

def simpleaxis(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D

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

metrics = {
    "R2": r"$R^2$",
    "Spearman": "Spearman",
    "EER/TER(10)": "TER(10)",
    "EER/TER(30)": "TER(30)"
}

approach_labels = {
    "Time series (lags+differences+variances)": "Time series method"
}

colors = {
    "Vanilla LASSO": "grey",
    "Multi-wave LASSO": "black",
    "GroupDRO": "indianred",
    "IRM": "darkorange",
    "Importance reweighting": "mediumseagreen",
    "Conditional shift correction": "dodgerblue",
    "Time series (lags+differences+variances)": "rebeccapurple"
}

# Vanilla LASSO dashed; all other methods solid
linestyles = {
    approach: "--" if approach == "Vanilla LASSO" else "-"
    for approach in approaches
}

results_root = "AddressingModelDecay"
n_bootstraps = 100

metric_columns = [
    f"{approach} | {metric}"
    for metric in metrics
    for approach in approaches
]

# ============================================================
# 2. Load bootstrap results
# ============================================================

dfs = []

for country in countries:

    waves = sorted(
        pd.read_csv(f"Data/{country}.csv")["Wave"]
        .dropna()
        .unique()
    )

    wave_to_year = dict(enumerate(waves))

    country_dfs = []

    for seed in range(n_bootstraps):

        path = f"{results_root}/{country}/{seed}.csv"

        if not os.path.exists(path):
            print(f"Missing file: {path}")
            continue

        df = pd.read_csv(
            path,
            usecols=[
                "Model wave",
                "Data wave",
                "Evaluation wave"
            ] + metric_columns
        )

        # Keep actual evaluation-wave observations
        df = df[
            df["Data wave"] == df["Evaluation wave"]
        ].copy()

        # ----------------------------------------------------
        # Force all methods to equal Vanilla LASSO
        # when Model wave == 0
        # ----------------------------------------------------

        first_wave = df["Model wave"] == 0

        for metric in metrics:

            vanilla_col = f"Vanilla LASSO | {metric}"

            for approach in approaches:

                if approach == "Vanilla LASSO":
                    continue

                method_col = f"{approach} | {metric}"

                df.loc[
                    first_wave,
                    method_col
                ] = df.loc[
                    first_wave,
                    vanilla_col
                ]

        # Convert wave indices to calendar years
        df["Model year"] = df["Model wave"].map(
            wave_to_year
        )

        df["Evaluation year"] = df["Evaluation wave"].map(
            wave_to_year
        )

        df["Years of decay"] = (
            df["Evaluation year"] - df["Model year"]
        )

        df = df[
            df["Years of decay"] >= 0
        ].copy()

        df["Country"] = country
        df["Bootstrap"] = seed

        country_dfs.append(df)

    if country_dfs:

        dfs.append(
            pd.concat(country_dfs, ignore_index=True)
        )

# ============================================================
# 3. Combine countries
# ============================================================

results_all = pd.concat(
    dfs,
    ignore_index=True
)

id_cols = [
    "Country",
    "Model year",
    "Evaluation year",
    "Years of decay"
]

results_all = results_all[
    id_cols + ["Bootstrap"] + metric_columns
].copy()

# ============================================================
# 4. Average across bootstrap iterations
# ============================================================

results = (
    results_all
    .groupby(
        id_cols,
        as_index=False
    )[metric_columns]
    .mean()
)

# ============================================================
# 5. Decay lines: country + evaluation-year fixed effects (as in Table 3)
# ============================================================

def estimate_linear_trend(df, outcome_col):

    tmp = df[
        ["Country", "Evaluation year", "Years of decay", outcome_col]
    ].dropna().copy()

    if (
        len(tmp) < 3
        or tmp["Years of decay"].nunique() < 2
    ):
        return None

    return fe_decay_line(
        tmp, outcome_col, gap="Years of decay",
        country_col="Country", year_col="Evaluation year", x_max=10
    )

# ============================================================
# 6. Plot the four evaluation metrics
# ============================================================

sns.set_style("white")
sns.set_context("paper", font_scale=2.0)

# Font sizes
TITLE_SIZE = 23
LABEL_SIZE = 20
TICK_SIZE = 18
LEGEND_SIZE = 18

fig, axs = plt.subplots(
    2,
    2,
    figsize=(16, 13),
    sharex=True,
    sharey=False
)

axs = axs.flatten()

x_grid = np.linspace(0, 10, 100)

for ax, (metric, metric_label) in zip(
    axs, metrics.items()
):

    for approach in approaches:

        outcome_col = f"{approach} | {metric}"

        tmp = results[
            ["Years of decay", outcome_col]
        ].dropna()

        # ----------------------------------------------------
        # Observed country-wave performance
        # ----------------------------------------------------

        ax.scatter(
            tmp["Years of decay"],
            tmp[outcome_col],
            color=colors[approach],
            s=25,
            alpha=0.30,
            edgecolors="none",
            zorder=1
        )

        # ----------------------------------------------------
        # Fixed-effects decay line
        # ----------------------------------------------------

        line = estimate_linear_trend(
            results,
            outcome_col
        )

        if line is not None:

            ax.plot(
                line["gap"],
                line["mean"],
                color=colors[approach],
                linestyle=linestyles[approach],
                linewidth=3.2,
                zorder=3,
                label=approach_labels.get(
                    approach, approach
                )
            )

    simpleaxis(ax)

    ax.set_title(
        metric_label,
        fontsize=TITLE_SIZE,
        pad=14
    )

    ax.set_xlim(0, 10)

    ax.set_xlabel(
        "Years of decay",
        fontsize=LABEL_SIZE,
        labelpad=10
    )

    ax.set_ylabel(
        metric_label,
        fontsize=LABEL_SIZE,
        labelpad=10
    )

    ax.tick_params(
        axis="both",
        labelsize=TICK_SIZE
    )

# ============================================================
# 7. Shared legend
# ============================================================

handles = [
    Line2D(
        [0], [0],
        color=colors[approach],
        linestyle=linestyles[approach],
        linewidth=3.2,
        label=approach_labels.get(
            approach, approach
        )
    )
    for approach in approaches
]

fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=3,
    frameon=False,
    fontsize=LEGEND_SIZE,
    columnspacing=1.5,
    handlelength=2.5,
    labelspacing=1.2
)

plt.tight_layout(rect=[0, 0.16, 1, 1])

# ============================================================
# 8. Save figure
# ============================================================

save_figure(plt, '2')
plt.close("all")
