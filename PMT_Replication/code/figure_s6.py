"""
Figure S6: Changes in the relationship between household characteristics and
consumption across survey waves (KDEs).

Inputs : Data/<country>.csv
Output : output/figures/Figure_S6.pdf
Source : AddressingModelDecay.ipynb, cells 1, 13
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
import numpy as np

def m(x, w):
    """Weighted Mean"""
    return np.sum(x * w) / np.sum(w)

def cov(x, y, w):
    """Weighted Covariance"""
    return np.sum(w * (x - m(x, w)) * (y - m(y, w))) / np.sum(w)

def weighted_corr(x, y, w):
    """Weighted Correlation"""
    return cov(x, y, w) / np.sqrt(cov(x, x, w) * cov(y, y, w))

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# Configuration
# ============================================================

countries = [
    "Ethiopia",
    "Ghana",
    "Nigeria",
    "Peru",
    "Tanzania",
    "Uganda"
]

outcome = "Per Capita Consumption"
wave_col = "Wave"

# Columns that should never be considered candidate binary variables
extras = [
    "hhid",
    "Weight",
    "Wave",
    "capita",
    "descriminator"
]

# Same pastel palette used in the earlier Sankey plots
wave_palette = [
    "#C7B4E7",  # violet
    "#AEC6E8",  # blue
    "#B2DFDB",  # green
    "#FFE0B2",  # orange
    "#F4B1AC"   # red
]


# ============================================================
# Helper: identify binary variables
# ============================================================

def find_binary_variables(df, exclude=None):
    """
    Identify variables whose nonmissing observed values are exactly 0 and 1.

    Parameters
    ----------
    df : pandas.DataFrame
        Country-level dataset.

    exclude : list, optional
        Columns that should not be considered.

    Returns
    -------
    list
        Names of binary variables.
    """
    if exclude is None:
        exclude = []

    binary_variables = []

    for column in df.columns:

        if column in exclude:
            continue

        values = (
            pd.to_numeric(df[column], errors="coerce")
            .dropna()
            .unique()
        )

        # Require both 0 and 1 to appear somewhere in the full dataset
        if len(values) == 2 and set(values) == {0, 1}:
            binary_variables.append(column)

    return binary_variables


# ============================================================
# Calculate wave-specific correlations and select variables
# ============================================================

def select_largest_range_binary_correlations(
    df,
    outcome="Per Capita Consumption",
    wave="Wave",
    extras=None,
    n_variables=4,
    log_outcome=True,
    min_observations=10
):
    """
    Select binary variables with the largest difference in their correlations
    with consumption across any pair of survey waves.

    For each binary variable, the selection statistic is:

        max correlation across waves - min correlation across waves

    This is equivalent to the largest absolute difference in signed
    correlation across every possible pair of waves.

    For example, if a variable has correlations:

        wave 1: -0.30
        wave 2: -0.10
        wave 3:  0.25

    then its largest correlation difference is:

        0.25 - (-0.30) = 0.55

    Parameters
    ----------
    df : pandas.DataFrame
        Country-level dataset.

    outcome : str
        Consumption outcome column.

    wave : str
        Survey-wave column.

    extras : list, optional
        Columns that should not be considered candidate binary variables.

    n_variables : int
        Number of variables to select.

    log_outcome : bool
        Whether to calculate correlations using log consumption.

    min_observations : int
        Minimum number of valid observations required to calculate a
        wave-specific correlation.

    Returns
    -------
    selected_variables : list
        Selected binary variables, ordered from largest to smallest
        correlation difference.

    correlation_ranges : pandas.DataFrame
        Variable-level selection statistics.

    correlations : pandas.DataFrame
        Wave-specific correlations for all candidate binary variables.
    """
    if extras is None:
        extras = []

    excluded_columns = list(set(extras + [outcome, wave]))

    binary_variables = find_binary_variables(
        df=df,
        exclude=excluded_columns
    )

    correlation_results = []

    for wave_value, wave_df in df.groupby(wave):

        y = pd.to_numeric(
            wave_df[outcome],
            errors="coerce"
        )

        if log_outcome:
            # Nonpositive consumption cannot be logged
            y = np.log(y.where(y > 0))

        for variable in binary_variables:

            x = pd.to_numeric(
                wave_df[variable],
                errors="coerce"
            )

            valid = (
                x.notna()
                & y.notna()
                & np.isfinite(x)
                & np.isfinite(y)
            )

            n_valid = valid.sum()

            # Correlation is undefined when either variable has no variation
            if (
                n_valid < min_observations
                or x.loc[valid].nunique() < 2
                or y.loc[valid].nunique() < 2
            ):
                correlation = np.nan

            else:
                correlation = np.corrcoef(
                    x.loc[valid],
                    y.loc[valid]
                )[0, 1]

            correlation_results.append({
                "Feature": variable,
                "Wave": wave_value,
                "Correlation": correlation,
                "N": n_valid
            })

    correlations = pd.DataFrame(correlation_results)

    correlation_ranges = (
        correlations
        .groupby("Feature", as_index=False)
        .agg(
            Minimum_correlation=("Correlation", "min"),
            Maximum_correlation=("Correlation", "max"),
            Waves_observed=("Correlation", "count")
        )
    )

    correlation_ranges["Largest_correlation_difference"] = (
        correlation_ranges["Maximum_correlation"]
        - correlation_ranges["Minimum_correlation"]
    )

    # At least two valid wave-specific correlations are needed
    correlation_ranges = (
        correlation_ranges[
            correlation_ranges["Waves_observed"] >= 2
        ]
        .sort_values(
            "Largest_correlation_difference",
            ascending=False
        )
        .reset_index(drop=True)
    )

    selected_variables = (
        correlation_ranges
        .head(n_variables)["Feature"]
        .tolist()
    )

    return (
        selected_variables,
        correlation_ranges,
        correlations
    )


# ============================================================
# Create the figure
# ============================================================

fig, axes = plt.subplots(
    nrows=len(countries),
    ncols=6,
    figsize=(22, 4.2 * len(countries)),
    sharex=False,
    sharey=False,
    squeeze=False
)

# Save the selected variables and correlation results for inspection
selected_variables_by_country = {}
correlation_ranges_by_country = {}
wave_correlations_by_country = {}


for row, country in enumerate(countries):

    print(country)

    # --------------------------------------------------------
    # Read country data
    # --------------------------------------------------------

    df_country = pd.read_csv(
        f"Data/{country}.csv"
    )

    # Ensure wave values are plotted in their proper order
    waves = sorted(
        df_country[wave_col]
        .dropna()
        .unique()
    )

    # --------------------------------------------------------
    # Select four binary variables
    # --------------------------------------------------------

    (
        selected_variables,
        correlation_ranges,
        correlations
    ) = select_largest_range_binary_correlations(
        df=df_country,
        outcome=outcome,
        wave=wave_col,
        extras=extras,
        n_variables=6,
        log_outcome=True,
        min_observations=10
    )

    selected_variables_by_country[country] = selected_variables
    correlation_ranges_by_country[country] = correlation_ranges
    wave_correlations_by_country[country] = correlations

    print("Selected variables:", selected_variables)

    # --------------------------------------------------------
    # Make the four country-level subplots
    # --------------------------------------------------------

    for col in range(6):

        ax = axes[row, col]

        # Handle a country with fewer than four usable binary variables
        if col >= len(selected_variables):
            ax.axis("off")
            continue

        variable = selected_variables[col]

        # Statistics used in the subplot title
        variable_stats = correlation_ranges.loc[
            correlation_ranges["Feature"] == variable
        ].iloc[0]

        largest_difference = variable_stats[
            "Largest_correlation_difference"
        ]

        minimum_correlation = variable_stats[
            "Minimum_correlation"
        ]

        maximum_correlation = variable_stats[
            "Maximum_correlation"
        ]

        # ----------------------------------------------------
        # Plot one KDE for each wave
        # ----------------------------------------------------

        for wave_number, wave_value in enumerate(waves):

            consumption = pd.to_numeric(
                df_country.loc[
                    (df_country[wave_col] == wave_value)
                    & (
                        pd.to_numeric(
                            df_country[variable],
                            errors="coerce"
                        ) == 1
                    ),
                    outcome
                ],
                errors="coerce"
            )

            consumption = consumption[
                consumption.notna()
                & np.isfinite(consumption)
                & (consumption > 0)
            ]

            # Use log consumption to match the correlations used
            # when selecting the variables
            log_consumption = np.log(consumption)

            # KDE requires at least two distinct observations
            if (
                len(log_consumption) >= 2
                and log_consumption.nunique() >= 2
            ):
                sns.kdeplot(
                    x=log_consumption,
                    ax=ax,
                    color=wave_palette[
                        wave_number % len(wave_palette)
                    ],
                    linewidth=2.2,
                    fill=False,
                    common_norm=False,
                    label=str(wave_value)
                )

        # ----------------------------------------------------
        # Format subplot
        # ----------------------------------------------------

        if variable == 'Landline phone':
            variable = 'Phone'
            
        ax.set_title(
            f"{variable}\n"
            f"Maximum Δr = {largest_difference:.3f} "
            f"({minimum_correlation:.3f} to "
            f"{maximum_correlation:.3f})",
            fontsize=11
        )

        # Country label appears on the first plot in each row
        if col == 0:
            ax.set_ylabel(
                f"{country}\nDensity",
                fontsize=11,
                fontweight="bold"
            )
        else:
            ax.set_ylabel("Density")

        # Only label x axes on the bottom row
        if row == len(countries) - 1:
            ax.set_xlabel(
                "Log per-capita consumption",
                fontsize=10
            )
        else:
            ax.set_xlabel("")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.tick_params(
            axis="both",
            labelsize=9
        )

        # Keep only one legend per country row
        if col == 3:
            handles, labels = ax.get_legend_handles_labels()

            if len(handles) > 0:
                ax.legend(
                    handles=handles,
                    labels=labels,
                    title="Survey wave",
                    frameon=False,
                    fontsize=9,
                    title_fontsize=9,
                    loc="best"
                )
        else:
            legend = ax.get_legend()

            if legend is not None:
                legend.remove()


# ============================================================
# Overall figure formatting
# ============================================================

fig.suptitle(
    "Consumption distributions for binary characteristics "
    "with the largest changes in correlation across waves",
    fontsize=20,
    y=1.005
)

plt.tight_layout()

# ------------------------------------------------------------
# Save figure
# ------------------------------------------------------------

fig.savefig(
    FIGURES / 'Figure_S6.pdf',
    dpi=300,
    bbox_inches="tight"
)
plt.close("all")
