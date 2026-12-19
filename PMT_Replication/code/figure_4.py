"""
Figure 4: Utility impacts and utility-optimizing update parameters.

CHANGED (2026-12-18): third column, each policy's percent improvement in
utility impact over the status quo (100 * (utility / status quo - 1)).

Inputs : output/intermediate/policy_utility.csv  (run policy_simulation.py first)
Output : output/figures/Figure_4.pdf
Source : TargetedReassessment.ipynb, cell 19
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
import pandas as pd

utility = pd.read_csv(INTERMEDIATE / 'policy_utility.csv')

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D

# ============================================================
# 1. Styling
# ============================================================

sns.set(style="white", context="paper")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "axes.linewidth": 0.8,
    "savefig.dpi": 400,
})

colors = {
    "standard": "#418A75",
    "targeted": "#D5A13B",
    "multiwave": "#B65C59",
    "status_quo": "#90959B",
}

labels = {
    "standard": "Optimal full-sweep policy",
    "targeted": "Selective reassessment",
    "multiwave": "Selective reassessment + multi-wave training",
    "status_quo": "Status quo",
}

strategies = {
    "standard": {
        "utility": "utility_naive",
        "model": "Model refresh naive",
        "data": "Data refresh naive",
    },
    "targeted": {
        "utility": "utility_targeted",
        "model": "Model refresh targeted",
        "data": "Data refresh targeted",
        "share": "refresh share targeted",
    },
    "multiwave": {
        "utility": "utility_multiwave",
        "model": "Model refresh multiwave",
        "data": "Data refresh multiwave",
        "share": "refresh share multiwave",
    },
}

coverages = [10, 30]

# CHANGED (2026-12-18): budgets from $100 per household screened (was $10);
# every Table 4 program is above $100.
MIN_BUDGET = 100
MAX_BUDGET = 500

# Visual offsets, in axis units
UTILITY_OFFSET_FRACTION = 0.006

MODEL_OFFSET = 0.12
DATA_OFFSET = 0.12
SHARE_OFFSET = 0.012

# ============================================================
# 2. Axis formatting
# ============================================================

def simpleaxis(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8BDC2")
    ax.spines["bottom"].set_color("#B8BDC2")

    ax.tick_params(
        axis="both",
        which="both",
        length=3,
        width=0.7,
        color="#9CA3AA",
        labelcolor="#444B52",
    )

    if grid:
        ax.grid(
            axis="y",
            color="#E8EAED",
            linewidth=0.7,
            zorder=0,
        )
        ax.set_axisbelow(True)


def plot_step(ax, x, y, color, offset=0, **kwargs):
    """Plot optimal policies as piecewise-constant step functions."""
    ax.step(
        x,
        np.asarray(y, dtype=float) + offset,
        where="mid",
        color=color,
        linewidth=2.0,
        alpha=0.95,
        solid_capstyle="butt",
        zorder=3,
        **kwargs,
    )


# ============================================================
# 3. Figure layout
# ============================================================

fig = plt.figure(figsize=(22, 10))

outer_grid = GridSpec(
    nrows=len(coverages),
    ncols=3,
    figure=fig,
    width_ratios=[1.0, 1.15, 1.15],
    wspace=0.30,
    hspace=0.40,
)

utility_axes = []
improvement_axes = []
model_axes = []
data_axes = []
share_axes = []

# ============================================================
# 4. Plot by coverage
# ============================================================

for i, coverage in enumerate(coverages):

    df = (
        utility.loc[(utility["Coverage"] == coverage)
                    & (utility["Benefit"] >= MIN_BUDGET)
                    & (utility["Benefit"] <= MAX_BUDGET)]
        .dropna(subset=["Benefit"])
        .sort_values("Benefit")
        .copy()
    )

    x = df["Benefit"].to_numpy(dtype=float)

    # --------------------------------------------------------
    # Left: three stacked policy panels
    # --------------------------------------------------------

    left_grid = GridSpecFromSubplotSpec(
        3,
        1,
        subplot_spec=outer_grid[i, 0],
        hspace=0.38,
    )

    ax_m = fig.add_subplot(
        left_grid[0],
        sharex=model_axes[0] if i > 0 else None,
    )

    ax_d = fig.add_subplot(
        left_grid[1],
        sharex=data_axes[0] if i > 0 else None,
    )

    ax_s = fig.add_subplot(
        left_grid[2],
        sharex=share_axes[0] if i > 0 else None,
    )

    model_axes.append(ax_m)
    data_axes.append(ax_d)
    share_axes.append(ax_s)

    # --------------------------------------------------------
    # Right: utility impact
    # --------------------------------------------------------

    ax_u = fig.add_subplot(
        outer_grid[i, 1],
        sharex=utility_axes[0] if i > 0 else None,
    )

    utility_axes.append(ax_u)

    # --------------------------------------------------------
    # Third column: improvement over the status quo
    # --------------------------------------------------------

    ax_g = fig.add_subplot(
        outer_grid[i, 2],
        sharex=improvement_axes[0] if i > 0 else None,
    )

    improvement_axes.append(ax_g)

    status_quo = df["utility_status_quo"].to_numpy(dtype=float)

    ax_g.axhline(
        0,
        color=colors["status_quo"],
        linewidth=1.8,
        linestyle=(0, (4, 3)),
        alpha=0.85,
        zorder=2,
    )

    for strategy, config in strategies.items():
        ax_g.plot(
            x,
            100 * (df[config["utility"]].to_numpy(dtype=float) / status_quo - 1),
            color=colors[strategy],
            linewidth=2.6,
            alpha=0.96,
            solid_capstyle="round",
            zorder=4,
        )

    # --------------------------------------------------------
    # Utility curves
    # --------------------------------------------------------

    utility_columns = [
        "utility_naive",
        "utility_targeted",
        "utility_multiwave",
    ]

    utility_range = (
        df[utility_columns].max().max()
        - df[utility_columns].min().min()
    )

    utility_offset = (
        UTILITY_OFFSET_FRACTION * utility_range
    )

    utility_offsets = {
        "standard": -utility_offset,
        "targeted": 0,
        "multiwave": utility_offset,
    }

    # Status quo: thin dashed reference line
    ax_u.plot(
        x,
        df["utility_status_quo"].to_numpy(dtype=float),
        color=colors["status_quo"],
        linewidth=1.8,
        linestyle=(0, (4, 3)),
        alpha=0.85,
        zorder=2,
    )

    for strategy, config in strategies.items():

        ax_u.plot(
            x,
            # CHANGED (2026-12-16): true values, no display offset. The
            # offset (0.6% of the axis range) exceeded the real gap at 30%
            # coverage and drew multi-wave above selective alone, where it is
            # slightly below.
            df[config["utility"]].to_numpy(),
            color=colors[strategy],
            linewidth=2.6,
            alpha=0.96,
            solid_capstyle="round",
            zorder=4,
        )

    # --------------------------------------------------------
    # Optimal policy step plots
    # --------------------------------------------------------

    policy_offsets = {
        "standard": -1,
        "targeted": 0,
        "multiwave": 1,
    }

    for strategy, config in strategies.items():

        direction = policy_offsets[strategy]

        # Model refresh interval
        plot_step(
            ax_m,
            x,
            df[config["model"]],
            colors[strategy],
            offset=direction * MODEL_OFFSET,
        )

        # Data refresh interval
        plot_step(
            ax_d,
            x,
            df[config["data"]],
            colors[strategy],
            offset=direction * DATA_OFFSET,
        )

        # Reassessment share
        if strategy == "standard":
            refresh_values = np.ones(len(df))
        else:
            refresh_values = df[
                config["share"]
            ].to_numpy(dtype=float)

        plot_step(
            ax_s,
            x,
            refresh_values,
            colors[strategy],
            offset=direction * SHARE_OFFSET,
        )

    # --------------------------------------------------------
    # Format axes
    # --------------------------------------------------------

    for ax in [ax_u, ax_g, ax_m, ax_d, ax_s]:
        simpleaxis(ax)
        ax.set_xlim(MIN_BUDGET, MAX_BUDGET)

    ax_g.yaxis.set_major_formatter(
        PercentFormatter(xmax=100, decimals=0)
    )
    ax_g.set_ylim(bottom=min(0, ax_g.get_ylim()[0]))

    ax_u.yaxis.set_major_formatter(
        PercentFormatter(xmax=1, decimals=0)
    )

    ax_s.yaxis.set_major_formatter(
        PercentFormatter(xmax=1, decimals=0)
    )

    ax_m.yaxis.set_major_locator(
        MaxNLocator(integer=True, nbins=4)
    )

    ax_d.yaxis.set_major_locator(
        MaxNLocator(integer=True, nbins=4)
    )

    # Model refresh interval (years)
    ax_m.set_ylim(0, 10)
    ax_m.set_yticks([0, 2, 4, 6, 8, 10])

    # Data refresh interval (years)
    ax_d.set_ylim(0, 10)
    ax_d.set_yticks([0, 2, 4, 6, 8, 10])

    # Share of data updated (0–100%)
    ax_s.set_ylim(0, 1)
    ax_s.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

    # --------------------------------------------------------
    # Row heading
    # --------------------------------------------------------

    ax_m.text(
        0.0,
        1.25,
        f"{coverage}% coverage",
        transform=ax_m.transAxes,
        fontsize=15,
        fontweight="bold",
        color="#252B30",
        ha="left",
        va="bottom",
    )

    # --------------------------------------------------------
    # Axis labels
    # --------------------------------------------------------

    ax_u.set_ylabel(
        "Utility impact",
        fontweight="medium",
    )

    ax_g.set_ylabel(
        "Improvement over status quo",
        fontweight="medium",
    )

    ax_m.set_ylabel(
        "Model refresh\n(years)",
        fontsize=10,
    )

    ax_d.set_ylabel(
        "Data refresh\n(years)",
        fontsize=10,
    )

    ax_s.set_ylabel(
        "Reassessed\nshare",
        fontsize=10,
    )

    # X-axis labels only on bottom row
    if i == len(coverages) - 1:

        ax_u.set_xlabel(
            "Annual budget per household screened",
            labelpad=10,
        )

        ax_g.set_xlabel(
            "Annual budget per household screened",
            labelpad=10,
        )

        ax_s.set_xlabel(
            "Annual budget per household screened",
            labelpad=10,
        )

    else:
        ax_u.tick_params(labelbottom=False)
        ax_g.tick_params(labelbottom=False)
        ax_m.tick_params(labelbottom=False)
        ax_d.tick_params(labelbottom=False)
        ax_s.tick_params(labelbottom=False)

    # Hide x labels on top two left mini-panels
    ax_m.tick_params(labelbottom=False)
    ax_d.tick_params(labelbottom=False)

    # Set consistent budget ticks
    for ax in [ax_u, ax_g, ax_m, ax_d, ax_s]:
        ax.set_xticks([100, 200, 300, 400, 500])

# ============================================================
# 5. Column headings
# ============================================================

fig.subplots_adjust(
    top=0.88,
    bottom=0.15,
    left=0.10,
    right=0.96,
)

left_pos = model_axes[0].get_position()
right_pos = utility_axes[0].get_position()
third_pos = improvement_axes[0].get_position()

fig.text(
    (left_pos.x0 + left_pos.x1) / 2,
    0.95,
    "Optimal reassessment policy",
    fontsize=17,
    fontweight="bold",
    ha="center",
    color="#252B30",
)

fig.text(
    (right_pos.x0 + right_pos.x1) / 2,
    0.95,
    "Utility under alternative reassessment policies",
    fontsize=17,
    fontweight="bold",
    ha="center",
    color="#252B30",
)

fig.text(
    (third_pos.x0 + third_pos.x1) / 2,
    0.95,
    "Improvement over the status quo",
    fontsize=17,
    fontweight="bold",
    ha="center",
    color="#252B30",
)

# ============================================================
# 6. Shared legend at bottom
# ============================================================

legend_handles = [
    Line2D(
        [0], [0],
        color=colors[strategy],
        linewidth=2.8 if strategy != "status_quo" else 1.8,
        linestyle="--" if strategy == "status_quo" else "-",
        label=labels[strategy],
    )
    for strategy in [
        "standard",
        "targeted",
        "multiwave",
        "status_quo",
    ]
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.025),
    ncol=4,
    frameon=False,
    fontsize=12,
    columnspacing=2.0,
    handlelength=2.5,
)

# ============================================================
# 7. Save
# ============================================================

Path("Figures").mkdir(exist_ok=True)

plt.savefig(
    FIGURES / 'Figure_4.pdf',
    dpi=400,
    bbox_inches="tight",
    facecolor="white",
)
plt.close("all")
