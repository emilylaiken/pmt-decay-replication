"""
Figure S5: Persistence in changes in PMT variable correlations across survey
waves (alluvial diagrams).

Inputs : Data/<country>.csv
Output : output/figures/Figure_S5.pdf (and .png)
Source : AddressingModelDecay.ipynb, cells 1, 4, 9, 10
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def m(x, w):
    """Weighted Mean"""
    return np.sum(x * w) / np.sum(w)

def cov(x, y, w):
    """Weighted Covariance"""
    return np.sum(w * (x - m(x, w)) * (y - m(y, w))) / np.sum(w)

def weighted_corr(x, y, w):
    """Weighted Correlation"""
    return cov(x, y, w) / np.sqrt(cov(x, x, w) * cov(y, y, w))

def calculate_wave_correlations(df, outcome="Per Capita Consumption", wave="Wave",
                                extras=None, absolute=True, log_outcome=True, n_groups=5):

    if extras is None:
        extras = ["hhid", "Weight", wave, "capita"]

    features = [c for c in df.columns if c not in extras + [outcome]]
    results = []

    for wave_value, wave_df in df.groupby(wave):
        y = np.log(wave_df[outcome]) if log_outcome else wave_df[outcome]

        for feature in features:
            x = wave_df[feature]
            valid = x.notna() & y.notna()

            if valid.sum() < 2 or x[valid].nunique() <= 1:
                corr = np.nan
            else:
                corr = np.corrcoef(
                    x[valid].astype(float),
                    y[valid].astype(float)
                )[0, 1]

            results.append([wave_value, feature, corr])

    correlations = pd.DataFrame(
        results,
        columns=[wave, "Feature", "Correlation"]
    )

    correlations["Correlation strength"] = (
        correlations["Correlation"].abs()
        if absolute
        else correlations["Correlation"]
    )

    correlations["Correlation group"] = (
        correlations.groupby(wave)["Correlation strength"]
                    .transform(
                        lambda x: pd.qcut(
                            x.rank(method="first"),
                            q=n_groups,
                            labels=range(1, n_groups + 1)
                        )
                    )
                    .astype("Int64")
    )

    return correlations

def calculate_correlation_changes(
    df,
    outcome="Per Capita Consumption",
    wave="Wave",
    extras=None,
    log_outcome=True,
    n_groups=5
):
    """
    Calculate each variable's absolute change in correlation magnitude
    between consecutive waves:

        abs(abs(corr_{t+1}) - abs(corr_t))

    Each row in the output represents one variable in one consecutive-wave
    interval.
    """

    correlations = calculate_wave_correlations(
        df=df,
        outcome=outcome,
        wave=wave,
        extras=extras,
        absolute=True,
        log_outcome=log_outcome,
        n_groups=n_groups
    )

    waves = sorted(correlations[wave].dropna().unique())
    change_dfs = []

    for interval_number, (wave1, wave2) in enumerate(
        zip(waves[:-1], waves[1:])
    ):
        corr1 = (
            correlations.loc[
                correlations[wave] == wave1,
                ["Feature", "Correlation"]
            ]
            .rename(columns={"Correlation": "Correlation t"})
        )

        corr2 = (
            correlations.loc[
                correlations[wave] == wave2,
                ["Feature", "Correlation"]
            ]
            .rename(columns={"Correlation": "Correlation t+1"})
        )

        change_df = corr1.merge(corr2, on="Feature", how="inner")

        change_df["Absolute magnitude change"] = (
            change_df["Correlation t+1"].abs()
            - change_df["Correlation t"].abs()
        ).abs()

        change_df["Interval number"] = interval_number
        change_df["Wave t"] = wave1
        change_df["Wave t+1"] = wave2
        change_df["Interval"] = f"{wave1} → {wave2}"

        change_dfs.append(change_df)

    changes = pd.concat(change_dfs, ignore_index=True)

    # Assign quintiles separately within each wave interval.
    changes["Change group"] = (
        changes.groupby("Interval number")["Absolute magnitude change"]
        .transform(
            lambda x: pd.qcut(
                x.rank(method="first"),
                q=n_groups,
                labels=range(1, n_groups + 1)
            )
        )
        .astype("Int64")
    )

    return changes


def make_correlation_change_sankey(
    df,
    outcome="Per Capita Consumption",
    wave="Wave",
    extras=None,
    log_outcome=True,
    n_groups=5
):
    """
    Create an alluvial diagram showing whether variables with large or small
    correlation-magnitude changes in one interval also have large or small
    changes in the next interval.
    """

    changes = calculate_correlation_changes(
        df=df,
        outcome=outcome,
        wave=wave,
        extras=extras,
        log_outcome=log_outcome,
        n_groups=n_groups
    )

    interval_info = (
        changes[
            ["Interval number", "Wave t", "Wave t+1", "Interval"]
        ]
        .drop_duplicates()
        .sort_values("Interval number")
    )

    intervals = interval_info["Interval number"].tolist()
    interval_labels = dict(
        zip(interval_info["Interval number"], interval_info["Interval"])
    )

    groups = range(1, n_groups + 1)

    node_palette = [
        "rgb(199, 180, 231)",  # smallest changes
        "rgb(174, 198, 232)",
        "rgb(178, 223, 219)",
        "rgb(255, 224, 178)",
        "rgb(244, 177, 172)"   # largest changes
    ]

    flow_palette = [
        color.replace("rgb(", "rgba(").replace(")", ", 0.30)")
        for color in node_palette
    ]

    nodes = [
        (interval_number, group)
        for interval_number in intervals
        for group in groups
    ]

    node_id = {
        node: i
        for i, node in enumerate(nodes)
    }

    labels = [
        f"{interval_labels[interval_number]}<br>Q{group}"
        for interval_number, group in nodes
    ]

    sources = []
    targets = []
    values = []
    flow_colors = []
    hover_text = []

    # Link change quintiles in interval k to change quintiles in interval k+1.
    for interval1, interval2 in zip(intervals[:-1], intervals[1:]):

        left = (
            changes.loc[
                changes["Interval number"] == interval1,
                ["Feature", "Change group", "Absolute magnitude change"]
            ]
            .rename(
                columns={
                    "Change group": "Group 1",
                    "Absolute magnitude change": "Change 1"
                }
            )
        )

        right = (
            changes.loc[
                changes["Interval number"] == interval2,
                ["Feature", "Change group", "Absolute magnitude change"]
            ]
            .rename(
                columns={
                    "Change group": "Group 2",
                    "Absolute magnitude change": "Change 2"
                }
            )
        )

        transitions = left.merge(right, on="Feature", how="inner")
        transitions = transitions.dropna(subset=["Group 1", "Group 2"])

        flows = (
            transitions.groupby(["Group 1", "Group 2"])
            .agg(
                Number_of_features=("Feature", "size"),
                Features=(
                    "Feature",
                    lambda x: ", ".join(sorted(x))
                ),
                Mean_change_1=("Change 1", "mean"),
                Mean_change_2=("Change 2", "mean")
            )
            .reset_index()
        )

        for _, row in flows.iterrows():
            group1 = int(row["Group 1"])
            group2 = int(row["Group 2"])

            sources.append(node_id[(interval1, group1)])
            targets.append(node_id[(interval2, group2)])
            values.append(int(row["Number_of_features"]))
            flow_colors.append(flow_palette[group1 - 1])

            hover_text.append(
                f"{interval_labels[interval1]} Q{group1}"
                f" → {interval_labels[interval2]} Q{group2}"
                f"<br>Variables: {int(row['Number_of_features'])}"
                f"<br>Mean first change: {row['Mean_change_1']:.3f}"
                f"<br>Mean second change: {row['Mean_change_2']:.3f}"
                f"<br>{row['Features']}"
            )

    sankey = go.Sankey(
        arrangement="snap",
        node=dict(
            label=labels,
            color=[
                node_palette[group - 1]
                for _, group in nodes
            ],
            pad=10,
            thickness=14,
            line=dict(color="white", width=0.4),
            hovertemplate=(
                "%{label}"
                "<br>Variables: %{value}"
                "<extra></extra>"
            )
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color=flow_colors,
            customdata=hover_text,
            hovertemplate="%{customdata}<extra></extra>"
        )
    )

    return sankey, changes

countries = [
    "Ethiopia",
    "Ghana",
    "Nigeria",
    "Peru",
    "Tanzania",
    "Uganda"
]

fig = make_subplots(
    rows=2,
    cols=3,
    specs=[
        [{"type": "domain"}] * 3,
        [{"type": "domain"}] * 3
    ],
    subplot_titles=countries,
    horizontal_spacing=0.04,
    vertical_spacing=0.10
)

all_correlation_changes = {}

for i, country in enumerate(countries):
    row = i // 3 + 1
    col = i % 3 + 1

    df_country = pd.read_csv(f"Data/{country}.csv")

    sankey, country_changes = make_correlation_change_sankey(
        df_country,
        outcome="Per Capita Consumption",
        wave="Wave",
        extras=["hhid", "Weight", "Wave", "capita"],
        log_outcome=True,
        n_groups=5
    )

    fig.add_trace(sankey, row=row, col=col)
    all_correlation_changes[country] = country_changes

# Share of variables in the same change quintile across consecutive wave
# intervals (quoted in the text and caption; see text_numbers.py).
_rows = []
for _country, _ch in all_correlation_changes.items():
    _ints = sorted(_ch["Interval number"].dropna().unique())
    for _i1, _i2 in zip(_ints[:-1], _ints[1:]):
        _t = (_ch.loc[_ch["Interval number"] == _i1, ["Feature", "Change group"]]
              .merge(_ch.loc[_ch["Interval number"] == _i2, ["Feature", "Change group"]],
                     on="Feature").dropna())
        _rows.append({"country": _country, "Interval 1": _i1, "Interval 2": _i2,
                      "Share same": float((_t["Change group_x"] == _t["Change group_y"]).mean())})
pd.DataFrame(_rows).to_csv(INTERMEDIATE / "figure_s5_quintile_persistence.csv", index=False)

fig.update_layout(
    title=dict(
        text=(
            "Persistence in absolute changes in PMT-variable "
            "correlation magnitude"
        ),
        x=0.5,
        xanchor="center",
        font=dict(size=22)
    ),
    height=1000,
    width=1800,
    font=dict(size=9),
    margin=dict(l=20, r=20, t=100, b=30),
    paper_bgcolor="white"
)



for _ext in ("pdf", "png"):
  fig.write_image(
    str(FIGURES / f"Figure_S5.{_ext}"),
     width=1800,
     height=1000,
     scale=2
 )
