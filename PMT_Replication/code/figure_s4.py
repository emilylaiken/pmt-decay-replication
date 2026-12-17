"""
Figure S4: Persistence in PMT variable correlations with consumption across
survey waves (alluvial diagrams).

Inputs : Data/<country>.csv
Output : output/figures/Figure_S4.pdf (and .png)
Source : AddressingModelDecay.ipynb, cells 1, 4-7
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

def make_correlation_sankey(df, outcome="Per Capita Consumption", wave="Wave",
                            extras=None, absolute=True, log_outcome=True, n_groups=5):

    correlations = calculate_wave_correlations(
        df, outcome, wave, extras, absolute, log_outcome, n_groups
    )

    waves = sorted(correlations[wave].dropna().unique())
    groups = range(1, n_groups + 1)

    node_palette = [
        "rgb(199, 180, 231)",  # violet
        "rgb(174, 198, 232)",  # blue
        "rgb(178, 223, 219)",  # green
        "rgb(255, 224, 178)",  # orange
        "rgb(244, 177, 172)"   # red
    ]

    flow_palette = [
        color.replace("rgb(", "rgba(").replace(")", ", 0.30)")
        for color in node_palette
    ]

    nodes = [(w, group) for w in waves for group in groups]
    node_id = {node: i for i, node in enumerate(nodes)}

    labels = [
        f"{w}<br>Q{group}"
        for w, group in nodes
    ]

    sources, targets, values = [], [], []
    flow_colors, hover_text = [], []

    for wave1, wave2 in zip(waves[:-1], waves[1:]):

        left = correlations.loc[
            correlations[wave] == wave1,
            ["Feature", "Correlation group"]
        ].rename(columns={"Correlation group": "Group 1"})

        right = correlations.loc[
            correlations[wave] == wave2,
            ["Feature", "Correlation group"]
        ].rename(columns={"Correlation group": "Group 2"})

        transitions = left.merge(right, on="Feature", how="inner")
        transitions = transitions.dropna(subset=["Group 1", "Group 2"])

        flows = (
            transitions.groupby(["Group 1", "Group 2"])
                       .agg(
                           Number_of_features=("Feature", "size"),
                           Features=("Feature", lambda x: ", ".join(sorted(x)))
                       )
                       .reset_index()
        )

        for _, row in flows.iterrows():
            group1, group2 = int(row["Group 1"]), int(row["Group 2"])

            sources.append(node_id[(wave1, group1)])
            targets.append(node_id[(wave2, group2)])
            values.append(row["Number_of_features"])
            flow_colors.append(flow_palette[group1 - 1])

            hover_text.append(
                f"{wave1} Q{group1} → {wave2} Q{group2}"
                f"<br>Variables: {int(row['Number_of_features'])}"
                f"<br>{row['Features']}"
            )

    sankey = go.Sankey(
        arrangement="snap",
        node=dict(
            label=labels,
            color=[node_palette[group - 1] for _, group in nodes],
            pad=10,
            thickness=14,
            line=dict(color="white", width=0.4),
            hovertemplate="%{label}<br>Variables: %{value}<extra></extra>"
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

    return sankey, correlations

countries = ["Ethiopia", "Ghana", "Nigeria", "Peru", "Tanzania", "Uganda"]

fig = make_subplots(
    rows=2,
    cols=3,
    specs=[[{"type": "domain"}] * 3, [{"type": "domain"}] * 3],
    subplot_titles=countries,
    horizontal_spacing=0.04,
    vertical_spacing=0.10
)

all_correlations = {}

for i, country in enumerate(countries):
    row, col = i // 3 + 1, i % 3 + 1

    df_country = pd.read_csv(f"Data/{country}.csv")

    sankey, country_correlations = make_correlation_sankey(
        df_country,
        outcome="Per Capita Consumption",
        wave="Wave",
        extras=["hhid", "Weight", "Wave", "capita"],
        absolute=True,
        log_outcome=True,
        n_groups=5
    )

    fig.add_trace(sankey, row=row, col=col)
    all_correlations[country] = country_correlations

# Share of variables that change correlation quintile between consecutive
# waves (quoted in the text and caption; see text_numbers.py).
_rows = []
for _country, _corr in all_correlations.items():
    _waves = sorted(_corr["Wave"].dropna().unique())
    for _w1, _w2 in zip(_waves[:-1], _waves[1:]):
        _t = (_corr.loc[_corr["Wave"] == _w1, ["Feature", "Correlation group"]]
              .merge(_corr.loc[_corr["Wave"] == _w2, ["Feature", "Correlation group"]],
                     on="Feature").dropna())
        _rows.append({"country": _country, "Wave 1": _w1, "Wave 2": _w2,
                      "Share changed": float((_t["Correlation group_x"] != _t["Correlation group_y"]).mean())})
pd.DataFrame(_rows).to_csv(INTERMEDIATE / "figure_s4_quintile_changes.csv", index=False)
    
fig.update_layout(
    title=dict(
        text="Movement of PMT variables between absolute-correlation quintiles",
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
    str(FIGURES / f"Figure_S4.{_ext}"),
    width=1800,
    height=1000,
    scale=2
)
