"""
Figure S2: Replication of Figure 1 with decay lines for different ML models.

Inputs : Results/{OLS,Stepwise,Lasso,Random_Forest,Gradient_Boosting}/<country>.csv
Output : output/figures/Figure_S2.pdf
Source : Decay Parameterization.ipynb, cell 12
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
countries = COUNTRIES

def get_results(countries, model):
    results = []
    for country in countries:
        country_result = pd.read_csv('Results/' + model + '/' + country + '.csv')
        country_result['country'] = country
        results.append(country_result)
    results = pd.concat(results)
    return results


#############################################
# Decay plots comparing five PMT models
# No confidence intervals
#############################################

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D

# ============================================================
# 1. Settings
# ============================================================

models = [
    'OLS',
    'Stepwise',
    'Lasso',
    'Random_Forest',
    'Gradient_Boosting'
]

model_labels = {
    'OLS': 'OLS',
    'Stepwise': 'Stepwise',
    'Lasso': 'LASSO',
    'Random_Forest': 'Random Forest',
    'Gradient_Boosting': 'Gradient Boosting'
}

metrics = [
    'R2',
    'Spearman',
    'EER/TER(30)'
]

metric_labels = [
    r'$R^2$',
    'Spearman',
    'TER(30)'
]

ylims = [
    (-0.5, 0.8),
    (0, 0.9),
    (0.2, 0.8)
]

colors = dict(zip(
    models,
    sns.color_palette('Dark2', n_colors=len(models))
))
# CHANGED (2026-12-18): Gradient Boosting's Dark2 green (#66a61e) was hard to
# tell from OLS's teal; use Dark2's mustard instead.
colors['Gradient_Boosting'] = '#e6ab02'

sns.set(style='whitegrid', font_scale=1.5)

# ============================================================
# 2. Load data for all models
# ============================================================

dfs = []

for model in models:

    d = get_results(countries, model).copy()

    # CHANGED (2026-12-16): model decay only (household data current), as in
    # Tables S5 and S6. Was combined decay (model and data equally out of date).
    d = d[
        d['Data time gap'] == 0
    ].copy()

    d['model'] = model
    dfs.append(d)

df = pd.concat(dfs, ignore_index=True)

# ============================================================
# 3. Create figure
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(22, 6.5)
)

for m, metric in enumerate(metrics):

    ax = axes[m]
    outcome = metric + ' mean'

    for model in models:

        d = df.loc[
            df['model'] == model,
            ['country', 'Evaluation year', 'Model time gap', outcome]
        ].copy()

        # Ensure numeric values and remove missing observations
        d[outcome] = pd.to_numeric(d[outcome], errors='coerce')
        d = d.replace([np.inf, -np.inf], np.nan).dropna()

        if len(d) < 3 or d['Model time gap'].nunique() < 2:
            print(f'Skipping {model}, {metric}: N = {len(d)}')
            continue

        # --------------------------------------------
        # Scatter observations
        # --------------------------------------------

        ax.scatter(
            d['Model time gap'],
            d[outcome],
            color=colors[model],
            alpha=0.18,
            s=35,
            edgecolors='none',
            zorder=2
        )

        # --------------------------------------------
        # Decay line for this model
        # --------------------------------------------

        # Country + evaluation-year FE decay line (as in Table 3)
        line = fe_decay_line(d, outcome)

        ax.plot(
            line['gap'],
            line['mean'],
            color=colors[model],
            linewidth=3,
            zorder=4
        )

    # --------------------------------------------
    # Panel formatting
    # --------------------------------------------

    ax.set_title(
        f'Decay in {metric_labels[m]}',
        fontsize=21,
        pad=15
    )

    ax.set_xlabel('Years Elapsed', fontsize=17)
    ax.set_ylabel(metric_labels[m], fontsize=17)

    ax.set_xlim(0, 10)
    ax.set_ylim(*ylims[m])

    if m == 2:
        ax.yaxis.set_major_formatter(
            PercentFormatter(1, decimals=0)
        )

    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.tick_params(axis='both', labelsize=15)

# ============================================================
# 4. Shared legend
# ============================================================

legend_handles = [
    Line2D(
        [0], [0],
        color=colors[model],
        linewidth=3,
        label=model_labels[model]
    )
    for model in models
]

fig.legend(
    handles=legend_handles,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.06),
    ncol=5,
    frameon=False,
    fontsize=16
)

# ============================================================
# 5. Save
# ============================================================

plt.tight_layout(rect=[0, 0.08, 1, 1])

plt.savefig(
    FIGURES / 'Figure_S2.pdf',
    bbox_inches='tight',
    dpi=300
)
plt.close("all")
