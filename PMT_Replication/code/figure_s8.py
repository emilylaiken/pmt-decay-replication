"""
Figure S8: Replication of Figure S3 using the alternative approach (minimize
total cost of data collection plus mistargeted benefits).

CHANGED vs. the notebook: decay is additive in model and data gaps with
country + evaluation-year fixed effects and no interaction (the notebook used
a pooled regression with an interaction); coverage levels are 10% and 30%
only; uses the same results as Table 3 (Lasso, selective
reassessment pipeline, 0% updated). The notebook used Results/Stepwise.

Inputs : same as Table 3
Output : output/figures/Figure_S8.pdf
Source : Optimal Recalibration.ipynb, cells 8-11
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
import numpy as np
import pandas as pd
import statsmodels.api as sm

def get_delta(i, j, model):
    """
    Note that this delta is generated from a parametric model, whereas compute_delta() compiles a table of
    empirical deltas that the model is based on
    """
    delta = i * model.gap_params['Model time gap'] + j * model.gap_params['Data time gap']
    return delta

def cyclical_policy(max_cycle, benefit, cost_sps, cost_sweep, model):
    """
    i: time since sample survey
    j: time since HH sweep
    """
    cycle_range = np.arange(1, max_cycle+1)
    pairs, avg_cost = [], []
    for a in cycle_range:
        for b in cycle_range:
            i, j, survey_cost, decay_cost, year = 0, 0, 0, 0, 0
            while i + j > 0 or year == 0:
                year += 1
                i += 1
                j += 1
                if i == a:
                    survey_cost += cost_sps
                    i = 0
                if j  == b:
                    survey_cost += cost_sweep
                    j = 0
                decay_cost += get_delta(i, j, model) * benefit
            pairs.append((a, b))
            avg_cost.append((survey_cost + decay_cost) / year)
    lowest_cost = np.argmin(avg_cost)
    return avg_cost[lowest_cost], pairs[lowest_cost]

cyclical = {}
for coverage in QUOTAS:
    print('Coverage', coverage)
    metric = 'EER/TER(%i)' % coverage
    df = get_table3_results(COUNTRIES, 'Lasso', update_share=0.0)
    # Additive model and data decay, country + evaluation-year FE, no interaction
    ols_fit = fe_decay_fit(df, metric + ' mean', gaps=('Model time gap', 'Data time gap'))

    require_costs()
    cost_sps = COST_SPS
    cost_sweep = COST_SWEEP
    max_inactivity = 10
    benefit_range = np.arange(10, 1000, 10)
    benefits = []
    cyc_pol_series = []
    for benefit in benefit_range:
        cycl_pol = cyclical_policy(max_inactivity, benefit, cost_sps, cost_sweep, ols_fit)
        benefits.append(benefit)
        cyc_pol_series.append(cycl_pol[1])
    cyclical[coverage] = cyc_pol_series

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import Normalize

# ============================================================
# 1. Settings
# ============================================================

coverages = QUOTAS

sns.set(style='whitegrid', font_scale=1.5)

# ============================================================
# 2. Prepare cyclical policy data
# ============================================================

all_ranges = []

for coverage in coverages:

    result = pd.DataFrame(
        cyclical[coverage],
        columns=['Model refresh', 'Data refresh']
    )

    result['Benefit'] = benefit_range

    result = result.sort_values('Benefit').reset_index(drop=True)

    # Identify consecutive budget ranges with the same policy
    result['Policy'] = list(zip(
        result['Model refresh'],
        result['Data refresh']
    ))

    result['New group'] = (
        result['Policy'] != result['Policy'].shift()
    ).cumsum()

    ranges = (
        result
        .groupby('New group', as_index=False)
        .agg(
            **{
                'Model refresh': ('Model refresh', 'first'),
                'Data refresh': ('Data refresh', 'first'),
                'Min benefit': ('Benefit', 'min'),
                'Max benefit': ('Benefit', 'max'),
                'N budgets': ('Benefit', 'size')
            }
        )
    )

    ranges['Coverage'] = coverage

    ranges['Midpoint'] = (
        ranges['Min benefit']
        + ranges['Max benefit']
    ) / 2

    # Budget labels
    def budget_label(row):

        lo = int(row['Min benefit'])
        hi = int(row['Max benefit'])

        if lo == hi:
            label = f'${lo}'
        else:
            label = f'${lo}–{hi}'

        # Preserve original endpoint conventions
        if lo == min(benefit_range):
            label = f'$0–{hi}'

        if hi == max(benefit_range):
            label = f'${lo}+'

        return label

    ranges['Label'] = ranges.apply(
        budget_label, axis=1
    )

    all_ranges.append(ranges)

policy_ranges = pd.concat(
    all_ranges,
    ignore_index=True
)
policy_ranges.to_csv(INTERMEDIATE / 'figure_s8_policy_ranges.csv', index=False)

# ============================================================
# 3. Create figure
# ============================================================

# Label placement, set by hand so labels do not overlap bubbles:
# (coverage, label) -> side of the bubble; anything not listed goes right.
LABEL_POSITIONS = {
    (10, '$90'): 'up', (10, '$110–130'): 'up', (10, '$150–220'): 'up',
    (10, '$230'): 'up', (10, '$380–460'): 'up', (10, '$750+'): 'down',
    (30, '$30'): 'up', (30, '$50'): 'up', (30, '$60'): 'up',
    (30, '$80–90'): 'up', (30, '$120–140'): 'up', (30, '$200–230'): 'up',
    (30, '$390–470'): 'left', (30, '$480+'): 'down',
}

fig, axes = plt.subplots(
    1, len(coverages),
    figsize=(20, 7.5),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

norm = Normalize(
    vmin=min(benefit_range),
    vmax=max(benefit_range)
)

for c, coverage in enumerate(coverages):

    ax = axes[c]

    result = policy_ranges.loc[
        policy_ranges['Coverage'] == coverage
    ].copy()

    result = result.sort_values('Min benefit')

    # Connect policies in order of increasing budget
    ax.plot(
        result['Model refresh'],
        result['Data refresh'],
        color='grey',
        linestyle=':',
        linewidth=1.5,
        zorder=1
    )

    # Bubbles
    scatter = ax.scatter(
        result['Model refresh'],
        result['Data refresh'],
        s=result['Min benefit'] * 4,
        c=result['Midpoint'],
        cmap='Reds',
        norm=norm,
        edgecolor='grey',
        linewidth=1,
        alpha=0.85,
        zorder=3
    )

    # Budget labels
    for _, row in result.iterrows():

        label_bubble(
            ax,
            row['Model refresh'],
            row['Data refresh'],
            row['Label'],
            size=row['Min benefit'] * 4,
            direction=LABEL_POSITIONS.get((coverage, row['Label']), 'right'),
            fontsize=11
        )

    ax.set_title(
        f'{coverage}% Coverage',
        fontsize=21,
        pad=12
    )

    ax.set_xlabel(
        'Model recalibration frequency (years)',
        fontsize=16
    )

    ax.set_ylabel(
        'PMT sweep frequency (years)',
        fontsize=16
    )

    ax.set_xlim(0, 11)
    ax.set_ylim(0, 11)

    ax.set_xticks(range(0, 11, 2))
    ax.set_yticks(range(0, 11, 2))

    ax.grid(alpha=0.25)

# ============================================================
# 4. Shared colorbar
# ============================================================

fig.subplots_adjust(
    right=0.88,
    hspace=0.30,
    wspace=0.25
)

cbar_ax = fig.add_axes([
    0.90, 0.18, 0.018, 0.65
])

cbar = fig.colorbar(
    scatter,
    cax=cbar_ax
)

cbar.set_label(
    'Budget per household screened (2015 PPP $)',
    fontsize=15
)

# ============================================================
# 5. Save
# ============================================================

plt.savefig(
    FIGURES / 'Figure_S8.pdf',
    bbox_inches='tight',
    dpi=300
)
plt.close("all")

# ============================================================
# 6. Inspect budget ranges
# ============================================================

display(
    policy_ranges[
        [
            'Coverage',
            'Label',
            'Model refresh',
            'Data refresh',
            'N budgets'
        ]
    ]
)
