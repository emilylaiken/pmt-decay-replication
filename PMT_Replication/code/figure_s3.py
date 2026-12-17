"""
Figure S3: Summary of optimal PMT updating strategies (welfare-maximizing
model and data refresh frequencies) by coverage level and budget per household
screened, for full-sweep (periodic) reassessment.

The policies are the "optimal full-sweep policy" of Figure 4, read from
policy_simulation.py, so Figure S3 and Figure 4 use the same decay model,
costs and 10-year program lifecycle (see policy_simulation.py).

CHANGED vs. the notebook (Optimal Recalibration.ipynb):
  * Policies come from policy_simulation.py instead of a separate optimizer:
    decay with country + evaluation-year fixed effects and no interaction,
    utility averaged over a 10-year lifecycle starting from a fresh registry,
    survey costs counted over that lifecycle (consumption survey and
    PMT survey costs: medians of Tables S2 and S1), exact (interpolated) transfer sizes.
  * Coverage levels: 10% and 30% only.
  * Budget labels group consecutive budgets only (the notebook merged
    non-contiguous budget ranges that share a policy into one label).
  * Removed a hard-coded tweak for 40% coverage tied to old Stepwise output.

Inputs : output/intermediate/policy_utility.csv (run policy_simulation.py first)
Outputs: output/figures/Figure_S3.pdf
         output/intermediate/welfare_policies/<coverage>.csv (best policy by budget)
Source : Optimal Recalibration.ipynb, cells 5-6
"""


from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

require_costs()
cost_sps = COST_SPS
cost_sweep = COST_SWEEP
coverages = QUOTAS
budgets = range(10, 510, 10)

out_dir = INTERMEDIATE / 'welfare_policies'
out_dir.mkdir(parents=True, exist_ok=True)

policy = pd.read_csv(INTERMEDIATE / 'policy_utility.csv')

results = {}

for coverage in coverages:
    print('Coverage: %i' % coverage)
    result = (policy.loc[policy['Coverage'] == coverage,
                         ['Benefit', 'Model refresh naive', 'Data refresh naive', 'utility_naive']]
              .rename(columns={'Benefit': 'Budget', 'Model refresh naive': 'Model refresh',
                               'Data refresh naive': 'Data refresh', 'utility_naive': 'Utility'}))
    # Group consecutive budgets that share the same optimal policy. (The
    # notebook grouped all budgets with the same policy, so non-contiguous
    # ranges were merged into one misleading label.)
    result = result.sort_values('Budget').reset_index(drop=True)
    run = ((result['Model refresh'] != result['Model refresh'].shift())
           | (result['Data refresh'] != result['Data refresh'].shift())).cumsum()
    runs = result.groupby(run).agg(**{
        'Model refresh': ('Model refresh', 'first'),
        'Data refresh': ('Data refresh', 'first'),
        'Min budget': ('Budget', 'min'),
        'Max budget': ('Budget', 'max'),
    })

    def range_label(lo, hi):
        lo_txt = '$0' if lo == min(budgets) else f'${lo}'
        if hi == max(budgets):
            return f'${lo}+' if lo != min(budgets) else 'all budgets'
        return lo_txt if lo == hi and lo != min(budgets) else f'{lo_txt}-{hi}'

    runs['Label'] = [range_label(lo, hi) for lo, hi in
                     zip(runs['Min budget'], runs['Max budget'])]
    # One marker per policy; if a policy is optimal for several separate
    # budget ranges, list them all in its label.
    result = runs.groupby(['Model refresh', 'Data refresh'], as_index=False).agg(**{
        'Min budget': ('Min budget', 'min'),
        'Max budget': ('Max budget', 'max'),
        'Label': ('Label', ', '.join),
    })
    result['Midpoint'] = result['Min budget'] + (result['Max budget'] - result['Min budget']) / 2
    result = result.sort_values('Min budget', ascending=True)
    result.to_csv(out_dir / f'{coverage}.csv', index=False)
    results[coverage] = result

# ============================================================
# 3. Plot
# ============================================================

# Label placement, set by hand so labels do not overlap bubbles:
# (coverage, label) -> side of the bubble; anything not listed goes right.
LABEL_POSITIONS = {
    (10, '$30-40'): 'up', (10, '$70-90'): 'down', (10, '$100-160'): 'up',
    (10, '$170-210'): 'right', (10, '$220+'): 'down',
    (30, '$0-30'): 'up', (30, '$90'): 'up', (30, '$140'): 'left',
    (30, '$330-370'): 'up', (30, '$380+'): 'down',
}

sns.set(style='whitegrid', font_scale=1.5)
fig, ax = plt.subplots(1, len(coverages), figsize=(20, 7))
ax = ax.flatten()

for c, coverage in enumerate(coverages):
    result = results[coverage].copy()

    ax[c].scatter(result['Model refresh'], result['Data refresh'], s=result['Min budget'] * 8,
                  c=result['Midpoint'], cmap='Reds', edgecolor='grey', linewidth=1)
    ax[c].plot(result['Model refresh'], result['Data refresh'], color='grey',
               dashes=[1, 1], zorder=0)

    for _, row in result.iterrows():
        label_bubble(ax[c], row['Model refresh'], row['Data refresh'], row['Label'],
                     size=row['Min budget'] * 8,
                     direction=LABEL_POSITIONS.get((coverage, row['Label']), 'right'),
                     fontsize=14)

    ax[c].set_title(str(coverage) + '% Coverage', fontsize='large')
    ax[c].set_xlabel('Model recalibration frequency (years)')
    ax[c].set_ylabel('PMT sweep frequency (years)')
    ax[c].set_xlim(0, 11)
    ax[c].set_ylim(0, 11)

plt.tight_layout()
save_figure(plt, 'S3', dpi=300)
plt.close('all')
