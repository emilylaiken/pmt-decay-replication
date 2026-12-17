"""
Figure 1: Linear combined decay estimates (pooled regression line).

Inputs : same as Table 3
Output : output/figures/Figure_1.pdf
Source : Decay Parameterization.ipynb, cell 11
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter

countries = COUNTRIES
get_results = get_table3_results

##########################################
# Plots with one overall regression line #
##########################################

palette = sns.color_palette('Dark2', n_colors=len(countries))
sns.set(style='whitegrid', font_scale=1.8)
fig, ax = plt.subplots(2, 2, figsize=(20, 13))
ax = ax.flatten()

df = get_results(countries, 'Lasso')
df = df[df['Model time gap'] == df['Data time gap']]
df['Constant'] = 1

for m, metric in enumerate(['R2', 'Spearman', 'EER/TER(30)', 'Utility(30, 1000)']):
    for c, country in enumerate(countries):
        df_country = df[df['country'] == country].copy()
        ax[m].scatter(df_country['Model time gap'], df_country[metric + ' mean'], label=country, s=100,
                     color=palette[c])
    
    # Combined decay line from Table 3: country + evaluation-year FE
    line = fe_decay_line(df, metric + ' mean', x_max=df['Model time gap'].max())
    ax[m].plot(line['gap'], line['mean'], linewidth=2, color='black')
    ax[m].fill_between(line['gap'], line['lower'], line['upper'],
                       color='lightgrey', alpha=0.3)

ax[0].set_ylabel('$R^2$')
ax[1].set_ylabel('Spearman')
ax[2].set_ylabel('TER(30)')
ax[3].set_ylabel('Utility(30)')

for a in range(len(ax)):
    ax[a].set_xlabel('Years Elapsed')
    ax[a].set_xlim(0, 10)
    if a in [2, 3]:
        ax[a].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    
ax[3].legend(loc='best')

ax[0].set_title('Decay in $R^2$', fontsize='large')
ax[1].set_title('Decay in Spearman', fontsize='large')
ax[2].set_title('Decay in TER(30)', fontsize='large')
ax[3].set_title('Decay in Utility(30)', fontsize='large')

#ax[0].set_ylim(-0.5, 0.8)
#ax[1].set_ylim(0, 0.9)
#ax[2].set_ylim(0.2, 0.8)
#ax[3].set_ylim(0.1, 0.8)

plt.tight_layout()
save_figure(plt, '1')
plt.close("all")
