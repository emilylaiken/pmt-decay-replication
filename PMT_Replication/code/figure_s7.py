"""
Figure S7: Accuracy of predictive methods for selective reassessment.

Inputs : TargetedReassessment/instability_prediction_accuracy/Prediction_PMT/<country>_<seed>.csv
Output : output/figures/Figure_S7.pdf
Source : TargetedReassessment.ipynb, cells 10 (setup), 12
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from pathlib import Path

ROOT = Path('.')
FIGURES_DIR = FIGURES
countries = ['Ethiopia', 'Ghana', 'Nigeria', 'Peru', 'Tanzania', 'Uganda']
model = 'Lasso'
UPDATE_SHARES = [round(x/10,1) for x in range(11)]
SEEDS = list(range(100))
COUNTRIES = ['Ghana','Nigeria','Ethiopia','Tanzania','Uganda','Peru']
APPROACHES = {
    'oracle_pmt': {'target':'PMT','oracle':True,'folder':'Oracle_PMT'},
    'predicted_pmt': {'target':'PMT','oracle':False,'folder':'Prediction_PMT'},
}
UPDATE_STRATEGIES = ['random','value_difference'] + [f'targeted_difference_{i}' for i in QUOTAS] + [f'threshold_distance_{i}' for i in QUOTAS]
MODEL_NAME = 'Lasso'


def simpleaxis(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def simpleaxis(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()
    plt.tight_layout()

n_bootstraps = 100

for prediction_target in ['Prediction_PMT']:

    root = str(ROOT / 'TargetedReassessment' /
               'instability_prediction_accuracy' / prediction_target)

    sns.set(style='white', font_scale=2)

    fig, ax = plt.subplots(
        1, 3,
        figsize=(17, 5),
        gridspec_kw={'width_ratios': [1, 1, 0.45]}
    )

    metrics = [
        'targeted_difference_10_auc',
        'targeted_difference_30_auc'
    ]

    metric_names = [
        'AUC for poorest 10%',
        'AUC for poorest 30%'
    ]

    for m, metric in enumerate(metrics):

        for country in countries:

            accuracy = pd.concat([
                pd.read_csv(root + '/' + country + '_' + str(i) + '.csv')
                for i in range(n_bootstraps)
            ])

            accuracy = accuracy.groupby(
                ['country', 'approach', 'Model wave index',
                 'Evaluation wave index'],
                as_index=False
            ).agg('mean')

            accuracy['Waves Elapsed'] = (
                accuracy['Evaluation wave index'] -
                accuracy['Model wave index']
            )

            ax[m].scatter(
                accuracy['Waves Elapsed'],
                accuracy[metric],
                label=country
            )

        ax[m].set_title(metric_names[m])
        simpleaxis(ax[m])
        ax[m].set_xlabel('Waves elapsed')
        ax[m].set_ylabel('AUC')

    # Third panel: legend only
    handles, labels = ax[0].get_legend_handles_labels()

    ax[2].axis('off')
    ax[2].legend(
        handles,
        labels,
        loc='center left',
        frameon=False
    )

    plt.tight_layout()
    plt.savefig(
        FIGURES / 'Figure_S7.pdf',
        dpi=500,
        bbox_inches='tight'
    )
plt.close("all")
