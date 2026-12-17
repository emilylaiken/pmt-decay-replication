"""
Figure 3: Impacts of selective reassessment on data decay rates.

Inputs : TargetedReassessment/ml_results_aggregated/
           Prediction_PMT/Lasso/<country>_{random,threshold_distance_*,
             targeted_difference_*,value_difference}_<share>.csv
           Oracle_Consumption/Lasso/<country>_{value,targeted}_difference*_<share>.csv
Output : output/figures/Figure_3.pdf
Source : TargetedReassessment.ipynb, cells 10 (setup), 14, 15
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

import statsmodels.formula.api as smf

configurations = [
    (0, 'R2', 'value_difference'),
    (2, 'EER/TER(10)', 'targeted_difference_10'),
    (4, 'EER/TER(30)', 'targeted_difference_30'),
]

countries = ['Ghana', 'Nigeria', 'Ethiopia', 'Tanzania', 'Uganda', 'Peru']

update_strategies = [
    'random',
    'Prediction_PMT',
    'Oracle_Consumption',
    'PMT_Threshold_Distance'
]

update_shares = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

root = str(ROOT / 'TargetedReassessment' / 'ml_results_aggregated')

decay_rates = []

for m, metric, ranking_strategy in configurations:
    for update_strategy in update_strategies:
        for update_share in update_shares:
            print(metric, update_strategy, update_share, end='\r')

            if update_strategy == 'random':
                paths = [
                    root + '/Prediction_PMT/Lasso/' + country
                    + '_random_' + str(update_share) + '.csv'
                    for country in countries
                ]

            elif update_strategy == 'PMT_Threshold_Distance':
                if not metric.startswith('EER/TER'):
                    continue

                threshold = metric.split('(')[1].split(')')[0]
                threshold_strategy = f'threshold_distance_{threshold}'

                paths = [
                    root + '/Prediction_PMT/Lasso/' + country
                    + '_' + threshold_strategy
                    + '_' + str(update_share) + '.csv'
                    for country in countries
                ]

            else:
                paths = [
                    root + '/' + update_strategy + '/Lasso/' + country
                    + '_' + ranking_strategy
                    + '_' + str(update_share) + '.csv'
                    for country in countries
                ]

            # Load results and retain country identifiers
            df = pd.concat(
                [
                    pd.read_csv(path).assign(Country=country)
                    for country, path in zip(countries, paths)
                ],
                ignore_index=True,
            )

            # Restrict to models trained in the evaluation year
            df = df[df['Model time gap'] == 0].copy()

            # Rename variables for formula-based regression
            df['data_gap'] = df['Data time gap']
            df['evaluation_year'] = df['Evaluation year']
            df['performance'] = df[metric + ' mean']

            # Separate country and evaluation year fixed effects
            ols_fit = smf.ols(
                'performance ~ data_gap + C(Country) + C(evaluation_year)',
                data=df,
            ).fit()

            decay_rates.append([
                metric,
                update_strategy,
                update_share,
                ols_fit.params['data_gap'],
            ])

decay_rates = pd.DataFrame(
    decay_rates,
    columns=['Metric', 'Strategy', 'Update Share', 'Decay Rate'],
)
decay_rates.to_csv(INTERMEDIATE / 'figure_3_decay_rates.csv', index=False)

import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style='white', font_scale=1.5)

fig, ax = plt.subplots(3, 1, figsize=(10, 15))

metrics = [
    ('EER/TER(10)', 'TER(10)'),
    ('EER/TER(30)', 'TER(30)'),
    ('R2', r'$R^2$')
]

for m, (metric, title) in enumerate(metrics):

    for update_strategy in ['random', 'Oracle_Consumption',
                            'PMT_Threshold_Distance', 'Prediction_PMT']:

        subset = decay_rates[
            (decay_rates['Metric'] == metric) &
            (decay_rates['Strategy'] == update_strategy)
        ].sort_values('Update Share')

        if subset.empty:
            continue

        if update_strategy == 'random':
            ax[m].plot(subset['Update Share'], subset['Decay Rate'],
                       marker='o', color='lightgrey',
                       dashes=[2, 2], label='Random')

        elif update_strategy == 'Oracle_Consumption':
            ax[m].plot(subset['Update Share'], subset['Decay Rate'],
                       marker='o', color='black', label='Oracle')

        elif update_strategy == 'Prediction_PMT':
            ax[m].plot(subset['Update Share'], subset['Decay Rate'],
                       marker='o', color='mediumseagreen',
                       label='Predicted largest change')

        elif update_strategy == 'PMT_Threshold_Distance':
            ax[m].plot(subset['Update Share'], subset['Decay Rate'],
                       marker='o', color='indianred',
                       label='Closest to threshold')

    simpleaxis(ax[m])
    ax[m].set_title(title)
    ax[m].set_ylabel('Annual data decay rate')
    ax[m].set_xlabel('Share of households re-surveyed')

ax[0].legend(loc='best')

plt.tight_layout()
save_figure(plt, '3', dpi=500)
plt.close("all")
