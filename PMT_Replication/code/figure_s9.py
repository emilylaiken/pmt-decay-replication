"""
Figure S9: Accuracy of the importance-reweighting discriminator (Appendix D).

Importance reweighting (run_robust_models.py, get_reweighting_weights) trains
a random forest classifier to tell households in the training wave from
households in the target wave, using the training-set households of both
waves. This script refits that discriminator exactly as the robust-model run
does (same data preparation, same 75/25 household split per bootstrap seed,
RandomForestClassifier with 100 trees, random_state = seed and max_depth
from {1, 2, 4} by 3-fold CV),
and scores it on the held-out test households of the two waves (AUC).

Since 2026-12-17 run_robust_models.py saves each discriminator's test AUC
(column "Discriminator AUC" in AddressingModelDecay/<country>/<seed>.csv), and
this script reads it. For robust-model results from before that change it
refits the discriminators instead (about 20 minutes; identical AUCs).
Pairs with the same training and target wave are skipped (nothing to
discriminate). All 100 bootstrap seeds are used. The figure follows Figure S7: one point
per country, training wave and target wave, averaged over bootstraps,
against the number of survey waves elapsed.

Inputs : AddressingModelDecay/<country>/<seed>.csv (Discriminator AUC)
         Data/<country>.csv (wave years; and the data for the refit fallback)
Outputs: output/intermediate/discriminator_auc.csv
         output/figures/Figure_S9.pdf
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

N_BOOTSTRAPS = 100
OUTCOME = 'Per Capita Consumption'
EXTRAS = ['hhid', 'Weight', 'Wave', 'capita']   # as in run_robust_models.py


def load_waves(country):
    # Same preparation as run_robust_models.prepare_country_data
    # (survey weights are not used by the discriminator).
    df = pd.read_csv(f'Data/{country}.csv').drop_duplicates(subset=['hhid', 'Wave'])
    labels = sorted(df['Wave'].unique())
    return labels, [df.loc[df['Wave'] == w].copy() for w in labels], df['hhid'].unique()


def one_seed(country, seed):
    labels, waves, panel_ids = load_waves(country)
    train_ids, test_ids = train_test_split(panel_ids, random_state=seed, test_size=0.25)
    rows = []
    for t1 in range(len(waves)):
        for t3 in range(t1 + 1, len(waves)):
            src, tgt = waves[t1].copy(), waves[t3].copy()
            src['descriminator'], tgt['descriminator'] = 0, 1
            train = pd.concat([src[src['hhid'].isin(train_ids)],
                               tgt[tgt['hhid'].isin(train_ids)]])
            train = train.sample(frac=1, random_state=seed)
            test = pd.concat([src[src['hhid'].isin(test_ids)],
                              tgt[tgt['hhid'].isin(test_ids)]])
            drop = [OUTCOME] + EXTRAS + ['descriminator']
            # Same tuned discriminator as run_robust_models.tuned_discriminator:
            # 100 trees, depth from {1, 2, 4} by 3-fold CV.
            clf = GridSearchCV(RandomForestClassifier(n_estimators=100, random_state=seed),
                               {'max_depth': [1, 2, 4]}, cv=3)
            clf.fit(train.drop(columns=drop), train['descriminator'])
            p = clf.predict_proba(test.drop(columns=drop))[:, 1]
            rows.append({'country': country, 'seed': seed,
                         'Model wave': labels[t1], 'Target wave': labels[t3],
                         'Waves elapsed': t3 - t1,
                         'AUC': roc_auc_score(test['descriminator'], p)})
    return rows


def saved_auc():
    """Discriminator AUCs saved by the robust-model run, or None if absent."""
    rows = []
    for country in COUNTRIES:
        labels = sorted(pd.read_csv(f'Data/{country}.csv', usecols=['Wave'])['Wave'].unique())
        for seed in range(N_BOOTSTRAPS):
            f = f'AddressingModelDecay/{country}/{seed}.csv'
            if not os.path.exists(f):
                return None
            d = pd.read_csv(f)
            if 'Discriminator AUC' not in d.columns:
                return None
            d = d[(d['Data wave'] == d['Evaluation wave'])
                  & (d['Evaluation wave'] > d['Model wave'])
                  & d['Discriminator AUC'].notna()]
            for _, r in d.iterrows():
                t1, t3 = int(r['Model wave']), int(r['Evaluation wave'])
                rows.append({'country': country, 'seed': seed,
                             'Model wave': labels[t1], 'Target wave': labels[t3],
                             'Waves elapsed': t3 - t1, 'AUC': r['Discriminator AUC']})
    return pd.DataFrame(rows)


auc = saved_auc()
if auc is None:
    print('Robust-model results have no Discriminator AUC; refitting the discriminators.')
    results = Parallel(n_jobs=-1)(delayed(one_seed)(c, s)
                                  for c in COUNTRIES for s in range(N_BOOTSTRAPS))
    auc = pd.DataFrame([r for rows in results for r in rows])
else:
    print('Using the Discriminator AUC saved by the robust-model run.')
auc['Years elapsed'] = auc['Target wave'] - auc['Model wave']
auc.to_csv(INTERMEDIATE / 'discriminator_auc.csv', index=False)

pairs = auc.groupby(['country', 'Model wave', 'Target wave', 'Years elapsed',
                     'Waves elapsed'],
                    as_index=False)['AUC'].mean()
print('Mean AUC by country:')
print(pairs.groupby('country')['AUC'].agg(['mean', 'min', 'max']).round(3))
print(f"Pair-level range: {pairs['AUC'].min():.3f}-{pairs['AUC'].max():.3f}")

# ============================================================
# Plot (same style as Figure S7): mean AUC over bootstraps for each
# country, training wave and target wave, by survey waves elapsed
# ============================================================

sns.set(style='white', font_scale=2)
fig, ax = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={'width_ratios': [1, 0.45]})
for country in COUNTRIES:
    d = pairs[pairs['country'] == country]
    ax[0].scatter(d['Waves elapsed'], d['AUC'], label=country)
ax[0].axhline(0.5, color='grey', linestyle='--', linewidth=1)
ax[0].set_title('Discriminator AUC')
ax[0].set_xlabel('Waves elapsed')
ax[0].set_ylabel('AUC')
ax[0].set_xticks(sorted(pairs['Waves elapsed'].unique()))
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
handles, labels = ax[0].get_legend_handles_labels()
ax[1].axis('off')
ax[1].legend(handles, labels, loc='center left', frameon=False)
plt.tight_layout()
save_figure(plt, 'S9', dpi=500)
plt.close('all')
