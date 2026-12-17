"""
Table S1: Estimates of PMT survey costs.

NEW: previously compiled by hand. Nominal per-household PMT survey costs from
four papers are converted to 2015 PPP dollars (see external_data.to_2015_ppp:
World Bank exchange rates, PPP factors and US GDP deflator; the paper used
IMF WEO 2023 PPP rates and deflator). The median is the per-household data
refresh cost used throughout the welfare analysis (COST_SWEEP in common.py).

Inputs : External Data/SurveyCosts/pmt_survey_costs.csv, External Data/WorldBank
Output : output/tables/Table_S1.tex,
         output/intermediate/survey_costs_pmt.csv (with the paper's values)
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import pandas as pd

from external_data import EXT, to_2015_ppp

costs = pd.read_csv(EXT / 'SurveyCosts' / 'pmt_survey_costs.csv')

ppp, notes = [], []
for _, r in costs.iterrows():
    v, n = to_2015_ppp(r.cost_per_hh_usd_nominal, r.iso3, int(r.year))
    ppp.append(v)
    notes += n
costs['cost_per_hh_2015ppp'] = ppp
costs['diff_vs_paper_pct'] = 100 * (costs.cost_per_hh_2015ppp / costs.paper_value_2015ppp - 1)

median_nominal = costs.cost_per_hh_usd_nominal.median()
median_ppp = costs.cost_per_hh_2015ppp.median()

INTERMEDIATE.mkdir(parents=True, exist_ok=True)
costs.to_csv(INTERMEDIATE / 'survey_costs_pmt.csv', index=False)

print(costs[['country', 'year', 'cost_per_hh_usd_nominal', 'cost_per_hh_2015ppp',
             'paper_value_2015ppp', 'diff_vs_paper_pct']].round(2).to_string(index=False))
print(f'Median: ${median_nominal:.2f} nominal, ${median_ppp:.2f} 2015 PPP '
      f'(paper $13.31; used in analysis: ${COST_SWEEP})')
for n in notes:
    print('Note:', n)

# ============================================================
# LaTeX
# ============================================================

lines = [
    r'\begin{table}[ht]',
    r'\centering',
    r'\caption{Estimates of PMT survey costs}',
    r'\label{table:pmt_costs}',
    r'\begin{tabular}{llrrl}',
    r'\toprule',
    r'Country & Year & \makecell{Cost per Survey\\(USD Nominal)} & '
    r'\makecell{Cost per Survey\\(2015 PPP)} & Source \\',
    r'\midrule',
]
for _, r in costs.iterrows():
    lines.append(f'{r.country} & {r.year} & \\${r.cost_per_hh_usd_nominal:.2f} & '
                 f'\\${r.cost_per_hh_2015ppp:.2f} & {r.source} \\\\')
lines += [
    r'\midrule',
    f'Median & & \\${median_nominal:.2f} & \\${median_ppp:.2f} & \\\\',
    r'\bottomrule',
    r'\end{tabular}',
    r'\par\vspace{0.5em}',
    r'\begin{minipage}{0.95\textwidth}\footnotesize',
    r'\textit{Notes:} Cost per household in the social registry for PMT surveys, '
    r'from four sources. Survey costs are converted to local currency with official '
    r'exchange rates, to PPP dollars with PPP conversion factors, and then deflated '
    r'to 2015 PPP dollars with the US GDP deflator (all from the World Bank World '
    r'Development Indicators).',
    r'\end{minipage}',
    r'\end{table}',
]
TABLES.mkdir(parents=True, exist_ok=True)
(TABLES / 'Table_S1.tex').write_text('\n'.join(lines) + '\n')
print(f'Saved {TABLES / "Table_S1.tex"}')
