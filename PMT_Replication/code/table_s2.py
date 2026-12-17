"""
Table S2: Estimates of consumption survey costs.

NEW: previously compiled by hand. Total LSMS consumption survey costs (Kilic
et al. 2017) are spread over the households in a hypothetical social registry
covering 21% of households (median coverage, Grosh et al. 2022):
    households = World Bank population / UN average household size
    cost per registry household = total cost / (0.21 x households)
and converted to 2015 PPP dollars (external_data.to_2015_ppp). Household size
is the UN DESA (2022 edition) estimate nearest the survey year. Costa Rica's
survey ran 2006-2012 and is priced at the midpoint, 2009; Yemen has no 2014
PPP factor, so 2013 is used. The median is the per-household model
recalibration cost used throughout the welfare analysis (COST_SPS in common.py).

Inputs : External Data/SurveyCosts/consumption_survey_costs.csv,
         External Data/WorldBank, External Data/UN_HouseholdSize
Output : output/tables/Table_S2.tex,
         output/intermediate/survey_costs_consumption.csv (with the paper's values)
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import pandas as pd

from external_data import EXT, population, to_2015_ppp, un_hhsize_nearest

REGISTRY_COVERAGE = 0.21

costs = pd.read_csv(EXT / 'SurveyCosts' / 'consumption_survey_costs.csv')

out, notes = [], []
for _, r in costs.iterrows():
    pop = population(r.iso3, int(r.year))
    hhsize, hh_year = un_hhsize_nearest(r.iso3, int(r.year))
    households = pop / hhsize
    per_hh = r.total_cost_usd_nominal / (REGISTRY_COVERAGE * households)
    per_hh_ppp, n = to_2015_ppp(per_hh, r.iso3, int(r.year))
    notes += n
    out.append(dict(population=pop, hhsize=hhsize, hhsize_year=hh_year,
                    households=households, cost_per_registry_hh_nominal=per_hh,
                    cost_per_registry_hh_2015ppp=per_hh_ppp))
costs = pd.concat([costs, pd.DataFrame(out)], axis=1)
costs['households_diff_vs_paper_pct'] = 100 * (costs.households / costs.paper_households - 1)
costs['ppp_diff_vs_paper_pct'] = 100 * (costs.cost_per_registry_hh_2015ppp
                                        / costs.paper_cost_per_registry_hh_2015ppp - 1)

med = costs[['total_cost_usd_nominal', 'households', 'cost_per_registry_hh_nominal',
             'cost_per_registry_hh_2015ppp']].median()

INTERMEDIATE.mkdir(parents=True, exist_ok=True)
costs.to_csv(INTERMEDIATE / 'survey_costs_consumption.csv', index=False)

print(costs[['country', 'year', 'hhsize', 'hhsize_year', 'households', 'paper_households',
             'households_diff_vs_paper_pct', 'cost_per_registry_hh_2015ppp',
             'paper_cost_per_registry_hh_2015ppp', 'ppp_diff_vs_paper_pct']]
      .round(2).to_string(index=False))
print(f'Median: {med.households:,.0f} households (paper 5,285,532); '
      f'${med.cost_per_registry_hh_nominal:.2f} nominal (paper $1.19); '
      f'${med.cost_per_registry_hh_2015ppp:.2f} 2015 PPP '
      f'(paper $3.33; used in analysis: ${COST_SPS})')
for n in notes:
    print('Note:', n)

# ============================================================
# LaTeX
# ============================================================

lines = [
    r'\begin{table}[ht]',
    r'\centering',
    r'\footnotesize',
    r'\caption{Estimates of consumption survey costs}',
    r'\label{table:consumption_costs}',
    r'\begin{tabular}{lrlrrr}',
    r'\toprule',
    r' & \makecell{Total cost\\(USD Nominal)} & Year & \makecell{Number of HH\\in Country} & '
    r'\makecell{Cost per HH\\in Registry\\(USD Nominal)} & '
    r'\makecell{Cost per HH\\in Registry\\(2015 PPP)} \\',
    r'\midrule',
]
for _, r in costs.iterrows():
    lines.append(f'{r.country} & \\${r.total_cost_usd_nominal:,.0f} & {r.year_label} & '
                 f'{r.households:,.0f} & \\${r.cost_per_registry_hh_nominal:.2f} & '
                 f'\\${r.cost_per_registry_hh_2015ppp:.2f} \\\\')
lines += [
    r'\midrule',
    f'Median & \\${med.total_cost_usd_nominal:,.0f} & & {med.households:,.0f} & '
    f'\\${med.cost_per_registry_hh_nominal:.2f} & \\${med.cost_per_registry_hh_2015ppp:.2f} \\\\',
    r'\bottomrule',
    r'\end{tabular}',
    r'\par\vspace{0.5em}',
    r'\begin{minipage}{0.95\textwidth}\footnotesize',
    r'\textit{Notes:} Details of consumption survey cost calculations. Data on survey '
    r'costs are from the LSMS \citep{kilic2017costing}. The number of households in each '
    r'country is World Bank population divided by average household size from the '
    r'United Nations (Household Size and Composition, 2022 edition; the estimate '
    r'nearest the survey year). The cost per household in a hypothetical social '
    r'registry assumes a median global social registry coverage of 21\% '
    r'\citep{grosh2022revisiting}. Costs are converted to local currency with official exchange '
    r'rates, to PPP dollars with PPP conversion factors, and deflated to 2015 PPP '
    r'dollars with the US GDP deflator (all from the World Bank World Development '
    r'Indicators). Costa Rica is priced at 2009, the midpoint of its survey period; '
    r'Yemen uses the 2013 PPP conversion factor.',
    r'\end{minipage}',
    r'\end{table}',
]
TABLES.mkdir(parents=True, exist_ok=True)
(TABLES / 'Table_S2.tex').write_text('\n'.join(lines) + '\n')
print(f'Saved {TABLES / "Table_S2.tex"}')
