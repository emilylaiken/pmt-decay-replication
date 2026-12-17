"""
Table 4: Recommended Reassessment Policies for Social Assistance Programs.

Inputs : output/intermediate/targeted_reassessment_utility.csv (run policy_simulation.py first)
         Real World Programs/{HouseholdSize,SPExpenditure,RegistryCoverage}.csv
         Real World Programs/worldbank_gdp_pop_2020.csv (World Bank API snapshot;
           downloaded on first run if missing)
         External Data/WorldBank (exchange rates, PPP factors, US GDP deflator)
Output : output/tables/Table_4.tex
Source : Real World Programs/RealWorldPrograms.ipynb, cells 2-15
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)
import os
import numpy as np
import pandas as pd
import requests

os.chdir('Real World Programs')

# World Bank GDP and population, 2020. The notebook queried the live API on
# every run, so results could drift as the World Bank revises its data. Here
# the first download is saved and reused afterwards.
WB_SNAPSHOT = 'worldbank_gdp_pop_2020.csv'

if os.path.exists(WB_SNAPSHOT):
    wb = pd.read_csv(WB_SNAPSHOT, keep_default_na=False, na_values=[''])
    print(f'Using World Bank snapshot {WB_SNAPSHOT}')
else:
    # GDP  (date=2020 is required: the API now returns only the latest year by default)
    gdp_url = 'https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.CD?format=json&per_page=20000&date=2020'
    gdp_json = requests.get(gdp_url).json()

    # Population
    pop_url = 'https://api.worldbank.org/v2/country/all/indicator/SP.POP.TOTL?format=json&per_page=20000&date=2020'
    pop_json = requests.get(pop_url).json()

    # Second element contains the actual data
    gdp = pd.DataFrame(gdp_json[1])
    pop = pd.DataFrame(pop_json[1])

    # Keep only 2020
    gdp = gdp[gdp['date'] == '2020']
    pop = pop[pop['date'] == '2020']

    # Select variables
    gdp = gdp[['countryiso3code', 'country', 'value']]
    pop = pop[['countryiso3code', 'value']]

    # Rename
    gdp.columns = ['iso3', 'country', 'gdp_current_usd_2020']
    pop.columns = ['iso3', 'population_2020']

    # Country name cleanup
    gdp['country'] = gdp['country'].apply(lambda x: x['value'])

    # Merge
    wb = gdp.merge(pop, on='iso3')
    wb.columns = ['iso3', 'country', 'gdp', 'population']
    if wb.empty:
        raise RuntimeError('World Bank API returned no 2020 rows; not saving snapshot.')
    wb.to_csv(WB_SNAPSHOT, index=False)
    print(f'Downloaded World Bank data; saved snapshot {WB_SNAPSHOT}')

# Convert 2020 GDP (current US$) to 2015 PPP dollars, the units of the policy
# simulation's budgets and survey costs (Tables S1, S2):
#   US$ -> local currency (official exchange rate, 2020)
#       -> PPP dollars (PPP conversion factor, 2020)
#       -> 2015 PPP dollars (US GDP deflator, 2015 / 2020).
# CHANGED: the notebook only deflated US$ GDP with US CPI (no PPP conversion),
# which understated budgets in PPP terms by roughly 2-4x.
from external_data import wb_indicator
xr_2020 = wb_indicator('PA.NUS.FCRF').query('year == 2020').set_index('iso3')['value']
ppp_2020 = wb_indicator('PA.NUS.PPP').query('year == 2020').set_index('iso3')['value']
us_defl = wb_indicator('NY.GDP.DEFL.ZS').query("iso3 == 'USA'").set_index('year')['value']
wb['gdp'] = (wb['gdp'] * wb['iso3'].map(xr_2020) / wb['iso3'].map(ppp_2020)
             * us_defl[2015] / us_defl[2020])
wb = wb.dropna(subset=['gdp'])

print('Countries in WB database: %i' % len(wb))

hhsize = pd.read_csv('HouseholdSize.csv')
hhsize = hhsize.loc[hhsize.groupby('Country')['Year'].idxmax()].reset_index(drop=True)
hhsize = hhsize[['ISO_Code', 'hhsize']]
hhsize.columns = ['iso3', 'hhsize']
print('Countries in household size database: %i' % len(hhsize))

expenditure = pd.read_csv('SPExpenditure.csv', skiprows=2).iloc[:-8]
expenditure = expenditure[['Country code', 'Total Social Assistance']]
expenditure.columns = ['iso3', 'percent_gdp_on_sp']
print('Countries in household ASPIRE database: %i' % len(expenditure))

coverage = pd.read_csv('RegistryCoverage.csv')
coverage = coverage[['Country', 'Coverage']]
coverage.columns = ['country', 'coverage']
coverage['coverage'] = coverage['coverage'].apply(lambda x: float(x[:-1])/100)
print('Countries in registry coverage database: %i' % len(coverage))

optimal = pd.read_csv(INTERMEDIATE / 'targeted_reassessment_utility.csv')
optimal = optimal.rename({'Benefit':'budget_per_hh_screened_round'}, axis=1)
optimal = optimal[optimal['Coverage'] == 30]  # 30% coverage, as in the table note (notebook used 20)
optimal = optimal[['budget_per_hh_screened_round', 'Model refresh naive', 'Data refresh naive', 
                  'Model refresh multiwave', 'Data refresh multiwave', 'refresh share multiwave',
                  'improvement_multiwave_vs_status_quo', 'improvement_standard_vs_status_quo']]

# Merge WB pop/GDP data and household size data
df = wb.merge(hhsize, on='iso3', how='inner')
df['hh'] = df['population']/df['hhsize']
print('Countries after merging WB and household size: %i' % len(df))

# Merge in SP expenditures data
df = df.merge(expenditure, on='iso3', how='inner')
df['sp_exp'] = df['gdp']*(df['percent_gdp_on_sp']/100)
# CHANGED (2026-12-16): administrative costs (11%) are now subtracted inside
# the policy simulation, so budgets here are gross social assistance spending.
print('Countries after merging with ASPIRE: %i' % len(df))

# Merge in registry coverage data
df = df.merge(coverage, on='country', how='inner')
df['hh_in_registry'] = df['hh']*df['coverage']
df['budget_per_hh_screened'] = (df['sp_exp']/df['hh_in_registry']).astype('int')
df['budget_per_hh_screened_full_registry'] = (df['sp_exp']/df['hh']).astype('int')
print('Countries after merging with registry coverage data: %i' % len(df))
df.to_csv(INTERMEDIATE / 'table_4_countries.csv', index=False)

import numpy as np
import pandas as pd

# ============================================================
# 1. Prepare table
# ============================================================

table = df[[
    'country',
    'budget_per_hh_screened',
    'budget_per_hh_screened_full_registry'
]].sort_values('budget_per_hh_screened', ascending=True).copy()

table['budget_per_hh_screened_round'] = (
    table['budget_per_hh_screened']
    .apply(lambda x: 500 if x > 500 else max(10, int(10 * np.round(x / 10))))
)

table = table.merge(
    optimal,
    on='budget_per_hh_screened_round',
    how='inner'
)

table = table[[
    'country',
    'budget_per_hh_screened',
    'Model refresh naive',
    'Data refresh naive',
    'Model refresh multiwave',
    'Data refresh multiwave',
    'refresh share multiwave'
]].copy()


# ============================================================
# 2. Two-level column headers
# ============================================================

table.columns = pd.MultiIndex.from_tuples([
    ('', 'Country'),
    ('', 'Budget per HH screened'),
    ('Periodic reassessment', 'Model refresh'),
    ('Periodic reassessment', 'Data refresh'),
    ('Selective reassessment + multi-wave training', 'Model refresh'),
    ('Selective reassessment + multi-wave training', 'Data refresh'),
    ('Selective reassessment + multi-wave training', 'Share reassessed (%)')
])

display(table)

# ============================================================
# 3. Generate LaTeX
# ============================================================

notes = r"""
\noindent\emph{Notes}: Social assistance expenditure data are taken
from the World Bank ASPIRE database. Data on social registry coverage
levels are taken from \citet{grosh2022revisiting},
\citet{berner2021social}, \citet{beegle2018realizing}, and
\citet{leite2017social}. Data are presented for countries with
available social assistance expenditure and social registry coverage
data. Where social registry coverage data are available from multiple
sources, the most recent source is used. We assume 11\% of each
program's budget goes towards administrative costs
\citep{ortiz2017universal}. The estimated number of households in
each registry is calculated based on population data from the World
Bank \citep{developmentindicators}, average household size
information from the Global Data Lab \citep{globaldatalab2026demographics},
and registry coverage information. Social assistance budgets are
converted from US dollars to local currency using official exchange
rates, converted to PPP, and deflated to 2015 PPP using the US GDP
deflator (all from the World Bank \citep{developmentindicators}). Recommended updating frequencies are based on our
policy choice simulations (Figure \ref{figure:utility}), assuming
program coverage of 30\% and a 10-year program lifecycle; budgets are
rounded to the nearest \$10, and budgets above \$500 per household
screened (the top of the simulated range) use the \$500 policy. Model and
data refresh frequencies are reported in years; 10 means no refresh
within the lifecycle. The share reassessed is the percentage of
registry households re-surveyed in each selective reassessment round
(there are no full sweeps under selective reassessment).
"""

# Format data rows
rows = []

for _, row in table.iterrows():
    values = [
        str(row.iloc[0]).replace('&', r'\&'),
        f"{row.iloc[1]:.0f}",
        f"{row.iloc[2]:.0f}",
        f"{row.iloc[3]:.0f}",
        f"{row.iloc[4]:.0f}",
        f"{row.iloc[5]:.0f}",
        str(row.iloc[6]).replace('%', r'\%')
    ]
    rows.append(" & ".join(values) + r" \\")

body = "\n".join(rows)

latex = r"""
\begin{table}[!htbp]
\centering
\scriptsize
\caption{Recommended Reassessment Policies for Social Assistance Programs}
\label{tab:recommended_policies}

\begin{tabular}{lcccccc}
\toprule
& & \multicolumn{2}{c}{Periodic Reassessment}
& \multicolumn{3}{c}{Selective Reassessment and Multi-Wave Training} \\
\cmidrule(lr){3-4}
\cmidrule(lr){5-7}
Country
& \shortstack{Budget per\\HH Screened}
& \shortstack{Model\\Refresh}
& \shortstack{Data\\Refresh}
& \shortstack{Model\\Refresh}
& \shortstack{Data\\Refresh}
& \shortstack{Share\\Reassessed} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}

\vspace{0.2cm}

\begin{minipage}{\textwidth}
\scriptsize
""" + notes + r"""
\end{minipage}
\end{table}
"""

print(latex)

save_table(latex, '4')
