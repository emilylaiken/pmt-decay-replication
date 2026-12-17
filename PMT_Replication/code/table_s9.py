"""
Table S9: Population and household number growth across panel-years.

NEW: previously compiled by hand. For the first and last wave of each panel:
    households = population / average household size
    household growth = compound annual growth of household counts.
Population: UN World Population Prospects 2024 (the paper cites WPP 2022, no
longer online in the same form). Average household size: Global Data Lab, the
latest estimate at or before the wave year (Peru 2019 uses 2015), or the
earliest after it if there is none (Tanzania 2008 uses 2012).

These growth rates set how fast new households enter the registry in the
register decay analysis (Tables S10, S11); see the check printed at the end.

Inputs : External Data/UN_WPP2024, External Data/GlobalDataLab
Output : output/tables/Table_S9.tex, output/intermediate/household_growth.csv
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import pandas as pd

from external_data import gdl_hhsize_latest, wpp_population

PANELS = {'Ethiopia': (2011, 2015), 'Ghana': (2009, 2017), 'Nigeria': (2010, 2018),
          'Peru': (2015, 2019), 'Tanzania': (2008, 2019), 'Uganda': (2009, 2015)}
WPP_NAME = {'Tanzania': 'United Republic of Tanzania'}
PAPER_GROWTH = {'Ethiopia': 3.18, 'Ghana': 5.68, 'Nigeria': 2.40, 'Peru': 1.68,
                'Tanzania': 6.34, 'Uganda': 3.86}

wpp = wpp_population()
rows = []
for country, years in PANELS.items():
    for year in years:
        pop = wpp[(wpp.location == WPP_NAME.get(country, country))
                  & (wpp.year == year)].population
        if len(pop) != 1:
            raise KeyError(f'WPP population missing for {country} {year}')
        hhsize, hh_year = gdl_hhsize_latest(country, year)
        rows.append(dict(country=country, year=year, population=float(pop.iloc[0]),
                         hhsize=hhsize, hhsize_year=hh_year,
                         households=float(pop.iloc[0]) / hhsize))
df = pd.DataFrame(rows)

growth = {}
for country, (y0, y1) in PANELS.items():
    h0, h1 = (df[(df.country == country) & (df.year == y)].households.iloc[0] for y in (y0, y1))
    growth[country] = 100 * ((h1 / h0) ** (1 / (y1 - y0)) - 1)
df['hh_growth_pct'] = df.apply(lambda r: growth[r.country] if r.year == PANELS[r.country][1]
                               else float('nan'), axis=1)

INTERMEDIATE.mkdir(parents=True, exist_ok=True)
df.to_csv(INTERMEDIATE / 'household_growth.csv', index=False)
print(df.round(2).to_string(index=False))
print('\nHousehold growth p.a. (this script vs paper):')
for c in PANELS:
    print(f'  {c:9s} {growth[c]:5.2f}%  paper {PAPER_GROWTH[c]:.2f}%')

# ============================================================
# LaTeX
# ============================================================

lines = [
    r'\begin{table}[ht]',
    r'\centering',
    r'\footnotesize',
    r'\caption{Population and household number growth across panel-years}',
    r'\label{table:household_growth}',
    r'\begin{tabular}{llrrrr}',
    r'\toprule',
    r'Country & Period & Avg HH size & Population & Households & Avg HH growth p.a. \\',
    r'\midrule',
]
for country in PANELS:
    sub = df[df.country == country]
    for i, (_, r) in enumerate(sub.iterrows()):
        g = f'{r.hh_growth_pct:.2f}\\%' if i == 1 else ''
        name = country if i == 0 else ''
        lines.append(f'{name} & {r.year} & {r.hhsize:.2f} & {r.population:,.0f} & '
                     f'{r.households:,.0f} & {g} \\\\')
lines += [
    r'\bottomrule',
    r'\end{tabular}',
    r'\par\vspace{0.5em}',
    r'\begin{minipage}{0.95\textwidth}\footnotesize',
    r'\textit{Notes:} Population data are from the United Nations World Population '
    r'Prospects 2024 \citep{unpd2024wpp}. Average household size data are from the Global Data Lab '
    r'Demographics database \citep{globaldatalab2026demographics}. The latest available household '
    r'size for Peru 2019 is from 2015, and for Tanzania 2008 it is from 2012. '
    r'Household counts are population divided by average size; household growth is '
    r'the compound annual growth rate of household counts.',
    r'\end{minipage}',
    r'\end{table}',
]
TABLES.mkdir(parents=True, exist_ok=True)
(TABLES / 'Table_S9.tex').write_text('\n'.join(lines) + '\n')
print(f'Saved {TABLES / "Table_S9.tex"}')
