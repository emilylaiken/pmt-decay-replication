"""Loaders and conversions for the public data behind Tables S1, S2, S8 and 4.

Snapshots live in inputs/External Data/ (copied from PMT/External Data/ by
collect_inputs.py; see the README there for sources and download dates).

Cost conversion, as in the notes to Tables S1 and S2:
    nominal US$ in year y
      -> local currency      x official exchange rate (LCU per US$, year y)
      -> PPP dollars, year y / PPP conversion factor (LCU per international $)
      -> 2015 PPP dollars    x US GDP deflator (2015) / US GDP deflator (y)
The paper used IMF WEO 2023 PPP rates and US deflator; we use the World Bank
equivalents (WDI), so values can differ slightly from the published tables.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from common import INPUTS

EXT = INPUTS / 'External Data'
BASE_YEAR = 2015


@lru_cache(maxsize=None)
def wb_indicator(code):
    """World Bank WDI series as a DataFrame with iso3, year, value."""
    rows = json.load(open(EXT / 'WorldBank' / f'{code}.json'))[1]
    df = pd.DataFrame([(r['countryiso3code'], int(r['date']), r['value'])
                       for r in rows], columns=['iso3', 'year', 'value'])
    return df.dropna(subset=['value'])


def wb_value(code, iso3, year, fallback_years=0):
    """Value for one country-year; optionally fall back to the nearest earlier
    year within `fallback_years`. Returns (value, year_used)."""
    df = wb_indicator(code)
    df = df[df.iso3 == iso3].set_index('year')['value']
    for y in range(year, year - fallback_years - 1, -1):
        if y in df.index:
            return float(df[y]), y
    raise KeyError(f'{code}: no value for {iso3} in {year}'
                   + (f' or the {fallback_years} years before' if fallback_years else ''))


def to_2015_ppp(usd_nominal, iso3, year, ppp_fallback_years=1):
    """Convert a nominal US$ amount spent in `year` to 2015 PPP dollars.
    Returns (value, notes) where notes lists any fallbacks used."""
    notes = []
    xr, _ = wb_value('PA.NUS.FCRF', iso3, year)
    ppp, ppp_year = wb_value('PA.NUS.PPP', iso3, year, ppp_fallback_years)
    if ppp_year != year:
        notes.append(f'PPP factor for {iso3} from {ppp_year}')
    defl_y, _ = wb_value('NY.GDP.DEFL.ZS', 'USA', year)
    defl_base, _ = wb_value('NY.GDP.DEFL.ZS', 'USA', BASE_YEAR)
    return usd_nominal * xr / ppp * defl_base / defl_y, notes


def population(iso3, year):
    return wb_value('SP.POP.TOTL', iso3, year)[0]


@lru_cache(maxsize=None)
def un_household_size():
    """UN DESA Household Size and Composition 2022: one row per estimate with
    iso3, year and average household size."""
    import openpyxl
    wb = openpyxl.load_workbook(
        EXT / 'UN_HouseholdSize' / 'undesa_pd_2022_hh-size-composition.xlsx',
        read_only=True)
    rows = list(wb['HH size and composition 2022'].iter_rows(values_only=True))
    hdr = rows[4]
    i_iso = hdr.index('ISO Code')
    i_date = hdr.index('Reference date (dd/mm/yyyy)')
    i_size = hdr.index('Average household size (number of members)')
    out = []
    for r in rows[5:]:
        size, date, iso = r[i_size], r[i_date], r[i_iso]
        if size in (None, '..') or date is None or iso is None:
            continue
        year = date.year if hasattr(date, 'year') else int(str(date)[-4:])
        out.append((int(iso), year, float(size)))
    return pd.DataFrame(out, columns=['iso_num', 'year', 'hhsize'])


# UN files use numeric ISO codes.
ISO_NUM = {'AFG': 4, 'BGD': 50, 'COL': 170, 'CRI': 188, 'ETH': 231,
           'GTM': 320, 'IRQ': 368, 'KGZ': 417, 'MWI': 454, 'MMR': 104,
           'NPL': 524, 'NIC': 558, 'NER': 562, 'NGA': 566, 'TZA': 834,
           'UGA': 800, 'PER': 604, 'YEM': 887}


def un_hhsize_nearest(iso3, year):
    """UN average household size from the survey closest to `year` (ties go to
    the earlier survey; several estimates in one year are averaged).
    Returns (hhsize, year_used)."""
    df = un_household_size()
    df = df[df.iso_num == ISO_NUM[iso3]].groupby('year')['hhsize'].mean()
    if df.empty:
        raise KeyError(f'No UN household size for {iso3}')
    gaps = pd.Series(np.abs(df.index - year), index=df.index)
    best = gaps[gaps == gaps.min()].index.min()
    return float(df[best]), int(best)


@lru_cache(maxsize=None)
def gdl_household_size():
    """Global Data Lab national average household size, wide by year."""
    df = pd.read_csv(EXT / 'GlobalDataLab' / 'GDL-Average-household-size-data.csv')
    return df[df.Level == 'National'].set_index('Country')


def gdl_hhsize_latest(country, year):
    """Latest Global Data Lab estimate at or before `year`; if none, the
    earliest after it. Returns (hhsize, year_used)."""
    row = gdl_household_size().loc[country]
    vals = {int(c): v for c, v in row.items() if c.isdigit() and pd.notna(v)}
    before = [y for y in vals if y <= year]
    y = max(before) if before else min(vals)
    return float(vals[y]), y


@lru_cache(maxsize=None)
def wpp_population():
    """UN World Population Prospects 2024 estimates: total population on
    1 July, by location name and year (persons)."""
    import openpyxl
    wb = openpyxl.load_workbook(
        EXT / 'UN_WPP2024' / 'WPP2024_GEN_F01_DEMOGRAPHIC_INDICATORS_COMPACT.xlsx',
        read_only=True)
    out, hdr = [], None
    for row in wb['Estimates'].iter_rows(values_only=True):
        if hdr is None:
            if row and 'Year' in row:
                hdr = list(row)
                i_name = hdr.index('Region, subregion, country or area *')
                i_year = hdr.index('Year')
                i_pop = [i for i, c in enumerate(hdr) if c and
                         str(c).startswith('Total Population, as of 1 July')][0]
            continue
        if row[i_year] is None or row[i_pop] in (None, '...'):
            continue
        out.append((row[i_name], int(row[i_year]), float(row[i_pop]) * 1000))
    return pd.DataFrame(out, columns=['location', 'year', 'population'])
