# External data for Tables S1, S2, S8 (and Table 4)

Public datasets saved as snapshots so the survey-cost and household-growth
tables can be computed rather than typed in. Downloaded 14 December 2026
unless noted.

| Folder / file | Source | Used for | Status |
|---|---|---|---|
| `WorldBank/PA.NUS.FCRF.json` | World Bank WDI API: official exchange rate (LCU per US$, period average), all countries, 2000–2023 (WDI last updated 2026-11-11) | S1, S2: nominal US$ → local currency | downloaded |
| `WorldBank/PA.NUS.PPP.json` | World Bank WDI API: PPP conversion factor, GDP (LCU per international $), 2000–2023 | S1, S2: local currency → PPP (stand-in for IMF `PPPEX`) | downloaded; Yemen 2014 missing |
| `WorldBank/NY.GDP.DEFL.ZS.json` | World Bank WDI API: GDP deflator, 2000–2023 (US series used) | S1, S2: rebase to 2015 dollars (stand-in for IMF US GDP deflator) | downloaded |
| `WorldBank/SP.POP.TOTL.json` | World Bank WDI API: total population, 2000–2023 | S2: households per country | downloaded |
| `UN_HouseholdSize/undesa_pd_2022_hh-size-composition.xlsx` | UN DESA Population Division, Household Size and Composition 2022 | S2 (and Table 4): average household size | downloaded; all 18 S2 countries covered |
| `UN_HouseholdSize/undesa_pd_2019_houseshold_size_and_composition_dataset.xlsx` | UN DESA, Household Size and Composition 2019 | earlier edition, for comparison | downloaded |
| `UN_WPP2024/WPP2024_GEN_F01_DEMOGRAPHIC_INDICATORS_COMPACT.xlsx` | UN World Population Prospects **2024**, demographic indicators (total population, 1 July) | S8: population | downloaded by hand. The paper cites WPP 2022; WPP 2024 populations differ by −1.2% to +3.5% for the S8 country-years (Nigeria +3.3–3.5%), with almost no effect on growth rates |
| `GlobalDataLab/GDL-Average-household-size-data.csv` | Global Data Lab Area Database: average household size, national and subnational, 1992–2023 | S8: household size | downloaded by hand; matches every S8 value |
| `IMF/` (not used) | IMF World Economic Outlook database, April 2023 vintage: `PPPEX` for all countries, `NGDP_D` for the United States | S1, S2 exactly as in the paper | not used: World Bank PPP factors and US deflator are used instead |

Notes
- The paper cites the IMF WEO 2023 for PPP rates and the US GDP deflator. The
  World Bank PPP factors are based on the latest ICP round, so results with
  them can differ somewhat from the paper; with the IMF file the paper's
  numbers can be matched more closely.
- The paper cites UN household size data from 2017. That edition is no
  longer online; the 2022 and 2019 editions include the earlier estimates.
- The nominal survey costs (S1: 8 PMT surveys from four papers; S2: 18 LSMS
  surveys from Kilic et al. 2017) are entered from the paper's tables in
  `SurveyCosts/pmt_survey_costs.csv` and `SurveyCosts/consumption_survey_costs.csv`,
  with the paper's converted values alongside for comparison. They are not
  downloads; spot-check against the original papers.
- The IMF folder was not created: World Bank PPP factors and US GDP deflator
  are used instead (decision, 14 December 2026).
