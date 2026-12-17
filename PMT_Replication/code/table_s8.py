"""
Table S8: Pre-decay accuracy and annual model decay rates for distributionally
robust ML models.

Inputs : AddressingModelDecay/<country>/<seed>.csv, Data/<country>.csv
Output : output/tables/Table_S8.tex (+ CSVs of the table, coefficients, bootstraps)
Source : AddressingModelDecay.ipynb, cell 53 (was in the notebook's scratch section)
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf



# ============================================================
# 1. Settings
# ============================================================

countries = [
    "Ethiopia",
    "Ghana",
    "Nigeria",
    "Peru",
    "Tanzania",
    "Uganda"
]

approaches = [
    "Vanilla LASSO",
    "Multi-wave LASSO",
    "GroupDRO",
    "IRM",
    "Importance reweighting",
    "Conditional shift correction",
    "Time series (lags+differences+variances)"
]

# Shorter display names for the table
approach_labels = {
    "Vanilla LASSO": r"\makecell{Vanilla\\LASSO}",
    "Multi-wave LASSO": r"\makecell{Multi-wave\\LASSO}",
    "GroupDRO": "GroupDRO",
    "IRM": "IRM",
    "Importance reweighting": r"\makecell{Importance\\reweighting}",
    "Conditional shift correction": r"\makecell{Conditional shift\\correction}",
    "Time series (lags+differences+variances)": r"\makecell{Time series\\method}",
}

metrics = {
    "R2": r"$R^2$",
    "Spearman": "Spearman",
    "EER/TER(10)": "TER(10)",
    "EER/TER(30)": "TER(30)"
}

results_root = "AddressingModelDecay"
data_root = "Data"

n_bootstraps = 100


# ============================================================
# 2. Load simulation results (Model Decay only)
# ============================================================

all_results = []

for country in countries:

    wave_labels = sorted(
        pd.read_csv(
            os.path.join(data_root, f"{country}.csv"),
            usecols=["Wave"]
        )["Wave"].dropna().unique()
    )

    year_map = dict(enumerate(wave_labels))

    for seed in range(n_bootstraps):

        file = os.path.join(
            results_root,
            country,
            f"{seed}.csv"
        )

        if not os.path.exists(file):
            print(f"Missing file: {file}")
            continue

        d = pd.read_csv(file)

        required_cols = [
            "Model wave",
            "Data wave",
            "Evaluation wave"
        ]

        if not all(col in d.columns for col in required_cols):
            print(f"Missing wave columns: {file}")
            continue

        # Model decay: keep evaluations where covariates and outcomes
        # come from the same survey wave (Data wave == Evaluation wave)
        d = d[
            d["Data wave"] == d["Evaluation wave"]
        ].copy()

        # Convert wave indices to survey years
        d["Model year"] = d["Model wave"].map(year_map)
        d["Evaluation year"] = d["Evaluation wave"].map(year_map)

        d["Years elapsed"] = (
            d["Evaluation year"] - d["Model year"]
        )

        d["Country"] = country
        d["Bootstrap"] = seed

        all_results.append(d)

if not all_results:
    raise ValueError("No valid simulation results found.")

df = pd.concat(all_results, ignore_index=True)

# Retain wave 0 and forward evaluations
df = df[
    (df["Years elapsed"] >= 0)
    & df["Model year"].notna()
    & df["Evaluation year"].notna()
].copy()

print("Observations:", len(df))
print("Countries:", df["Country"].nunique())
print("Bootstrap runs:", df["Bootstrap"].nunique())


# ============================================================
# 3. Reshape to one row per approach, estimate and write the table
#    (Table 3 layout and method, via common.model_decay_table)
# ============================================================

keys = ["Bootstrap", "Country", "Model year", "Evaluation year", "Years elapsed"]
long = []
for approach in approaches:
    cols = {f"{approach} | {m}": m for m in metrics}
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    part = df[keys + list(cols)].rename(columns=cols)
    part["Approach"] = approach
    long.append(part)
long = pd.concat(long, ignore_index=True)

notes = (
    r"For each modeling approach in Table \ref{tabel:robustmodeldecay}, the "
    r"table reports pre-decay accuracy and the annual rate of model decay, "
    r"with household data held current so that only the model ages. "
    r"Performance is averaged over 100 bootstrap train-test splits. Pre-decay "
    r"accuracy is mean performance at zero years between model training and "
    r"evaluation, with its standard error in parentheses. Annual model decay "
    r"is the coefficient on years elapsed in an OLS regression with separate "
    r"country and evaluation-year fixed effects, with conventional OLS "
    r"standard errors in parentheses. Statistical significance is denoted by "
    r"*** $p<0.01$, ** $p<0.05$, and * $p<0.10$."
)

latex_table, results_df = model_decay_table(
    long, "Approach", approaches,
    {a: approach_labels.get(a, a) for a in approaches}, metrics,
    caption="Pre-decay accuracy and annual model decay rates for distributionally robust ML models",
    label="tab:model_decay_robust", notes=notes, row_header="Evaluation Metric",
    stacked=True)

results_df.to_csv(INTERMEDIATE / "Table_S8_coefficients.csv", index=False)
results_df.to_csv(TABLES / "Table_S8.csv", index=False)
with open(TABLES / "Table_S8.tex", "w") as f:
    f.write(latex_table)
print(latex_table)
