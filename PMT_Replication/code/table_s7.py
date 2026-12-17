"""
Table S7: Examples of no-decay welfare impacts.

CHANGED: now uses the same data as Table 3 (Lasso, selective reassessment
pipeline, 0% updated). The notebook version used Results/Stepwise.

Inputs : same as Table 3
Output : output/tables/Table_S7.tex
Source : Decay Parameterization.ipynb, cell 15
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

# ============================================================
# Table S5: Examples of no-decay welfare impacts
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# 1. Settings
# ============================================================

model = 'Lasso'

coverage_levels = QUOTAS
benefit_levels = [10, 100, 500, 1000]

output_dir = TABLES
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. Load results and restrict to no decay
# ============================================================

df = get_table3_results(COUNTRIES, model, update_share=0.0).copy()

df = df.loc[
    (df['Model time gap'] == 0)
    & (df['Data time gap'] == 0)
].copy()

print(f'No-decay observations: {len(df)}')

if df.empty:
    raise ValueError('No observations with zero model and data decay.')

# ============================================================
# 3. Calculate average welfare impacts
# ============================================================

results = []

for coverage in coverage_levels:

    row = {
        'Coverage': f'{coverage}% coverage'
    }

    for benefit in benefit_levels:

        col = f'Utility({coverage}, {benefit}) mean'

        if col not in df.columns:
            raise KeyError(f'Missing column: {col}')

        values = pd.to_numeric(
            df[col], errors='coerce'
        ).replace([np.inf, -np.inf], np.nan).dropna()

        # Average across no-decay observations
        mean_utility = values.mean()

        # Convert proportion to percentage
        row[f'${benefit} benefits'] = (
            f'{100 * mean_utility:.1f}%'
            if pd.notna(mean_utility)
            else 'NA'
        )

    results.append(row)

table = pd.DataFrame(results)

# ============================================================
# 4. Display table
# ============================================================

display(table)

# ============================================================
# 5. Export LaTeX
# ============================================================

latex_rows = []

for _, row in table.iterrows():

    values = [
        row['Coverage'],
        *[
            row[f'${benefit} benefits']
            for benefit in benefit_levels
        ]
    ]

    latex_rows.append(
        ' & '.join(str(v).replace('%', r'\%') for v in values) + r' \\'
    )

latex_body = '\n'.join(latex_rows)

latex = (
    r"""
\begin{table}[!htbp]
\centering
\small
\caption{Examples of no-decay welfare impacts}
\label{tab:no_decay_welfare}

\begin{tabular}{lcccc}
\toprule
& \$10 benefits
& \$100 benefits
& \$500 benefits
& \$1000 benefits \\
\midrule
"""
    + latex_body
    + r"""
\bottomrule
\end{tabular}

\vspace{0.2cm}

\begin{minipage}{0.95\textwidth}
\footnotesize
\noindent\emph{Notes}: Average social welfare impact
(improvement over the status quo) for two different
coverage levels and four different benefit sizes.
Benefit sizes are measured in USD 2015 PPP and represent
the yearly benefits to targeted households (not the
benefits per household in the registry).
\end{minipage}
\end{table}
"""
)

output_path = save_table(latex, 'S7')

print(latex)
print(f'\nSaved LaTeX table to: {output_path}')
