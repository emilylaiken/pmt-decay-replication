"""
Table 2: Panel surveys used in our analysis.

NEW: there was no code for this table. Everything is computed from the
cleaned panels the PMT models are trained on:
  * households = unique hhid;
  * covariates = the PMT features, i.e. all columns except the outcome and the
    non-feature columns the ML code drops (hhid, Weight, Wave, capita);
  * "over N years" = last wave year minus first wave year.

The published Table 2 differs for several countries (older data or a different
covariate definition); the paper should be updated to these values.

Inputs : Data/<country>.csv
Output : output/tables/Table_2.tex (+ Table_2.csv)
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import pandas as pd

OUTCOME = 'Per Capita Consumption'
EXTRAS = ['hhid', 'Weight', 'Wave', 'capita']

WORDS = {2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven',
         8: 'eight', 9: 'nine', 10: 'ten', 11: 'eleven'}

rows = []
for country in COUNTRIES:
    df = pd.read_csv(f'Data/{country}.csv', low_memory=False)
    waves = sorted(int(w) for w in df['Wave'].dropna().unique())
    span = waves[-1] - waves[0]
    covariates = [c for c in df.columns if c not in EXTRAS + [OUTCOME]]
    rows.append({
        'Country': country,
        'Survey Waves': (f'{WORDS[len(waves)].capitalize()} waves over '
                         f'{WORDS.get(span, span)} years: '
                         + ', '.join(str(w) for w in waves)),
        'Households': df['hhid'].nunique(),
        'Social Registry Covariates': len(covariates),
    })

table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(TABLES / 'Table_2.csv', index=False)

body = '\n'.join(
    f"{r['Country']} & {r['Survey Waves']} & {r['Households']:,} & "
    f"{r['Social Registry Covariates']} \\\\"
    for _, r in table.iterrows()
)

latex = r"""
\begin{table}[!htbp]
\centering
\footnotesize
\caption{Panel surveys used in our analysis}
\label{tab:surveys}
\begin{tabular}{llcc}
\toprule
Country & Survey Waves & Households & \shortstack{Social Registry\\Covariates} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}

\vspace{0.2cm}
\begin{minipage}{\textwidth}
\footnotesize
\noindent\emph{Notes}: Summary statistics on the six panel surveys used
throughout our analysis.
\end{minipage}
\end{table}
"""

save_table(latex, '2')
