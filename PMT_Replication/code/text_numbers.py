"""
Numbers quoted in the text of the paper, recomputed from the replication
outputs and printed next to where they appear.

Most numbers in the text are read straight off a table; this script covers
those too, plus the ones that are derived (ratios, ranges, shares) or that
come from intermediate results that no table shows.

Inputs : output/intermediate/*.csv and output/tables/Table_5.csv, written by
         the table and figure scripts (run run_all.py first), plus
         TargetedReassessment/instability_prediction_accuracy (Figure S7 AUC).
Outputs: output/text_numbers.txt (also printed)
"""

from common import *  # noqa: F401,F403  (paths, helpers; cwd = inputs/)

import re
import numpy as np
import pandas as pd

I = INTERMEDIATE
lines = []


def out(text=''):
    lines.append(text)
    print(text)


def section(title):
    out()
    out('=' * 72)
    out(title)
    out('=' * 72)


def pct(x, d=1):
    return f'{100 * x:.{d}f}%'


def first_float(cell):
    return float(re.match(r'\s*(-?[\d.]+)', str(cell)).group(1))


def coef(cell):
    return float(re.match(r'\s*(-?[\d.]+)', str(cell)).group(1))


# ============================================================
# Table 3: combined and decomposed decay (abstract, intro, 3.1, discussion)
# ============================================================
t3 = pd.read_csv(I / 'table_3_results.csv')
# Utility rows are named e.g. 'Utility(30, 1000) mean'; index them as 'Utility(30)'.
t3['Metric'] = t3['Metric'].str.replace(r'^Utility\((\d+),.*$', r'Utility(\1)', regex=True)
t3 = t3.set_index('Metric')

section('Table 3 (abstract, intro, Section 3.1, discussion)')
r2, ter10, ter30 = t3.loc['R2'], t3.loc['EER/TER(10)'], t3.loc['EER/TER(30)']
out(f"R2 combined decay: {-100 * r2['Combined coef']:.1f} pp per year "
    f"(pre-decay R2 {pct(r2['Pre-decay accuracy'])})")
out(f"TER combined decay: {100 * ter10['Combined coef']:.2f} pp (10%), "
    f"{100 * ter30['Combined coef']:.2f} pp (30%) per year")
out(f"Pre-decay TER: {pct(ter10['Pre-decay accuracy'])} (10%), "
    f"{pct(ter30['Pre-decay accuracy'])} (30%)")
five = 5 * 100 * ter30['Combined coef']
out(f"PROGRESA: five years x {100 * ter30['Combined coef']:.2f} = {five:.1f} pp; "
    f"x 2.6 million households = {five / 100 * 2.6e6:,.0f}")
for q in (30, 10):
    u = t3.loc[f'Utility({q})']
    share = -u['Combined coef'] / u['Pre-decay accuracy']
    out(f"Utility({q}): {pct(u['Pre-decay accuracy'])} when current, falls "
        f"{-100 * u['Combined coef']:.2f} pp per year = {pct(share)} of its impact "
        f"per year, {pct(5 * share, 0)} over five years")
out(f"Data vs model decay, TER(30): {100 * ter30['Data coef']:.2f} vs "
    f"{100 * ter30['Model coef']:.2f} pp per year (ratio "
    f"{ter30['Data coef'] / ter30['Model coef']:.1f}; data share "
    f"{pct(ter30['Data coef'] / (ter30['Data coef'] + ter30['Model coef']), 0)})")
out(f"Data vs model decay, TER(10): {100 * ter10['Data coef']:.2f} vs "
    f"{100 * ter10['Model coef']:.2f} pp (model p = {ter10['Model p']:.2f}; data "
    f"share {pct(ter10['Data coef'] / (ter10['Data coef'] + ter10['Model coef']), 0)})")
sp = t3.loc['Spearman']
out(f"Spearman: data {sp['Data coef']:.4f}, model {sp['Model coef']:.4f}")
out(f"R2: model {-100 * r2['Model coef']:.2f}, data {-100 * r2['Data coef']:.2f} pp per year")

# ============================================================
# Table S3: country heterogeneity (3.1)
# ============================================================
section('Table S3 (Section 3.1, country heterogeneity)')
s3 = pd.read_csv(I / 'table_s3_results.csv')
for metric, scale, label in [('R2', -100, 'R2 decline'), ('EER/TER(30)', 100, 'TER(30) increase')]:
    d = s3[s3['Metric'] == metric].assign(v=lambda x: scale * x['Coefficient'])
    lo, hi = d.loc[d['v'].idxmin()], d.loc[d['v'].idxmax()]
    out(f"{label}: {lo['v']:.2f} pp ({lo['Country']}) to {hi['v']:.2f} pp ({hi['Country']})")

# ============================================================
# Table S5: alternative ML models (3.1.3)
# ============================================================
section('Table S5 (Section 3.1.3)')
s5 = pd.read_csv(I / 'table_s5_results.csv')
r2_0 = s5[(s5['Metric'] == 'R2') & (s5['Horizon'] == '0 years')].set_index('Model')['Mean']
out(f"Baseline R2: OLS approaches {r2_0[['OLS', 'Stepwise']].min():.2f}-"
    f"{r2_0[['OLS', 'Stepwise']].max():.2f}; others "
    f"{r2_0[['Lasso', 'Random_Forest', 'Gradient_Boosting']].min():.2f}-"
    f"{r2_0[['Lasso', 'Random_Forest', 'Gradient_Boosting']].max():.2f} "
    f"(Lasso {r2_0['Lasso']:.2f}, RF {r2_0['Random_Forest']:.2f}, GB {r2_0['Gradient_Boosting']:.2f})")
r2_7 = s5[(s5['Metric'] == 'R2') & (s5['Horizon'] == '7+ years')].set_index('Model')['Mean']
out(f"R2 after 7+ years: Lasso {r2_7['Lasso']:.2f}, RF {r2_7['Random_Forest']:.2f}, "
    f"GB {r2_7['Gradient_Boosting']:.2f}")

# ============================================================
# Table 4 and the policy simulation (intro, 3.2, 3.3.3, discussion, App. B)
# ============================================================
section('Table 4 and the policy simulation (intro, Sections 3.2 and 3.3.3, App. B)')
t4 = pd.read_csv(I / 'table_4_countries.csv')
require_costs()
med = t4['hh_in_registry'].median()
out(f"Table 4 countries: {len(t4)}; median registry households {med:,.0f}; median "
    f"PMT sweep cost ${med * COST_SWEEP / 1e6:.0f} million (2015 PPP, at ${COST_SWEEP:.2f})")
out(f"Survey costs used: PMT sweep ${COST_SWEEP:.2f}, consumption survey ${COST_SPS:.2f} "
    f"per registry household")

pu = pd.read_csv(I / 'policy_utility.csv').sort_values(['Coverage', 'Benefit'])
for cov in QUOTAS:
    d = pu[pu['Coverage'] == cov]
    yearly = d[(d['Model refresh naive'] == 1) & (d['Data refresh naive'] == 1)]
    # first budget from which the full sweep is yearly for every higher budget
    start = next(b for b in d['Benefit'] if ((yearly['Benefit'] >= b).sum()
                                             == (d['Benefit'] >= b).sum()))
    none = d[(d['Model refresh naive'] == 10) & (d['Data refresh naive'] == 10)]['Benefit']
    g = d['improvement_standard_vs_status_quo']
    out(f"{cov}% coverage, full sweep: yearly model + sweep from ${start}; no refresh at "
        f"budgets {none.tolist()}; gain over status quo {g.min():.1f}-{g.max():.1f}% "
        f"(${d.loc[g.idxmax(), 'Benefit']}: {g.max():.1f}%; $500: "
        f"{d.loc[d['Benefit'] == 500, 'improvement_standard_vs_status_quo'].iloc[0]:.1f}%); "
        f"under 1% at {d.loc[g < 1, 'Benefit'].tolist()}")
    below = d[d['Benefit'] < start]
    below = below[below['Model refresh naive'] < 10]
    out(f"   below that: model every {below['Model refresh naive'].min()}-"
        f"{below['Model refresh naive'].max()} years, sweeps every "
        f"{below['Data refresh naive'].min()}-{below[below['Data refresh naive'] < 10]['Data refresh naive'].max()} years")
    sel = d[d['Data refresh targeted'] < 10]
    out(f"   selective: share {sel['refresh share targeted'].min():.0%}-"
        f"{sel['refresh share targeted'].max():.0%}; by budget (share, data refresh): "
        + ', '.join(f"${b}: {s:.0%}/{r}y" for b, s, r in
                    zip(d['Benefit'], d['refresh share targeted'], d['Data refresh targeted'])
                    if b in (10, 20, 30, 40, 80, 90, 100, 150, 270, 280, 500)))
    mw_sq = d['improvement_multiwave_vs_status_quo']
    mw_std = d.set_index('Benefit')['improvement_multiwave_vs_standard']
    diff = 100 * (d['utility_multiwave'] - d['utility_targeted'])
    yearly_data_mw = d[d['Data refresh multiwave'] == 1]['Benefit'].min()
    out(f"   combined (selective + multi-wave) vs status quo {mw_sq.min():.1f}-{mw_sq.max():.1f}%; "
        f"vs full sweep {mw_std.min():.1f}-{mw_std.max():.1f}% "
        f"(${10}: {mw_std[10]:.1f}%, $500: {mw_std[500]:.1f}%); multi-wave minus selective "
        f"alone {diff.min():.2f} to {diff.max():.2f} pp of utility; yearly data refresh from ${yearly_data_mw}")

pak = t4.loc[t4['budget_per_hh_screened'].idxmin()]
out(f"Smallest Table 4 budget: {pak.get('country', pak.iloc[0])} ${pak['budget_per_hh_screened']}")

# Item E: the alternative (cyclical) approach of Appendix B, at Table 4 budgets
s8 = pd.read_csv(I / 'figure_s8_policy_ranges.csv')
s8 = s8[s8['Coverage'] == 30]


def cyc(b):
    b = min(max(10, int(round(b / 10.0) * 10)), int(s8['Max benefit'].max()))
    x = s8[(s8['Min benefit'] <= b) & (s8['Max benefit'] >= b)].iloc[0]
    return int(x['Model refresh']), int(x['Data refresh'])


# Table 4 budgets are gross of the 11% administrative costs (2026-12-16);
# Figure S8's scale is net of them.
pols = (t4['budget_per_hh_screened'] * 0.89).apply(cyc)
out(f"Appendix B approach (30% coverage): {sum(max(p) <= 2 for p in pols)} of {len(t4)} "
    f"countries update both model and data every 1-2 years")

# ============================================================
# Table 5 (3.3.1)
# ============================================================
section('Table 5 (Section 3.3.1)')
t5 = pd.read_csv(TABLES / 'Table_5.csv')
for metric in ['TER(30)', '$R^2$']:
    d = t5[t5['Metric'] == metric]
    for h in ['1–3 years', '4–6 years', '7+ years']:
        row = d[d['Horizon'] == h].iloc[0]
        vals = {c: first_float(row[c]) for c in t5.columns[2:]}
        others = [v for c, v in vals.items() if c != 'Vanilla LASSO']
        out(f"{metric} {h}: vanilla {vals['Vanilla LASSO']:.3f}; alternatives "
            f"{min(others):.3f}-{max(others):.3f}; multi-wave {vals['Multi-wave LASSO']:.3f}")

# ============================================================
# Figure 3 (3.3.2, 3.3.3)
# ============================================================
section('Figure 3 (Sections 3.3.2 and 3.3.3)')
f3 = pd.read_csv(I / 'figure_3_decay_rates.csv')
for metric in ['EER/TER(10)', 'EER/TER(30)']:
    d = f3[f3['Metric'] == metric]
    rate = lambda s, sh: d[(d['Strategy'] == s) & (np.isclose(d['Update Share'], sh))]['Decay Rate'].iloc[0]
    base = rate('random', 0.0)
    r = {s: rate(s, 0.2) for s in ['random', 'PMT_Threshold_Distance', 'Prediction_PMT']}
    removed = {s: base - v for s, v in r.items()}
    out(f"{metric}: no reassessment {100 * base:.2f} pp/yr; 20% random {100 * r['random']:.2f}, "
        f"closest to cut-off {100 * r['PMT_Threshold_Distance']:.2f}, predicted "
        f"{100 * r['Prediction_PMT']:.2f}")
    out(f"   decay removed vs random: cut-off {removed['PMT_Threshold_Distance'] / removed['random']:.1f}x, "
        f"predicted {removed['Prediction_PMT'] / removed['random']:.1f}x; share of decay removed: "
        f"cut-off {pct(removed['PMT_Threshold_Distance'] / base, 0)}, predicted "
        f"{pct(removed['Prediction_PMT'] / base, 0)} (per cost vs full sweep: "
        f"{removed['PMT_Threshold_Distance'] / base / 0.2:.2f}x)")

# ============================================================
# Figure S7 AUC (footnote in 3.3.2)
# ============================================================
section('Figure S7 AUC (footnote, Section 3.3.2)')
root = 'TargetedReassessment/instability_prediction_accuracy/Prediction_PMT'
frames = []
for c in COUNTRIES:
    a = pd.concat([pd.read_csv(f'{root}/{c}_{i}.csv') for i in range(100)])
    frames.append(a.groupby(['country', 'approach', 'Model wave index', 'Evaluation wave index'],
                            as_index=False).mean(numeric_only=True))
auc = pd.concat(frames)
m = auc.groupby('country')[['targeted_difference_10_auc', 'targeted_difference_30_auc']].mean()
out(f"Country-average AUC across countries and quotas: {m.values.min():.2f}-{m.values.max():.2f}")

# ============================================================
# Figures S4 and S5 (3.3.1 and captions)
# ============================================================
section('Figures S4 and S5 (Section 3.3.1 and captions)')
s4 = pd.read_csv(I / 'figure_s4_quintile_changes.csv').groupby('country')['Share changed'].mean()
s5f = pd.read_csv(I / 'figure_s5_quintile_persistence.csv').groupby('country')['Share same'].mean()
out(f"Share changing correlation quintile: {pct(s4.min())} ({s4.idxmin()}) to "
    f"{pct(s4.max())} ({s4.idxmax()})")
out(f"Share in same change quintile: {pct(s5f.min())} ({s5f.idxmin()}) to "
    f"{pct(s5f.max())} ({s5f.idxmax()})")

# ============================================================
# Appendix C (register decay) and Appendix D (discriminator)
# ============================================================
section('Appendix C (Tables S10, S11) and Appendix D (Figure S9)')
s10 = pd.read_csv(I / 'table_s10_results.csv')
s10['Metric'] = s10['Metric'].ffill()
u30 = s10[(s10['Metric'] == 'EER(30)') & (s10['Series'] == 'Empirical')].iloc[0]
on, mid, sweep = (coef(u30[c]) for c in
                  ['On-demand registration', 'Survey sweep & steady coverage', 'Survey sweep'])
out(f"Uganda EER(30), observed split-offs: {on:.3f} (on-demand) -> {sweep:.3f} (sweep); "
    f"increase {sweep - on:.3f} = {pct((sweep - on) / on, 0)} of on-demand; middle column "
    f"{mid:.3f}")
s11 = pd.read_csv(I / 'table_s11_results.csv').set_index('Metric')
for q in ['EER(10)', 'EER(30)']:
    on11, mid11, sw11 = (coef(s11.loc[q, c]) for c in
                         ['On-demand registration', 'Survey sweep & steady coverage', 'Survey sweep'])
    out(f"All countries {q}: {on11:.3f} -> {sw11:.3f} (x{sw11 / on11:.1f}; difference "
        f"{sw11 - on11:.3f}); middle {mid11:.3f}")
disc = pd.read_csv(I / 'discriminator_auc.csv')
dm = disc.groupby('country')['AUC'].mean()
out(f"Discriminator AUC, country averages: {dm.min():.2f} ({dm.idxmin()}) to "
    f"{dm.max():.2f} ({dm.idxmax()})")

(REPL_ROOT / 'output' / 'text_numbers.txt').write_text('\n'.join(lines) + '\n')
