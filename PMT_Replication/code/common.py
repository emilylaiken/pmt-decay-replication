"""
Shared paths and helpers for the replication scripts.

Every script does `from common import *`, which:
  * switches matplotlib to a non-interactive backend,
  * changes the working directory to inputs/, so the relative input paths
    copied from the original notebooks ('Data/...', 'Results/...',
    'TargetedReassessment/...') resolve unchanged,
  * exposes TABLES / FIGURES / INTERMEDIATE output folders (absolute paths).
"""

import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

REPL_ROOT = Path(__file__).resolve().parents[1]
INPUTS = REPL_ROOT / 'inputs'
OUTPUT = REPL_ROOT / 'output'
TABLES = OUTPUT / 'tables'
FIGURES = OUTPUT / 'figures'
INTERMEDIATE = OUTPUT / 'intermediate'

for _d in (TABLES, FIGURES, INTERMEDIATE):
    _d.mkdir(parents=True, exist_ok=True)

if not INPUTS.exists():
    raise FileNotFoundError(
        f'{INPUTS} not found. Run `python collect_inputs.py` first.'
    )
os.chdir(INPUTS)

COUNTRIES = ['Ethiopia', 'Ghana', 'Nigeria', 'Peru', 'Tanzania', 'Uganda']

# Survey costs per household in the registry, 2015 USD PPP: the medians of
# Tables S1 (PMT survey) and S2 (consumption survey), computed by table_s1.py
# and table_s2.py, which run_all.py runs first. (Paper values: 13.31, 3.33.)
def _cost_median(fname, col):
    f = INTERMEDIATE / fname
    return float(pd.read_csv(f)[col].median()) if f.exists() else None


COST_SWEEP = _cost_median('survey_costs_pmt.csv', 'cost_per_hh_2015ppp')
COST_SPS = _cost_median('survey_costs_consumption.csv', 'cost_per_registry_hh_2015ppp')


def require_costs():
    if COST_SWEEP is None or COST_SPS is None:
        raise RuntimeError('Survey cost medians not found: run table_s1.py and '
                           'table_s2.py first (run_all.py does this).')

# Directory with the main analysis results: Lasso predictions from the
# selective reassessment pipeline (TargetedReassessment.ipynb sections 1-3).
TARGETED_LASSO_DIR = Path(
    'TargetedReassessment/ml_results_aggregated/Prediction_PMT/Lasso'
)


def display(obj):
    """Stand-in for IPython's display() so notebook code runs as a script."""
    print(obj)


def stars(p):
    if p < 0.01:
        return '***'
    elif p < 0.05:
        return '**'
    elif p < 0.1:
        return '*'
    return ''


def get_table3_results(countries=COUNTRIES, model='Lasso', update_share=0.0):
    """
    Main-analysis results used by Table 3 (and Tables S3, S4, S7, Figs 1, S1,
    S3, S8): Lasso PMT predictions with `update_share` of household data
    refreshed. With update_share = 0.0 the selection strategy is irrelevant;
    the targeted_difference files are used.

    Coverage-specific metrics (EER/TER(c), Utility(c, b)) are taken from the
    file for coverage c; R2 and Spearman do not depend on coverage.
    (Originally `get_results` in Decay Parameterization.ipynb, cell 2.)
    """
    model_dir = TARGETED_LASSO_DIR.parent / model
    coverages = QUOTAS
    results = []

    for country in countries:
        country_dfs = {}
        for coverage in coverages:
            path = (model_dir
                    / f'{country}_targeted_difference_{coverage}_{update_share}.csv')
            if not path.exists():
                raise FileNotFoundError(f'Missing results file: {path}')
            country_dfs[coverage] = pd.read_csv(path)

        country_result = country_dfs[10].copy()
        for coverage in coverages:
            source = country_dfs[coverage]
            metric_columns = [
                col for col in source.columns
                if col.startswith(f'EER/TER({coverage})')
                or col.startswith(f'Utility({coverage},')
            ]
            if len(source) != len(country_result):
                raise ValueError(
                    f'Row count mismatch for {country}, coverage {coverage}')
            for col in metric_columns:
                country_result[col] = source[col].to_numpy()

        country_result['country'] = country
        results.append(country_result)

    return pd.concat(results, ignore_index=True)


def get_model_results(countries, model):
    """
    Five-model comparison results from the ML/ server runs
    (Results/<model>/<country>.csv). Used by Table S5 and Fig S2.
    (Originally `get_results` in Decay Parameterization.ipynb, cell 12.)
    """
    results = []
    for country in countries:
        country_result = pd.read_csv(f'Results/{model}/{country}.csv')
        country_result['country'] = country
        results.append(country_result)
    return pd.concat(results)


# Program coverage / eligibility quotas used throughout the paper.
QUOTAS = [10, 30]


def fe_decay_fit(df, outcome, gaps=('Model time gap',), country_col='country',
                 year_col='Evaluation year'):
    """
    Standard decay regression used everywhere in the paper:

        outcome ~ gap(s) + country FE + evaluation-year FE

    Separate (additive) country and evaluation-year fixed effects, no
    interaction between model and data gaps, conventional OLS standard errors.
    Country FE are dropped automatically when there is a single country.
    Returns the statsmodels results object.
    """
    import statsmodels.formula.api as smf

    d = df.rename(columns={outcome: '_y', country_col: '_country',
                           year_col: '_year'}).copy()
    rhs = []
    for i, g in enumerate(gaps):
        d[f'_g{i}'] = d[g]
        rhs.append(f'_g{i}')
    if d['_country'].nunique() > 1:
        rhs.append('C(_country)')
    if d['_year'].nunique() > 1:
        rhs.append('C(_year)')
    fit = smf.ols('_y ~ ' + ' + '.join(rhs), data=d).fit()
    # Expose coefficients under the original gap names
    fit.gap_params = {g: fit.params[f'_g{i}'] for i, g in enumerate(gaps)}
    fit.gap_bse = {g: fit.bse[f'_g{i}'] for i, g in enumerate(gaps)}
    return fit


def fe_decay_line(df, outcome, gap='Model time gap', x_max=None, **kwargs):
    """
    Decay line for plotting, consistent with Table 3: starts at pre-decay
    accuracy (mean outcome at gap 0) and falls at the fixed-effects slope.
    The 95% band reflects uncertainty in the slope.
    Returns a DataFrame with columns gap, mean, lower, upper.
    """
    fit = fe_decay_fit(df, outcome, gaps=(gap,), **kwargs)
    slope, se = fit.gap_params[gap], fit.gap_bse[gap]
    intercept = df.loc[df[gap] == 0, outcome].mean()
    x_max = df[gap].max() if x_max is None else x_max
    g = np.arange(0, x_max + 1)
    return pd.DataFrame({'gap': g,
                         'mean': intercept + slope * g,
                         'lower': intercept + (slope - 1.96 * se) * g,
                         'upper': intercept + (slope + 1.96 * se) * g})


def save_table(latex, number):
    """Write a LaTeX table as output/tables/Table_<number>.tex."""
    path = TABLES / f'Table_{number}.tex'
    path.write_text(latex)
    print(f'Saved {path.relative_to(REPL_ROOT)}')
    return path


def save_figure(fig_or_plt, number, **kwargs):
    """Save a figure as output/figures/Figure_<number>.pdf."""
    path = FIGURES / f'Figure_{number}.pdf'
    kwargs.setdefault('bbox_inches', 'tight')
    fig_or_plt.savefig(path, **kwargs)
    print(f'Saved {path.relative_to(REPL_ROOT)}')
    return path


# Directions for label_bubble: (dx, dy, ha, va)
_LABEL_DIRS = {
    'right': (1, 0, 'left', 'center'), 'left': (-1, 0, 'right', 'center'),
    'up': (0, 1, 'center', 'bottom'), 'down': (0, -1, 'center', 'top'),
    'upright': (0.75, 0.75, 'left', 'bottom'), 'upleft': (-0.75, 0.75, 'right', 'bottom'),
    'downright': (0.75, -0.75, 'left', 'top'), 'downleft': (-0.75, -0.75, 'right', 'top'),
}


def label_bubble(ax, x, y, text, size, direction='right', fontsize=11, pad=3):
    """Write `text` just outside a scatter bubble of marker area `size`
    (points^2) at (x, y), on the side given by `direction` (see _LABEL_DIRS).
    Used by Figures S3 and S8, whose label positions are set by hand so that
    labels do not overlap bubbles."""
    dx, dy, ha, va = _LABEL_DIRS[direction]
    r = np.sqrt(size) / 2 + pad          # bubble radius in points, plus padding
    ax.annotate(text, xy=(x, y), xytext=(dx * r, dy * r), textcoords='offset points',
                ha=ha, va=va, fontsize=fontsize, zorder=5)


def place_bubble_labels(fig, specs, fontsize=11, pad=3,
                        order=('right', 'left', 'up', 'down',
                               'upright', 'downright', 'upleft', 'downleft'),
                        reach=(1.0, 1.5, 2.1)):
    """Place bubble labels automatically so they overlap no bubble and no other
    label (CHANGED 2026-12-19: replaces hand-set label positions in Figures S3
    and S8, which went stale whenever the policies changed).

    specs: list of (ax, x, y, text, size) with marker area `size` in points^2.
    Call after the layout is final (after tight_layout / subplots_adjust).
    Each label tries the sides in `order`, first next to its bubble and then
    further out (`reach`), and takes the first position that is inside the
    axes and clear of every bubble and every label already placed; if none is,
    it takes the position with the fewest overlaps.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    circles = {}
    for ax, x, y, _, size in specs:
        cx, cy = ax.transData.transform((x, y))
        circles.setdefault(ax, []).append((cx, cy, np.sqrt(size) / 2 * px_per_pt))
    placed = {}

    def hits(bb, ax):
        n = 0
        for cx, cy, r in circles[ax]:
            nx = min(max(cx, bb.x0), bb.x1)
            ny = min(max(cy, bb.y0), bb.y1)
            if (nx - cx) ** 2 + (ny - cy) ** 2 < r ** 2:
                n += 1
        n += sum(bb.overlaps(o) for o in placed.get(ax, []))
        abb = ax.get_window_extent(renderer)
        if bb.x0 < abb.x0 or bb.x1 > abb.x1 or bb.y0 < abb.y0 or bb.y1 > abb.y1:
            n += 1
        return n

    for ax, x, y, text, size in specs:
        best = None
        r = np.sqrt(size) / 2 + pad
        for k in reach:
            for direction in order:
                dx, dy, ha, va = _LABEL_DIRS[direction]
                t = ax.annotate(text, xy=(x, y), xytext=(dx * r * k, dy * r * k),
                                textcoords='offset points', ha=ha, va=va,
                                fontsize=fontsize, zorder=5)
                bb = t.get_window_extent(renderer).expanded(1.04, 1.1)
                score = hits(bb, ax)
                if best is None or score < best[0]:
                    if best is not None:
                        best[1].remove()
                    best = (score, t, bb)
                else:
                    t.remove()
                if best[0] == 0:
                    break
            if best[0] == 0:
                break
        placed.setdefault(ax, []).append(best[2])


def model_decay_table(df, group_col, groups, group_labels, metrics, caption, label,
                      notes, row_header='Evaluation Metric', stacked=False,
                      tabcolsep='3.5pt'):
    """
    Pre-decay accuracy and annual model decay by model/approach (Tables S6, S8),
    laid out like Table 3: one row per metric (standard errors beneath), one
    column per model under "Pre-Decay Accuracy" and again under "Annual Model
    Decay".

    `df` is long: one row per bootstrap x country x model year x evaluation
    year x group, with columns group_col, 'Country', 'Model year',
    'Evaluation year', 'Years elapsed' and one column per metric key.
    Performance is first averaged over bootstraps (as in Table 3). Pre-decay
    accuracy is the mean at zero years elapsed, with its standard error. The
    decay rate is the coefficient on years elapsed from fe_decay_fit (country
    and evaluation-year fixed effects), with its conventional OLS standard
    error; stars test whether it differs from zero.

    With stacked=True (for tables with many models) the two blocks are
    stacked as Panel A (pre-decay accuracy) and Panel B (annual model decay)
    instead of side by side.

    Returns (latex, results DataFrame).
    """
    keys = [group_col, 'Country', 'Model year', 'Evaluation year', 'Years elapsed']
    agg = (df[keys + list(metrics)].groupby(keys, as_index=False)
           .mean(numeric_only=True))
    rows = []
    for metric in metrics:
        for g in groups:
            d = agg.loc[agg[group_col] == g, keys + [metric]].dropna()
            base = d.loc[d['Years elapsed'] == 0, metric]
            fit = fe_decay_fit(d, metric, gaps=('Years elapsed',),
                               country_col='Country', year_col='Evaluation year')
            rows.append({
                'Metric': metric, group_col: g,
                'Pre-decay': base.mean(),
                'Pre-decay SE': base.std(ddof=1) / np.sqrt(len(base)),
                'Pre-decay N': len(base),
                'Decay': float(fit.params['_g0']),
                'Decay SE': float(fit.bse['_g0']),
                'Decay p': float(fit.pvalues['_g0']),
                'Decay N': int(fit.nobs),
            })
    res = pd.DataFrame(rows)

    def get(metric, g, col):
        return res.loc[(res['Metric'] == metric) & (res[group_col] == g), col].iloc[0]

    def star(p):
        s = stars(p)
        return f'$^{{{s}}}$' if s else ''

    k = len(groups)
    first = list(metrics)[0]

    def block(kind):
        out = []
        for metric, metric_label in metrics.items():
            if kind == 'pre':
                c = [f"{get(metric, g, 'Pre-decay'):.4f}" for g in groups]
                e = [f"({get(metric, g, 'Pre-decay SE'):.4f})" for g in groups]
            else:
                c = [f"{get(metric, g, 'Decay'):.4f}" + star(get(metric, g, 'Decay p'))
                     for g in groups]
                e = [f"({get(metric, g, 'Decay SE'):.4f})" for g in groups]
            out.append((metric_label, c, e))
        n = [str(get(first, g, 'Pre-decay N' if kind == 'pre' else 'Decay N'))
             for g in groups]
        return out, n

    heads = ' & '.join(group_labels[g] for g in groups)
    pre_rows, n_pre = block('pre')
    dec_rows, n_dec = block('decay')
    lines = []
    if stacked:
        ncol = k + 1
        header = row_header + ' & ' + heads + r' \\'
        for title, rows_, n in [('Panel A: Pre-Decay Accuracy', pre_rows, n_pre),
                                ('Panel B: Annual Model Decay', dec_rows, n_dec)]:
            if lines:
                lines.append(r'\midrule')
            lines.append(r'\multicolumn{%d}{l}{\textbf{%s}} \\' % (ncol, title))
            lines.append(r'\addlinespace[3pt]')
            for label_, c, e in rows_:
                lines.append(label_ + ' & ' + ' & '.join(c) + r' \\')
                lines.append(' & ' + ' & '.join(e) + r' \\[5pt]')
            lines.append('Observations & ' + ' & '.join(n) + r' \\')
        top = header + '\n' + r'\midrule'
    else:
        ncol = 2 * k + 1
        for (label_, c1, e1), (_, c2, e2) in zip(pre_rows, dec_rows):
            lines.append(label_ + ' & ' + ' & '.join(c1 + c2) + r' \\')
            lines.append(' & ' + ' & '.join(e1 + e2) + r' \\[5pt]')
        lines.append('Observations & ' + ' & '.join(n_pre + n_dec) + r' \\')
        top = (r'& \multicolumn{%d}{c}{Pre-Decay Accuracy} & \multicolumn{%d}{c}{Annual Model Decay} \\' % (k, k)
               + '\n' + r'\cmidrule(lr){2-%d} \cmidrule(lr){%d-%d}' % (k + 1, k + 2, 2 * k + 1)
               + '\n' + row_header + ' & ' + heads + ' & ' + heads + r' \\' + '\n' + r'\midrule')

    latex = (
        r"""\begin{table}[!htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{""" + tabcolsep + r"""}
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{l""" + 'c' * (ncol - 1) + r"""}
\toprule
""" + top + '\n' + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}

\vspace{0.2cm}

\begin{minipage}{0.95\textwidth}
\footnotesize
\noindent\emph{Notes}: """ + notes + r"""
\end{minipage}
\end{table}
""")
    return latex, res
