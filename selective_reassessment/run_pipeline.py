"""
Selective reassessment pipeline, desktop version.

Re-implements sections 1-3 of TargetedReassessment.ipynb (the 56-core server
run) so it runs on a laptop, and adds the "selective-only" reassessment design.

Stages
------
1. Instability predictions (which households are likely to change), per
   country x approach x bootstrap. Same code as the notebook, except:
     * quotas 10% and 30% only (no 20/40),
     * no on-disk LASSO cache, outputs written as .csv.gz (disk space).
2. Evaluation, per (selection approach, PMT model, country, strategy), looping
   over all bootstraps and aggregating in memory (no per-bootstrap files):
   a. "sweep_plus_selective" - the original design: households last surveyed
      at a full sweep in the data year; at the evaluation year the top `share`
      of households (ranked from the instability predictions) have current
      data. Output mirrors ml_results_aggregated/ from the server run.
   b. "selective_only" - NEW: the registry is built from a full survey at the
      registry year, then at every later survey wave (an update round) only
      the top `share` of households are re-surveyed; nobody is swept again.
      Each household is ranked from its own most recent registry data
      (instability file for the pair last-surveyed wave -> round wave).
      Evaluated at each later wave both just before and just after that
      wave's update round. With one round this reduces exactly to design (a).
3. Aggregation of the per-bootstrap instability-prediction accuracy (Fig S7).

Usage
-----
    python run_pipeline.py                         # everything, 100 bootstraps
    python run_pipeline.py --seeds 0 --countries Ghana --out test_results
    python run_pipeline.py --jobs 6

Resumable: finished instability tasks (marker files) and finished evaluation
tasks (aggregated output present) are skipped on restart.
"""

import argparse
import os
import shutil
import sys
import time
import uuid
import warnings
from itertools import product
from pathlib import Path

for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_k] = '1'

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pmt_weights import normalize_weights, normalize_weights_by_wave  # noqa: E402

warnings.filterwarnings('ignore')

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / 'Data'

COUNTRIES = ['Ghana', 'Nigeria', 'Ethiopia', 'Tanzania', 'Uganda', 'Peru']
THRESHOLDS = [10, 30]
FEATURE_THRESHOLDS = [10, 20, 30, 40]
UPDATE_SHARES = [round(x / 10, 1) for x in range(11)]
# Benefits per beneficiary household: $5-2,005 in $5 steps (as in the paper),
# then $2,050-5,000 in $50 steps, so budgets up to $500 per household screened
# can be evaluated at 10% coverage (budget / coverage = benefit).
BENEFITS = np.concatenate([np.arange(5, 2010, 5), np.arange(2050, 5001, 50)])
OUTCOME = 'Per Capita Consumption'
EXTRAS = ['hhid', 'Weight', 'Wave', 'capita']

APPROACHES = {
    'predicted_pmt': {'target': 'PMT', 'oracle': False, 'folder': 'Prediction_PMT'},
    'oracle_consumption': {'target': 'Consumption', 'oracle': True, 'folder': 'Oracle_Consumption'},
}

TD = [f'targeted_difference_{t}' for t in THRESHOLDS]
THD = [f'threshold_distance_{t}' for t in THRESHOLDS]
# Only the combinations something downstream reads (see collect_inputs.py).
EVAL_JOBS = {
    ('Prediction_PMT', 'Lasso'): TD + THD + ['value_difference', 'random'],
    ('Prediction_PMT', 'Multi-wave Lasso'): TD,
    ('Oracle_Consumption', 'Lasso'): ['value_difference'] + TD,
}

MIN_FREE_GB = 1.0


def check_disk(path):
    free = shutil.disk_usage(path).free / 1e9
    if free < MIN_FREE_GB:
        raise SystemExit(f'Stopping: only {free:.2f} GB free on disk (< {MIN_FREE_GB} GB).')


def atomic_csv_write(df, path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        if path.name.endswith('.gz'):
            kwargs.setdefault('compression', 'gzip')
        df.to_csv(tmp, index=False, **kwargs)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_country(country):
    df = pd.read_csv(DATA_DIR / f'{country}.csv')
    # CHANGED (weight fix): weights divided by the country mean, as floats.
    # Was 100 * (w - min) / (max - min) truncated to int, which zeroed 0.6-11.5%
    # of households. See ../pmt_weights.py.
    # CHANGED (2026-12-16): normalized by each wave's mean, not the country mean.
    df['Weight'] = normalize_weights_by_wave(df)
    return df


# ============================================================
# Stage 1. Instability predictions (notebook cell 3, unchanged logic)
# ============================================================

def match_wave_samples(wave1, wave2, household_ids):
    sample1 = wave1.loc[wave1['hhid'].isin(household_ids)].copy()
    sample2 = wave2.loc[wave2['hhid'].isin(household_ids)].copy()
    common_ids = sample1[['hhid']].merge(sample2[['hhid']], on='hhid', how='inner')
    sample1 = common_ids.merge(sample1, on='hhid', how='left')
    sample2 = common_ids.merge(sample2, on='hhid', how='left')
    return sample1, sample2


def instab_path(out, folder, country, seed, t1, t2):
    return out / 'instability_predictions' / folder / f'bootstrap_{seed}' / f'{country}_{seed}_{t1}_{t2}.csv.gz'


def instab_done(out, folder, country, seed):
    return out / 'instability_predictions' / folder / f'bootstrap_{seed}' / f'{country}.done'


def rf_grid(estimator):
    # CHANGED (grids, 2026-12-16): 100 trees; depth from {1, 2, 4} by 3-fold
    # CV. Was n_estimators {50, 100} x max_depth {2, 4, 8}.
    estimator.set_params(n_estimators=100)
    return GridSearchCV(estimator=estimator,
                        param_grid={'max_depth': [1, 2, 4]},
                        cv=3, n_jobs=1)


def instability_task(out, country, approach, seed):
    cfg = APPROACHES[approach]
    folder, oracle, target = cfg['folder'], cfg['oracle'], cfg['target']
    done = instab_done(out, folder, country, seed)
    if done.exists():
        return
    check_disk(out)

    df = load_country(country)
    wave_labels = sorted(df['Wave'].dropna().unique())
    waves = [df.loc[df['Wave'] == label].copy() for label in wave_labels]
    panel_ids = list(df['hhid'].dropna().unique())
    train_ids, test_ids = train_test_split(panel_ids, random_state=seed, test_size=0.25)
    train_ids, val_ids = train_test_split(train_ids, random_state=seed, test_size=0.5)
    evaluation_ids = list(val_ids) + list(test_ids)
    accuracy = []

    for t1, wave1 in enumerate(waves):
        for t2 in range(t1 + 1, len(waves)):
            wave2 = waves[t2]
            outfile = instab_path(out, folder, country, seed, t1, t2)

            if target == 'Consumption':
                evaluation1, evaluation2 = match_wave_samples(wave1, wave2, evaluation_ids)
                if evaluation1.empty:
                    continue
                log1 = np.log(evaluation1[OUTCOME].to_numpy(dtype=float))
                log2 = np.log(evaluation2[OUTCOME].to_numpy(dtype=float))
                valid = np.isfinite(log1) & np.isfinite(log2)
                if not valid.any():
                    continue
                evaluation1 = evaluation1.loc[valid].reset_index(drop=True)
                evaluation2 = evaluation2.loc[valid].reset_index(drop=True)
                log1, log2 = log1[valid], log2[valid]
                # CHANGED (2026-12-16): survey-weighted cut-offs (were unweighted
                # np.percentile), matching the weighted evaluation.
                w1 = evaluation1['Weight'].to_numpy(dtype=float)
                w2 = evaluation2['Weight'].to_numpy(dtype=float)
                scores = evaluation1[['hhid']].copy()
                scores['value_difference'] = log1 - log2
                for threshold in THRESHOLDS:
                    cutoff1 = weighted_percentile(log1, w1, threshold)
                    cutoff2 = weighted_percentile(log2, w2, threshold)
                    scores[f'targeted_difference_{threshold}'] = ((log1 < cutoff1) != (log2 < cutoff2)).astype(int)
                    scores[f'threshold_distance_{threshold}'] = np.abs(log2 - cutoff2)
                scores = scores.loc[scores['hhid'].isin(test_ids)].copy()
                if scores.empty:
                    continue
                atomic_csv_write(scores, outfile)
                continue

            train1, train2 = match_wave_samples(wave1, wave2, train_ids)
            evaluation1, evaluation2 = match_wave_samples(wave1, wave2, evaluation_ids)
            if train1.empty or train2.empty or evaluation1.empty or evaluation2.empty:
                continue

            model1 = LassoCV(fit_intercept=True, random_state=seed)
            model1.fit(train1.drop(columns=[OUTCOME] + EXTRAS), np.log(train1[OUTCOME]),
                       sample_weight=train1['Weight'])
            pred1 = model1.predict(evaluation1.drop(columns=[OUTCOME] + EXTRAS))
            model2 = LassoCV(fit_intercept=True, random_state=seed)
            model2.fit(train2.drop(columns=[OUTCOME] + EXTRAS), np.log(train2[OUTCOME]),
                       sample_weight=train2['Weight'])
            pred2 = model2.predict(evaluation2.drop(columns=[OUTCOME] + EXTRAS))

            # CHANGED (2026-12-16): survey-weighted cut-offs below.
            w1 = evaluation1['Weight'].to_numpy(dtype=float)
            w2 = evaluation2['Weight'].to_numpy(dtype=float)
            pred = evaluation1[['hhid']].copy()
            pred['pmt_t1'] = pred1
            pred['prediction_t1'] = pred1
            pred['prediction_t2'] = pred2
            pred['value_difference'] = pred1 - pred2
            # The notebook built these for 10/20/30/40 and the pmt_distance_*
            # columns are features of the instability models, so keep all
            # four here to reproduce its predictions (only 10/30 are fitted).
            for threshold in FEATURE_THRESHOLDS:
                cutoff1 = weighted_percentile(pred1, w1, threshold)
                cutoff2 = weighted_percentile(pred2, w2, threshold)
                pred[f'targeted_difference_{threshold}'] = ((pred1 < cutoff1) != (pred2 < cutoff2)).astype(int)
                distance = np.abs(pred1 - cutoff1)
                pred[f'threshold_distance_{threshold}'] = distance
                pred[f'pmt_distance_{threshold}'] = distance

            train = wave1.loc[wave1['hhid'].isin(val_ids)].merge(pred, on='hhid', how='inner')
            test = wave1.loc[wave1['hhid'].isin(test_ids)].merge(pred, on='hhid', how='inner')
            if train.empty or test.empty:
                continue

            outcomes = ['value_difference'] + TD
            pred_columns_to_drop = [c for c in pred.columns if c != 'pmt_t1' and 'pmt_distance_' not in c]
            columns_to_drop = [OUTCOME] + EXTRAS + pred_columns_to_drop
            x_train = train.drop(columns=columns_to_drop, errors='ignore')
            x_test = test.drop(columns=columns_to_drop, errors='ignore')

            instability_pred = test[['hhid']].copy()
            for threshold in THRESHOLDS:
                instability_pred[f'threshold_distance_{threshold}'] = test[f'threshold_distance_{threshold}'].to_numpy()

            accuracy_row = [t1, t2, np.nan, np.nan] + [np.nan] * len(THRESHOLDS)
            for idx, outcome in enumerate(outcomes):
                y_train, y_test = train[outcome], test[outcome]
                if oracle:
                    yhat = y_test.to_numpy()
                elif outcome == 'value_difference':
                    model = rf_grid(RandomForestRegressor(random_state=seed, n_jobs=1))
                    model.fit(x_train, y_train)
                    yhat = model.predict(x_test)
                    accuracy_row[2] = r2_score(y_test, yhat)
                else:
                    if y_train.dropna().nunique() < 2:
                        yhat = np.full(len(x_test), float(np.mean(y_train)))
                    else:
                        model = rf_grid(RandomForestClassifier(random_state=seed, n_jobs=1))
                        model.fit(x_train, y_train)
                        yhat = model.predict_proba(x_test)[:, 1]
                    if y_test.dropna().nunique() >= 2:
                        accuracy_row[4 + idx - 1] = roc_auc_score(y_test, yhat)
                instability_pred[outcome] = yhat

            atomic_csv_write(instability_pred, outfile)
            accuracy.append(accuracy_row)

    if not oracle:
        names = (['Model wave index', 'Evaluation wave index', 'value_difference_r2', 'rank_difference_r2']
                 + [f'targeted_difference_{t}_auc' for t in THRESHOLDS])
        acc = pd.DataFrame(accuracy, columns=names)
        acc['country'] = country
        acc['approach'] = folder
        atomic_csv_write(acc, out / 'instability_prediction_accuracy' / folder / f'{country}_{seed}.csv')
    done.parent.mkdir(parents=True, exist_ok=True)
    done.touch()


# ============================================================
# Stage 2. Evaluation (notebook cell 6 logic, plus selective-only design)
# ============================================================

def weighted_percentile(values, weights, percentile):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    v, w = values[order], weights[order]
    positive = w > 0
    v, w = v[positive], w[positive]
    if len(v) == 0:
        return np.nan
    cumulative = np.cumsum(w)
    target = percentile / 100 * cumulative[-1]
    return v[min(np.searchsorted(cumulative, target, side='left'), len(v) - 1)]


def weighted_corr(x, y, weights):
    mx, my = np.average(x, weights=weights), np.average(y, weights=weights)
    dx, dy = x - mx, y - my
    cov = np.average(dx * dy, weights=weights)
    vx = np.average(dx ** 2, weights=weights)
    vy = np.average(dy ** 2, weights=weights)
    if vx <= 0 or vy <= 0:
        return np.nan
    return cov / np.sqrt(vx * vy)


def weighted_ranks(values, weights):
    values, weights = np.asarray(values), np.asarray(weights)
    order = np.argsort(values, kind='stable')
    v, w = values[order], weights[order]
    starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    group_weights = np.add.reduceat(w, starts)
    before = np.cumsum(group_weights) - group_weights
    midranks = before + group_weights / 2
    group_ids = np.cumsum(np.isin(np.arange(len(v)), starts)) - 1
    result = np.empty(len(values), dtype=float)
    result[order] = midranks[group_ids]
    return result


def score_predictions(actual, predicted, weights, members, threshold, compute_utility):
    """Same metrics as the notebook; utility is vectorized over benefit sizes."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    weights = np.asarray(weights, dtype=float)
    members = np.asarray(members, dtype=float)
    valid = (np.isfinite(actual) & np.isfinite(predicted) & np.isfinite(weights)
             & np.isfinite(members) & (weights > 0) & (members > 0))
    actual, predicted, weights, members = actual[valid], predicted[valid], weights[valid], members[valid]

    row = {'R2 mean': r2_score(actual, predicted, sample_weight=weights), 'R2 std': 0.0,
           'Spearman mean': weighted_corr(weighted_ranks(actual, weights),
                                          weighted_ranks(predicted, weights), weights),
           'Spearman std': 0.0}
    for cutoff in THRESHOLDS:
        eligible = actual < weighted_percentile(actual, weights, cutoff)
        chosen = predicted < weighted_percentile(predicted, weights, cutoff)
        ew = np.sum(weights[eligible])
        iw = np.sum(weights[~eligible])
        row[f'Recall({cutoff}) mean'] = np.sum(weights[eligible & chosen]) / ew if ew > 0 else np.nan
        row[f'Recall({cutoff}) std'] = 0.0
        row[f'EER/TER({cutoff}) mean'] = np.sum(weights[eligible & ~chosen]) / ew if ew > 0 else np.nan
        row[f'EER/TER({cutoff}) std'] = 0.0
        row[f'IER({cutoff}) mean'] = np.sum(weights[~eligible & chosen]) / iw if iw > 0 else np.nan
        row[f'IER({cutoff}) std'] = 0.0
        if compute_utility and cutoff == threshold:
            consumption = np.exp(actual)
            utility_none = np.average(consumption ** (-2) / (-2), weights=weights)
            transfer = chosen[:, None] * BENEFITS[None, :] / members[:, None]
            utility_pmt = np.average((consumption[:, None] + transfer) ** (-2) / (-2), axis=0, weights=weights)
            gains = (utility_pmt - utility_none) / abs(utility_none)
            for benefit, gain in zip(BENEFITS, gains):
                row[f'Utility({cutoff}, {benefit}) mean'] = gain
                row[f'Utility({cutoff}, {benefit}) std'] = 0.0
    return row


class Aggregator:
    """Running mean and SD (ddof=1) across bootstraps of each ' mean' metric."""

    def __init__(self, id_cols):
        self.id_cols = id_cols
        self.columns = None
        self.data = {}

    def add(self, key, row):
        if self.columns is None:
            self.columns = [c for c in row if c not in self.id_cols]
            self.mean_cols = [c for c in self.columns if c.endswith(' mean')]
        x = np.array([row[c] for c in self.mean_cols], dtype=float)
        ok = np.isfinite(x)
        x0 = np.where(ok, x, 0.0)
        if key not in self.data:
            self.data[key] = [np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x))]
        n, s, ss = self.data[key]
        n += ok
        s += x0
        ss += x0 * x0

    def frame(self):
        rows = []
        for key in sorted(self.data):
            n, s, ss = self.data[key]
            with np.errstate(invalid='ignore', divide='ignore'):
                mean = np.where(n > 0, s / n, np.nan)
                var = np.where(n > 1, (ss - n * mean * mean) / (n - 1), np.nan)
            sd = np.sqrt(np.maximum(var, 0))
            r = dict(zip(self.id_cols, key))
            vals = dict(zip(self.mean_cols, mean))
            vals.update({c[:-5] + ' std': v for c, v in zip(self.mean_cols, sd)})
            r.update({c: vals[c] for c in self.columns})
            rows.append(r)
        return pd.DataFrame(rows, columns=self.id_cols + self.columns)


def prepare_country(df, seed):
    wave_labels = sorted(df['Wave'].unique())
    waves = [df.loc[df['Wave'] == w].copy() for w in wave_labels]
    train_ids, test_ids = train_test_split(df['hhid'].unique(), random_state=seed, test_size=0.25)
    return wave_labels, waves, train_ids, test_ids


def fit_models(waves, train_ids, model_name, seed):
    models = []
    for t1 in range(len(waves)):
        pool = pd.concat(waves[:t1 + 1], ignore_index=True) if model_name == 'Multi-wave Lasso' else waves[t1]
        train = pool.loc[pool['hhid'].isin(train_ids)]
        model = LassoCV(fit_intercept=True, random_state=seed, n_jobs=1)
        model.fit(train.drop(columns=[OUTCOME] + EXTRAS), np.log(train[OUTCOME]), sample_weight=train['Weight'])
        models.append(model)
    return models


def load_scores(out, instability, country, seed, t2, t3, strategy):
    path = instab_path(out, instability, country, seed, t2, t3)
    ranking = pd.read_csv(path, usecols=['hhid', strategy])
    scores = pd.to_numeric(ranking[strategy], errors='coerce')
    if not strategy.startswith('threshold_distance_'):
        scores = scores.abs()
    return pd.Series(scores.to_numpy(), index=ranking['hhid'].to_numpy())


def rank_households(score_series, ascending):
    """Order households by priority; NaN scores last (as in the notebook)."""
    s = score_series
    df = pd.DataFrame({'hhid': s.index, '_p': s.to_numpy()})
    return df.sort_values('_p', ascending=ascending, na_position='last', kind='stable')['hhid'].tolist()


ID_STANDARD = ['Model year', 'Data year', 'Evaluation year', 'Model time gap', 'Data time gap']
ID_SELECTIVE = ['Model year', 'Registry year', 'Evaluation year', 'Timing', 'Model time gap',
                'Data time gap', 'Rounds']


def agg_path(out, design, instability, model_name, country, strategy, share):
    folder = 'ml_results_aggregated' if design == 'standard' else 'selective_only_aggregated'
    return out / folder / instability / model_name / f'{country}_{strategy}_{share}.csv'


def eval_task(out, instability, model_name, country, strategy, seeds):
    finals = [agg_path(out, d, instability, model_name, country, strategy, s)
              for d in ['standard', 'selective'] for s in UPDATE_SHARES]
    if all(p.exists() for p in finals):
        return f'skip {instability}/{model_name}/{country}/{strategy}'
    check_disk(out)
    t0 = time.time()
    compute_utility = strategy.startswith('targeted_difference_')
    threshold = int(strategy.rsplit('_', 1)[1]) if compute_utility else None
    ascending = strategy.startswith('threshold_distance_')
    cidx = COUNTRIES.index(country)
    df = load_country(country)
    feature_drop = [OUTCOME] + [c for c in EXTRAS if c != 'hhid']

    agg_std = {s: Aggregator(ID_STANDARD) for s in UPDATE_SHARES}
    agg_sel = {s: Aggregator(ID_SELECTIVE) for s in UPDATE_SHARES}

    for seed in seeds:
        wave_labels, waves, train_ids, test_ids = prepare_country(df, seed)
        L = len(waves)
        models = fit_models(waves, train_ids, model_name, seed)
        test_waves = [w.loc[w['hhid'].isin(test_ids)].set_index('hhid') for w in waves]

        # Predictions of every model on every wave's (test) data.
        preds = {(t1, w): pd.Series(models[t1].predict(test_waves[w].drop(columns=feature_drop)),
                                    index=test_waves[w].index)
                 for t1 in range(L) for w in range(L)}

        # Instability scores for every wave pair (or random permutations).
        score_cache = {}

        def scores_for(t2, t3):
            if (t2, t3) not in score_cache:
                score_cache[t2, t3] = load_scores(out, instability, country, seed, t2, t3, strategy)
            return score_cache[t2, t3]

        def random_order(a, b):
            ids = test_waves[a].index.to_numpy()
            rng = np.random.default_rng(np.random.SeedSequence([seed, cidx, a, b, 8173]))
            return rng.permutation(ids).tolist()

        def evaluate(t1, last, c):
            """Score model t1 on the registry `last` (hhid -> wave index of its data) at wave c."""
            truth = test_waves[c]
            ids = truth.index.intersection(last.index, sort=False)
            lw = last.reindex(ids).to_numpy()
            predicted = np.empty(len(ids))
            for w in np.unique(lw):
                m = lw == w
                predicted[m] = preds[t1, w].reindex(ids[m]).to_numpy()
            truth = truth.loc[ids]
            actual = np.log(truth[OUTCOME].to_numpy())
            weights = truth['Weight'].to_numpy(dtype=float)
            members = truth['capita'].to_numpy()
            row = score_predictions(actual, predicted, weights, members, threshold, compute_utility)
            age = wave_labels[c] - np.array(wave_labels)[lw]
            row['Mean data age mean'] = np.average(age, weights=np.maximum(weights, 0)) if weights.sum() > 0 else np.nan
            row['Mean data age std'] = 0.0
            row['Share never resurveyed mean'] = np.average(lw == lw.min(), weights=np.maximum(weights, 0)) if len(lw) and weights.sum() > 0 else np.nan
            row['Share never resurveyed std'] = 0.0
            return row

        for share in UPDATE_SHARES:
            # ---------- (a) sweep + selective (original design) ----------
            for t2 in range(L):
                n_update = int(share * len(test_waves[t2]))
                for t3 in range(t2, L):
                    base = pd.Series(t2, index=test_waves[t2].index)
                    if t3 > t2 and n_update > 0:
                        order = (random_order(t2, t3) if strategy == 'random'
                                 else rank_households(scores_for(t2, t3), ascending))
                        chosen = [h for h in order[:n_update] if h in test_waves[t3].index]
                        base.loc[chosen] = t3
                    for t1 in range(t3 + 1):
                        row = evaluate(t1, base, t3)
                        for k in ['Mean data age mean', 'Mean data age std',
                                  'Share never resurveyed mean', 'Share never resurveyed std']:
                            row.pop(k)
                        key = (wave_labels[t1], wave_labels[t2], wave_labels[t3],
                               wave_labels[t3] - wave_labels[t1], wave_labels[t3] - wave_labels[t2])
                        agg_std[share].add(key, row)

            # ---------- (b) selective only (new design) ----------
            for a in range(L):
                n_update = int(share * len(test_waves[a]))
                last = pd.Series(a, index=test_waves[a].index)
                states = {(a, 'after'): (last.copy(), 0)}
                rounds = 0
                for b in range(a + 1, L):
                    states[(b, 'before')] = (last.copy(), rounds)
                    if n_update > 0:
                        if strategy == 'random':
                            order = random_order(a, b)
                        else:
                            parts = []
                            for lw_ in np.unique(last.to_numpy()):
                                hh = last.index[last.to_numpy() == lw_]
                                sc = scores_for(int(lw_), b)
                                parts.append(sc[sc.index.isin(hh)])
                            order = rank_households(pd.concat(parts), ascending)
                        present = test_waves[b].index
                        chosen = [h for h in order[:n_update] if h in present]
                        last.loc[chosen] = b
                    rounds += 1
                    states[(b, 'after')] = (last.copy(), rounds)
                for (c, timing), (state, n_rounds) in states.items():
                    timings = ['before', 'after'] if c == a else [timing]
                    for t1 in range(c + 1):
                        row = evaluate(t1, state, c)
                        for tm in timings:
                            key = (wave_labels[t1], wave_labels[a], wave_labels[c], tm,
                                   wave_labels[c] - wave_labels[t1], wave_labels[c] - wave_labels[a], n_rounds)
                            agg_sel[share].add(key, row)

    for share in UPDATE_SHARES:
        atomic_csv_write(agg_std[share].frame(),
                         agg_path(out, 'standard', instability, model_name, country, strategy, share),
                         float_format='%.8g')
        atomic_csv_write(agg_sel[share].frame(),
                         agg_path(out, 'selective', instability, model_name, country, strategy, share),
                         float_format='%.8g')
    return f'done {instability}/{model_name}/{country}/{strategy} ({len(seeds)} seeds, {time.time() - t0:.0f}s)'


# ============================================================
# Main
# ============================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='*', default=list(range(100)))
    p.add_argument('--countries', nargs='*', default=COUNTRIES)
    p.add_argument('--out', default='results')
    p.add_argument('--jobs', type=int, default=7)
    p.add_argument('--stage', choices=['all', 'instability', 'eval'], default='all')
    args = p.parse_args()
    out = (HERE / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f'Output: {out} | seeds: {len(args.seeds)} | countries: {args.countries} | jobs: {args.jobs}', flush=True)

    if args.stage in ('all', 'instability'):
        # Largest countries and the slow approach first, for load balancing.
        tasks = [(c, a, s) for a in ['predicted_pmt', 'oracle_consumption']
                 for s in args.seeds for c in args.countries]
        tasks = [t for t in tasks if not instab_done(out, APPROACHES[t[1]]['folder'], t[0], t[2]).exists()]
        print(f'[{time.strftime("%H:%M")}] Stage 1: {len(tasks)} instability tasks', flush=True)
        Parallel(n_jobs=args.jobs, backend='loky', verbose=5)(
            delayed(instability_task)(out, c, a, s) for c, a, s in tasks)
        print(f'[{time.strftime("%H:%M")}] Stage 1 done', flush=True)

    if args.stage in ('all', 'eval'):
        size = {'Peru': 0, 'Tanzania': 1, 'Uganda': 2, 'Nigeria': 3, 'Ghana': 4, 'Ethiopia': 5}
        tasks = [(i, m, c, s) for (i, m), strategies in EVAL_JOBS.items()
                 for c in args.countries for s in strategies]
        tasks.sort(key=lambda t: (size.get(t[2], 9), not t[3].startswith('targeted')))
        print(f'[{time.strftime("%H:%M")}] Stage 2: {len(tasks)} evaluation tasks', flush=True)
        for msg in Parallel(n_jobs=args.jobs, backend='loky', verbose=5, return_as='generator')(
                delayed(eval_task)(out, i, m, c, s, args.seeds) for i, m, c, s in tasks):
            print(f'[{time.strftime("%H:%M")}] {msg}', flush=True)
        print(f'[{time.strftime("%H:%M")}] Stage 2 done', flush=True)

    print(f'[{time.strftime("%H:%M")}] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
