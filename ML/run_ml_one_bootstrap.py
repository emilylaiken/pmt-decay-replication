"""
Run one (country, model, bootstrap_seed) cell of the ML experiment.

This is designed for Slurm array parallelization over:
    countries x model_names x bootstrap seeds

Outputs one CSV per country/model/seed under:
    Results/<model_name>/bootstrap_parts/<country>/seed_<random_seed>.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score, recall_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from scipy.stats import rankdata
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pmt_weights import (normalize_weights, normalize_weights_by_wave, weighted_percentile, weighted_r2,
                         weighted_spearman, weighted_targeting_rates)


def staged_gb_search(x, y, random_seed, n_estimators, max_depth,
                     min_samples_leaf, learning_rate):
    """Same result as
        GridSearchCV(GradientBoostingRegressor(random_state=random_seed),
                     {'n_estimators': ..., 'max_depth': ...,
                      'min_samples_leaf': ..., 'learning_rate': [lr]}, cv=3)
    followed by refit, but faster. Boosting builds trees in sequence, so the
    first n trees of a larger model are the n-tree model: each depth/leaf
    setting is fit once with max(n_estimators) trees per fold and scored
    (R^2, as GridSearchCV's default) after each n via staged_predict.
    Folds (unshuffled 3-fold KFold), candidate order (ParameterGrid: keys
    sorted, last varies fastest) and tie-breaking (lowest rank, first index)
    follow GridSearchCV. Returns the refitted best model."""
    n_list = sorted(n_estimators)
    candidates = [(d, l, n) for d in max_depth for l in min_samples_leaf
                  for n in n_list]
    scores = {c: [] for c in candidates}
    for train_idx, test_idx in KFold(n_splits=3).split(x):
        x_tr, x_te = x.iloc[train_idx], x.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        for d in max_depth:
            for l in min_samples_leaf:
                gb = GradientBoostingRegressor(
                    n_estimators=n_list[-1], max_depth=d, min_samples_leaf=l,
                    learning_rate=learning_rate, random_state=random_seed)
                gb.fit(x_tr, y_tr)
                for stage, pred in enumerate(gb.staged_predict(x_te), start=1):
                    if stage in n_list:
                        scores[(d, l, stage)].append(r2_score(y_te, pred))
    means = np.average(np.array([scores[c] for c in candidates]), axis=1)
    best = candidates[rankdata(-means, method='min').argmin()]
    model = GradientBoostingRegressor(
        n_estimators=best[2], max_depth=best[0], min_samples_leaf=best[1],
        learning_rate=learning_rate, random_state=random_seed)
    return model.fit(x, y)


COUNTRIES = ['Nigeria', 'Ethiopia', 'Tanzania', 'Uganda', 'Ghana', 'Peru']
MODEL_NAMES = ['Stepwise', 'Lasso', 'OLS', 'Random_Forest', 'Gradient_Boosting']
N_BOOTSTRAPS = 100

# Only needed if you later add Asset_Index back to MODEL_NAMES.
# assets = {...}


def forward_stepwise_OLS(x_train, y_train, weights, random_seed, n_folds):
    """
    Forward stepwise variable selection using OLS, with variable selection on validation-set MSE.

    n_folds == 2: one 75/25 train/validation split.
    n_folds > 2: k-fold cross-validation.
    """
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    train_ids, val_ids = train_test_split(
        range(len(y_train)), random_state=random_seed, test_size=0.25
    )
    remaining = list(x_train.columns)
    remaining.remove('intercept')
    selected, current_vars = ['intercept'], ['intercept']

    model = sm.WLS(
        y_train.iloc[train_ids],
        x_train.iloc[train_ids][selected],
        weights=weights.iloc[train_ids],
    )
    fitted_model = model.fit()
    yhat_val = fitted_model.predict(x_train.iloc[val_ids][selected])
    # CHANGED (2026-12-16): survey-weighted validation MSE (was unweighted
    # while the fits were weighted).
    mse_current = mean_squared_error(y_train.iloc[val_ids], yhat_val,
                                     sample_weight=weights.iloc[val_ids])

    while len(remaining) > 0:
        for var in remaining:
            candidates = selected + [var]
            if n_folds == 2:
                model = sm.WLS(
                    y_train.iloc[train_ids],
                    x_train.iloc[train_ids][candidates],
                    weights=weights.iloc[train_ids],
                )
                fitted_model = model.fit()
                yhat_val = fitted_model.predict(x_train.iloc[val_ids][candidates])
                mse_candidate = mean_squared_error(y_train.iloc[val_ids], yhat_val,
                                                   sample_weight=weights.iloc[val_ids])
                if mse_candidate < mse_current:
                    current_vars = candidates
                    mse_current = mse_candidate
            elif n_folds > 2:
                mse_candidate = np.zeros(n_folds)
                for k, (fold_train_ids, fold_val_ids) in enumerate(
                    kfold.split(range(len(x_train)))
                ):
                    model = sm.WLS(
                        y_train.iloc[fold_train_ids],
                        x_train.iloc[fold_train_ids][candidates],
                        weights=weights.iloc[fold_train_ids],
                    )
                    fitted_model = model.fit()
                    yhat_val = fitted_model.predict(
                        x_train.iloc[fold_val_ids][candidates]
                    )
                    mse_candidate[k] = mean_squared_error(
                        y_train.iloc[fold_val_ids], yhat_val,
                        sample_weight=weights.iloc[fold_val_ids]
                    )
                if np.mean(mse_candidate) < mse_current:
                    current_vars = candidates
                    mse_current = np.mean(mse_candidate)
            else:
                raise ValueError('n_folds must be >= 2')

        if current_vars == selected:
            break
        remaining.remove(current_vars[-1])
        selected = current_vars

    return selected


def forward_stepwise_OLS_incremental(x_train, y_train, weights, random_seed, n_folds):
    """Forward stepwise selection with the same splits, candidate order and
    strict-improvement rule as forward_stepwise_OLS (n_folds == 2: one 75/25
    split, validation MSE), but each step scores all candidates at once by
    updating the current WLS fit instead of refitting from scratch.

    The current model's weighted training columns are kept as an orthonormal
    basis Q (with R, from Gram-Schmidt). Adding candidate column c gives the
    same least-squares fit as refitting with c: the new fit adds gamma * r,
    where r = c - Q Q'c is the part of c not explained by the selected
    columns and gamma = r'e / r'r (e: current training residual). The
    validation prediction moves by gamma * (c_val - X_val,selected a), where
    a = R^-1 Q'c. Candidates whose r is numerically zero (already in the span
    of the selected columns on the training split) leave the fit unchanged,
    as statsmodels' pseudo-inverse does, so they never improve the MSE.

    CHANGED for the full rerun: the original refits a statsmodels WLS (an SVD)
    per candidate per step, which made Stepwise ~100x slower than the other
    models."""
    if n_folds != 2:
        return forward_stepwise_OLS(x_train, y_train, weights, random_seed, n_folds)
    from scipy.linalg import solve_triangular

    cols = list(x_train.columns)
    X = x_train.to_numpy(dtype=float)
    y = np.asarray(y_train, dtype=float)
    sw = np.sqrt(np.asarray(weights, dtype=float))
    train_ids, val_ids = train_test_split(
        range(len(y_train)), random_state=random_seed, test_size=0.25
    )
    tr, va = np.asarray(train_ids), np.asarray(val_ids)
    Xw = sw[tr, None] * X[tr]          # whitened training design
    yw = sw[tr] * y[tr]
    Xv, yv = X[va], y[va]
    wv = np.asarray(weights, dtype=float)[va]  # CHANGED (2026-12-16): weighted validation MSE

    col_idx = {c: i for i, c in enumerate(cols)}
    sel = [col_idx['intercept']]
    remaining = [col_idx[c] for c in cols if c != 'intercept']

    # Start: intercept-only fit (scored exactly as the original does).
    q0 = Xw[:, sel[0]]
    norm0 = np.sqrt(q0 @ q0)
    Q = (q0 / norm0)[:, None]
    R = np.array([[norm0]])
    e = yw - Q[:, 0] * (Q[:, 0] @ yw)
    beta0 = (Q[:, 0] @ yw) / norm0
    yhat_v = Xv[:, sel[0]] * beta0
    mse_current = mean_squared_error(yv, yhat_v, sample_weight=wv)

    while remaining:
        C = Xw[:, remaining]
        A = Q.T @ C
        Rres = C - Q @ A
        A2 = Q.T @ Rres                 # second Gram-Schmidt pass, for
        Rres -= Q @ A2                  # numerical orthogonality
        A += A2
        rr = np.einsum('ij,ij->j', Rres, Rres)
        cc = np.einsum('ij,ij->j', C, C)
        ok = rr > 1e-20 * np.maximum(cc, 1e-300)
        gamma = np.zeros(len(remaining))
        gamma[ok] = (Rres[:, ok].T @ e) / rr[ok]
        a = solve_triangular(R, A, lower=False)
        D = Xv[:, remaining] - Xv[:, sel] @ a
        yhat_new = yhat_v[:, None] + D * gamma
        mse = np.average((yv[:, None] - yhat_new) ** 2, axis=0, weights=wv)
        mse[~ok] = mse_current          # no change in the fit

        best = None
        for j in range(len(remaining)):  # same sequential rule as original
            if mse[j] < mse_current:
                best, mse_current = j, mse[j]
        if best is None:
            break

        r = Rres[:, best]
        nr = np.sqrt(rr[best])
        q = r / nr
        k = R.shape[0]
        R = np.block([[R, A[:, best][:, None]], [np.zeros((1, k)), np.array([[nr]])]])
        Q = np.column_stack([Q, q])
        e = e - q * (q @ e)
        yhat_v = yhat_new[:, best]
        sel.append(remaining.pop(best))

    return [cols[i] for i in sel]


def ee_rate(eligible, chosen):
    """Exclusion error rate: FN / (FN + TP)."""
    not_chosen = 1 - np.array(chosen)
    wrongly_excluded = np.logical_and(eligible, not_chosen)
    return np.sum(wrongly_excluded) / np.sum(eligible)


def ie_rate(eligible, chosen):
    """Inclusion error rate: FP / (FP + TN)."""
    ineligible = 1 - np.array(eligible)
    wrongly_included = np.logical_and(ineligible, chosen)
    return np.sum(wrongly_included) / np.sum(ineligible)


def run_ml_one_bootstrap(country, model_name, random_seed, n_folds=2, data_dir='Data', results_dir='Results'):
    """
    Run exactly one bootstrap seed and save raw per-bootstrap results.

    The aggregation step should average these files across seeds afterward.
    """
    df = pd.read_csv(os.path.join(data_dir, f'{country}.csv'))
    df = df.astype('float')
    # CHANGED (weight fix): weights divided by the country mean, as floats.
    # Was 100 * (w - min) / (max - min) truncated to int, which zeroed 0.6-11.5%
    # of households. See pmt_weights.py.
    # CHANGED (2026-12-16): normalized by each wave's mean, not the country mean.
    df['Weight'] = normalize_weights_by_wave(df)

    wave_labels = sorted(list(df['Wave'].unique()))
    waves = [df[df['Wave'] == wave_label] for wave_label in wave_labels]
    panel_ids = list(df['hhid'].unique())
    outcome = 'Per Capita Consumption'
    extras = ['hhid', 'Weight', 'Wave', 'capita']

    train_ids, test_ids = train_test_split(
        panel_ids, random_state=random_seed, test_size=0.25
    )

    rows = []

    def fit_predictor(train1):
        """Fit the model on one training wave and return a predict(x_test)
        function. Training depends only on the training wave, so this is done
        once per wave (the original refit it for every (t2, t3) pair; the fits
        are deterministic given the data and seed, so results are identical)."""
        x_train = train1.drop([outcome] + extras, axis=1)
        y_train = np.log(train1[outcome])
        w = train1['Weight']

        if model_name == 'Ridge':
            model = RidgeCV(alphas=np.logspace(-3, 3, 10), fit_intercept=True)
            model.fit(x_train, y_train, sample_weight=w)
            return model.predict

        if model_name == 'Lasso':
            model = LassoCV(fit_intercept=True)
            model.fit(x_train, y_train, sample_weight=w)
            return model.predict

        if model_name == 'OLS':
            fitted = sm.WLS(y_train, sm.add_constant(x_train), weights=w).fit()
            return lambda x: fitted.predict(sm.add_constant(x))

        if model_name == 'Random_Forest':
            # CHANGED (grids, 2026-12-16): 100 trees; depth by 3-fold CV.
            # Was n_estimators {50, 100} x max_depth {2, 4, 8}.
            # CHANGED (2026-12-17): depth 8 added back ({1, 2, 4} made the
            # forest significantly worse than LASSO at baseline).
            model = RandomForestRegressor(n_estimators=100, random_state=random_seed)
            param_grid = {'max_depth': [1, 2, 4, 8]}
            grid_search = GridSearchCV(model, param_grid, cv=3)
            grid_search.fit(x_train, y_train)  # unweighted, as before
            return grid_search.predict

        if model_name == 'Gradient_Boosting':
            # CHANGED for the full rerun: learning rate fixed at 0.1 (was
            # [.1, .5, 1]) and depth 8 dropped, cutting the grid from 54 to 12
            # settings; and the
            # search uses staged_gb_search, which gives the same result as
            # GridSearchCV(cv=3) over this grid but fits each depth/leaf
            # setting once with 100 trees and scores it after 50 and 100.
            return staged_gb_search(
                x_train, y_train, random_seed,
                # CHANGED: depth 8 dropped (chosen in 1 of 47 checked searches,
                # costing at most 0.0013 in cross-validated R^2 there; it took
                # about half the search time).
                # CHANGED (grids, 2026-12-16): 100 trees; depth from {1, 2, 4}
                # by 3-fold CV; min_samples_leaf not tuned (sklearn default 1).
                # Was trees {50, 100} x depth {2, 4} x leaf {1, 5, 10}.
                n_estimators=[100], max_depth=[1, 2, 4],
                min_samples_leaf=[1], learning_rate=.1,
            ).predict

        if model_name == 'Asset_Index':
            model = PCA(n_components=1)
            model.fit_transform(x_train[assets[country]]).flatten()
            return lambda x: model.transform(x[assets[country]]).flatten()

        if model_name == 'Stepwise':
            x_train = x_train.copy()
            x_train['intercept'] = np.ones(len(y_train))
            selected = forward_stepwise_OLS_incremental(x_train, y_train, w, random_seed, n_folds)
            fitted = sm.WLS(y_train, x_train[selected], weights=w).fit()

            def predict(x):
                x = x.copy()
                x['intercept'] = np.ones(len(x))
                return fitted.predict(x[selected])
            return predict

        raise ValueError(f'Not a valid model_name: {model_name}')

    for t1, wave1 in enumerate(waves):
        predict = fit_predictor(wave1[wave1['hhid'].isin(train_ids)])
        for t2, wave2 in enumerate(waves):
            for t3, wave3 in enumerate(waves):
                if t1 <= t3 and t2 <= t3:
                    test2 = wave2[wave2['hhid'].isin(test_ids)]
                    test3 = wave3[wave3['hhid'].isin(test_ids)]
                    # CHANGED (bug fix, 2026-12-16): put the data-wave rows in the
                    # evaluation wave's household order. Predictions on wave t2
                    # data were matched to wave t3 outcomes by row position, and
                    # households are not in the same order in every wave (Uganda
                    # from 2011: 44-95% of rows mismatched; Tanzania 2019: 0.5%).
                    test2 = test2.set_index('hhid').loc[test3['hhid']].reset_index()

                    x_test = test2.drop([outcome] + extras, axis=1)
                    y_test = np.log(test3[outcome])
                    yhat_test = predict(x_test)

                    results = pd.DataFrame(
                        [list(y_test), list(yhat_test), list(test3['Weight']), list(test3['capita'])]
                    ).T
                    results.columns = ['y_test', 'yhat_test', 'weight', 'hh members']

                    if np.std(results['yhat_test']) > 100000:
                        print(f'Warning: Crazy prediction SD for {country}, {model_name}, seed {random_seed}')

                    # CHANGED (weight fix): weighted metrics computed directly
                    # (pmt_weights.py) instead of expanding each household into
                    # `weight` copies; identical for integer weights.
                    y = results['y_test'].to_numpy(dtype=float)
                    yhat = results['yhat_test'].to_numpy(dtype=float)
                    weights = results['weight'].to_numpy(dtype=float)

                    row = {
                        'bootstrap_seed': random_seed,
                        'Model year': wave_labels[t1],
                        'Data year': wave_labels[t2],
                        'Evaluation year': wave_labels[t3],
                        'Model time gap': wave_labels[t3] - wave_labels[t1],
                        'Data time gap': wave_labels[t3] - wave_labels[t2],
                        'R2': weighted_r2(y, yhat, weights),
                        'Spearman': weighted_spearman(y, yhat, weights),
                    }

                    for threshold in np.arange(10, 100, 10):
                        y_test_cutoff = weighted_percentile(y, weights, threshold)
                        yhat_test_cutoff = weighted_percentile(yhat, weights, threshold)

                        eligible = y < y_test_cutoff
                        chosen = yhat < yhat_test_cutoff
                        recall, eer, ier = weighted_targeting_rates(eligible, chosen, weights)
                        row[f'Recall({threshold})'] = recall
                        row[f'EER/TER({threshold})'] = eer
                        row[f'IER({threshold})'] = ier

                        # CHANGED (2026-12-16): Stepwise utility gains removed
                        # (computed for Stepwise only and not used downstream).
                    rows.append(row)

    data = pd.DataFrame(rows)
    outdir = os.path.join(results_dir, model_name, 'bootstrap_parts', country)
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f'seed_{random_seed}.csv')
    data.to_csv(outfile, index=False)
    print(f'Wrote {outfile}')


def decode_task_id(task_id, n_bootstraps=N_BOOTSTRAPS):
    n_models = len(MODEL_NAMES)
    country_idx = task_id // (n_models * n_bootstraps)
    rem = task_id % (n_models * n_bootstraps)
    model_idx = rem // n_bootstraps
    random_seed = rem % n_bootstraps
    return COUNTRIES[country_idx], MODEL_NAMES[model_idx], random_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task-id', type=int, default=None, help='Usually $SLURM_ARRAY_TASK_ID')
    parser.add_argument('--country', type=str, default=None)
    parser.add_argument('--model-name', type=str, default=None)
    parser.add_argument('--random-seed', type=int, default=None)
    parser.add_argument('--n-folds', type=int, default=2)
    parser.add_argument('--data-dir', type=str, default='Data')
    parser.add_argument('--results-dir', type=str, default='Results')
    args = parser.parse_args()

    if args.task_id is not None:
        country, model_name, random_seed = decode_task_id(args.task_id)
    else:
        if args.country is None or args.model_name is None or args.random_seed is None:
            raise ValueError('Provide either --task-id or all of --country, --model-name, --random-seed')
        country, model_name, random_seed = args.country, args.model_name, args.random_seed

    print(f'Running country={country}, model={model_name}, seed={random_seed}, n_folds={args.n_folds}')
    run_ml_one_bootstrap(
        country=country,
        model_name=model_name,
        random_seed=random_seed,
        n_folds=args.n_folds,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
    )


if __name__ == '__main__':
    main()
