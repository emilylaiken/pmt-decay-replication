"""
Register decay simulations (Tables S9, S10).

Extracted from RegisterDecay.ipynb cells 0 and 2 (helpers and run_ml), with the
drivers of cells 4 (Uganda: actual and random split-offs) and 6 (other
countries: random split-offs) below. Changes, each marked CHANGED in the code:
  - household growth rates come from Table S8
    (PMT_Replication/output/intermediate/household_growth.csv);
  - each bootstrap seeds NumPy's global generator (the notebook did not, so
    the random split-off draws were not reproducible);
  - new households are reweighted on a fresh copy of the evaluation wave (the
    notebook reweighted in place, compounding weights); --legacy-weights
    restores the notebook behaviour;
  - the Lasso fit is cached per training wave (identical results, faster).
A (country, scenario, policy) task whose output exists is skipped.

Writes RegisterDecay/Results/Lasso/<country>_<scenario>_<policy>.csv.
Usage (from the PMT folder): python run_register_decay.py [--jobs 7] [--legacy-weights]
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV, LassoCV, LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, recall_score, mean_squared_error
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from scipy.stats import spearmanr
import warnings
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pmt_weights import (normalize_weights, normalize_weights_by_wave, weighted_percentile, weighted_r2,  # noqa: E402
                         weighted_spearman, weighted_targeting_rates)
warnings.filterwarnings('ignore')

def forward_stepwise_OLS(x_train, y_train, weights, random_seed, n_folds):
    """
    Forward stepwise variable selection using OLS, with variable selection on test set MSE
    
    Parameters:
    x_train (pandas DataFrame): training set household characteristics 
    y_train (pandas DataFrame): training set consumption per person
    weights (pandas DataFrame): HH weights from the population sample survey
    random_seed (): seed for random train/test split
    n_folds (int): 75/25% train/val split if == 2, k-fold crossval if > 2
    
    Returns:
    selected (list): List of predictor variables, in order of selection
    """
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    train_ids, val_ids = train_test_split(range(len(y_train)), random_state=random_seed, test_size=0.25)
    remaining = list(x_train.columns)
    remaining.remove('intercept')
    selected, current_vars = ['intercept'], ['intercept'] 
    
    model = sm.WLS(y_train.iloc[train_ids], x_train.iloc[train_ids][selected], weights=weights.iloc[train_ids])
    fitted_model = model.fit()
    yhat_val = fitted_model.predict(x_train.iloc[val_ids][selected])
    # CHANGED (2026-12-16): survey-weighted validation MSE.
    mse_current = mean_squared_error(y_train.iloc[val_ids], yhat_val, sample_weight=weights.iloc[val_ids])
    mse_best = mse_current
    
    while len(remaining) > 0:
        for var in remaining:
            candidates = selected + [var]
            if n_folds == 2:
                model = sm.WLS(y_train.iloc[train_ids], x_train.iloc[train_ids][candidates], 
                               weights=weights.iloc[train_ids])
                fitted_model = model.fit()
                yhat_val = fitted_model.predict(x_train.iloc[val_ids][candidates])
                mse_candidate = mean_squared_error(y_train.iloc[val_ids], yhat_val, sample_weight=weights.iloc[val_ids])
                if mse_candidate < mse_current:
                    current_vars = candidates
                    mse_current = mse_candidate
            elif n_folds > 2:
                mse_candidate = np.zeros(n_folds)
                for k, (train_ids, val_ids) in enumerate(kfold.split(range(len(x_train)))):
                    model = sm.WLS(y_train.iloc[train_ids], x_train.iloc[train_ids][candidates], 
                                   weights=weights.iloc[train_ids])
                    fitted_model = model.fit()
                    yhat_val = fitted_model.predict(x_train.iloc[val_ids][candidates])
                    mse_candidate[k] = mean_squared_error(y_train.iloc[val_ids], yhat_val, sample_weight=weights.iloc[val_ids])
                if np.mean(mse_candidate) < mse_current:
                    current_vars = candidates
                    mse_current = np.mean(mse_candidate)
        if current_vars == selected:
            break
        remaining.remove(current_vars[-1])
        selected = current_vars
        mse_best = mse_current
    return selected

def ee_rate(eligible, chosen):
    """
    Exclusion error rate, aka undercoverage or false negative rate, is the proportion of the eligible who are 
    wrongly excluded.
    EER = FN / (FN + TP)
    This measure is equivalent to the Targeting Error Rate, as we fix the number of beneficiaries to the target 
    coverage.
    The function spells the operations to mirror the other metrics, but can be rolled into:
    np.sum(np.logical_and(y_test_binary, 1-np.array(yhat_test_binary))) / np.sum(y_test_binary)
    
    Parameters:
    eligible (0/1 int tuple): 1 households whose true consumption is below the threshold
    chosen  (0/1 int tuple): 1 for households whose estimated consumption is below the threshold
    
    Returns:
    eer (float): Exclusion error rate
    """
    not_chosen = 1 - np.array(chosen)
    wrongly_excluded = np.logical_and(eligible, not_chosen)
    eer = np.sum(wrongly_excluded) / np.sum(eligible)
    return eer

def ie_rate(eligible, chosen):
    """
    
    This definition of the IER [FP / (FP + TP)] of the IER, or leakage, is standard in social 
    protection. It's changed from an earlier version of the code, when a 'true IER' was used.
    
    Parameters:
    eligible (0/1 int tuple): 1 households whose true consumption is below the threshold
    chosen  (0/1 int tuple): 1 for households whose estimated consumption is below the threshold
    
    Returns:
    ier (float): Inclusion error rate
    """
    ineligible = 1 - np.array(eligible)
    wrongly_included = np.logical_and(ineligible, chosen)
    ier = np.sum(wrongly_included) / np.sum(chosen)
    return ier

def run_ml(country, model_name, bootstraps, scenario=None, policy='on-demand'):
    """
    Scenarios
    random: randomly chosen split-offs from panel, for any country
    actual: all actual Uganda split-offs, reweighted
    [Park 3: bootstrapped split-offs, Uganda only]
    
    Policies
    'on-demand': New HH are registered, thus included in inference/test sets
    'fixed_cov': New HH not registered, implemented as extremely high y_hat
    'sweep': As fixed_cov, but new HH not included for eligibility treshold quantile
    pop_gro_yrs = range(wave_labels.max() - wave_labels.min())
    
    # if policy == 'on-demand': it'simply a longer inference/test set and nothing else changes
    # if policy == 'fixed_cov': HH added to test set, y_hat set extremely high for these, 
                    steady quantile of eligibility threhsold
    # if policy == 'falling_cov': HH added to test set, y_hat set extremely high for these, 
                    declining quantile of eligibility threshold
    
    """
    base_test_size = 0.25
    # CHANGED: household growth rates from Table S8 (table_s8.py), not the old
    # hard-coded values (Ghana 0.034 and Tanzania 0.031 were inconsistent with S8).
    hh_growth_dict = HH_GROWTH
    
    if country == 'Uganda':
        df = pd.read_csv('Data/Uganda_register.csv')
        splitweight11  = np.mean(df['Weight'].loc[np.logical_and(df['Weight'].isna() == False, df['splitoff'] == 2011)])
        # CHANGED (2026-12-16): .loc on the frame, not chained assignment
        # (which stops updating under pandas 3 copy-on-write).
        df.loc[df['Weight'].isna(), 'Weight'] = splitweight11
        extras = ['hhid', 'Weight', 'Wave', 'capita', 'splitoff']
        panel_ids = list(df['hhid'].loc[df['splitoff']==0].unique())
        if scenario == 'actual':
            new_ids = list(df['hhid'].loc[df['splitoff'] > 0].unique())
    elif country != 'Uganda' and scenario == 'actual':
        print('Scenario can only be set to actual if the only country is Uganda')
    else:
        df = pd.read_csv('Data/' + country + '.csv')
        panel_ids = list(df['hhid'].unique())
        extras = ['hhid', 'Weight', 'Wave', 'capita']

    # CHANGED (weight fix): weights divided by the country mean, as floats.
    # Was 100 * (w - min) / (max - min) truncated to int, which zeroed 0.6-11.5%
    # of households (and numpy.repeat then truncated the fractional weights of
    # reweighted new households). See pmt_weights.py.
    # CHANGED (2026-12-16): normalized by each wave's mean, not the country mean.
    df['Weight'] = normalize_weights_by_wave(df)
    wave_labels = sorted(list(df['Wave'].unique()))
    waves = [df[df['Wave'] == wave_label] for wave_label in wave_labels]
    outcome = 'Per Capita Consumption'
    
    metrics = {**{'r2':[],
                  'spearman':[]}, 
               **{'recall_' + str(i):[] for i in np.arange(10, 100, 10)}, 
               **{'eer_' + str(i):[] for i in np.arange(10, 100, 10)}, 
               **{'ier_' + str(i):[] for i in np.arange(10, 100, 10)},
               **{'utility_' + str(i):[] for i in np.arange(10, 100, 10)}}
    
    pop_gro_yrs = np.max(wave_labels) - np.min(wave_labels)
    train_test_ratio = (1 - base_test_size) /  base_test_size
    pop_gro_factor = ((1 + hh_growth_dict[country]) ** pop_gro_yrs) - 1
    initial_split = (1 + pop_gro_factor) / (1 + train_test_ratio + pop_gro_factor)
    second_split = pop_gro_factor / (1 + pop_gro_factor)
    
    for random_seed in range(bootstraps):
        print(random_seed, end='\r')
        # CHANGED: seed the global generator used by np.random.choice and
        # (formerly also np.random.rand) below, so runs are reproducible.
        np.random.seed(random_seed)
        lasso_cache = {}
        
        if scenario == 'random':
            train_ids, tmp_ids = train_test_split(panel_ids, random_state=random_seed, test_size=initial_split)
            base_test_ids, new_ids = train_test_split(tmp_ids, random_state=random_seed, test_size=second_split)
        else:
            train_ids, base_test_ids = train_test_split(panel_ids, random_state=random_seed, test_size=base_test_size)
        
        n_base_hh = len(base_test_ids)
        n_test_hh = [np.round(n_base_hh * (1 + hh_growth_dict[country]) ** yr) for yr in range(pop_gro_yrs+1)]
        n_new_hh = [(n_test_hh[yr] - n_test_hh[0]).astype(int) for yr in range(pop_gro_yrs+1)] 
        r2 = {}
        spearman = {}
        recall = {i:{} for i in np.arange(10, 100, 10)}
        eer = {i:{} for i in np.arange(10, 100, 10)}
        ier = {i:{} for i in np.arange(10, 100, 10)}
        utility = {i:{} for i in np.arange(10, 100, 10)}
        
        for t1, wave1 in enumerate(waves):
            selected = []
            for t2, wave2 in enumerate(waves):
                for t3, wave3 in enumerate(waves):
                    if t1 <= t3 and t2 <= t3:
                        # CHANGED: reweight a fresh copy. The notebook modified
                        # waves[t3] in place, so new households' weights were
                        # multiplied again on every later iteration and bootstrap.
                        if not LEGACY_WEIGHTS:
                            wave3 = waves[t3].copy()
                        n_gro_yrs = wave3['Wave'].iloc[0] - wave2['Wave'].iloc[0]
                        if scenario == 'random':
                            extra_hh = np.random.choice(new_ids, n_new_hh[n_gro_yrs], replace=False)
                        elif scenario == 'actual':
                            # the hhid of the households that are were added between t2 and t3
                            added_ids = np.logical_and(wave3['hhid'].isin(new_ids), wave3['hhid'].isin(wave2['hhid'])==False)
                            extra_hh = list(wave3['hhid'].loc[added_ids])
                        else:
                            extra_hh = []
                        
                        test_ids = base_test_ids[:]
                        # test_ids.extend(extra_hh)

                        # Weight adjustment
                        base_weight = wave3['Weight'].loc[wave3['hhid'].isin(base_test_ids)].sum()
                        target_weight = base_weight * ((1 + hh_growth_dict[country]) ** n_gro_yrs) - base_weight
                        actual_weight = wave3['Weight'].loc[wave3['hhid'].isin(extra_hh)].sum()
                        reweigh_factor = target_weight / actual_weight
                        # CHANGED (2026-12-16): .loc on the frame, not chained assignment.
                        extra_mask = wave3['hhid'].isin(extra_hh)
                        wave3.loc[extra_mask, 'Weight'] = wave3.loc[extra_mask, 'Weight'] * reweigh_factor
                        
                        # Un-used item removed and others renamed for clarity
                        train = wave1[wave1['hhid'].isin(train_ids)]
                        infer_base = wave2[wave2['hhid'].isin(test_ids)]
                        test_base = wave3[wave3['hhid'].isin(test_ids)]
                        # CHANGED (bug fix, 2026-12-16): put the data-wave rows in the
                        # evaluation wave's household order. They were matched by
                        # row position, and Uganda_register.csv is not in the same
                        # household order across waves (87-99% of rows mismatched).
                        infer_base = infer_base.set_index('hhid').loc[test_base['hhid']].reset_index()
                        added = wave3[wave3['hhid'].isin(extra_hh)]
                        infer = pd.concat([infer_base, added], axis=0)
                        test = pd.concat([test_base, added], axis=0)
                        new_hh_mask = test['hhid'].isin(extra_hh)
                        
                        x_train = train.drop([outcome] + extras, axis=1)
                        x_train = x_train.astype('float')
                        y_train = np.log(train[outcome])
                        x_test = infer.drop([outcome] + extras, axis=1)
                        x_test = x_test.astype('float')
                        y_test = np.log(test[outcome])
                        
                        if model_name == 'Ridge':
                            model = RidgeCV(alphas=np.logspace(-3, 3, 10), fit_intercept=True)
                            model.fit(x_train, y_train, sample_weight=train['Weight'])
                            yhat_test = model.predict(x_test)
                        
                        elif model_name == 'Lasso':
                            # Fit once per training wave: the training data depend
                            # only on t1 and the fit is deterministic (same results).
                            if t1 not in lasso_cache:
                                model = LassoCV(fit_intercept=True)
                                model.fit(x_train, y_train, sample_weight=train['Weight'])
                                lasso_cache[t1] = model
                            yhat_test = lasso_cache[t1].predict(x_test)
                            
                        elif model_name == 'OLS':
                            x_train, x_test = sm.add_constant(x_train), sm.add_constant(x_test)
                            model = sm.WLS(y_train, x_train, weights=train['Weight'])
                            fitted_model = model.fit()
                            yhat_test = fitted_model.predict(x_test)
                        
                        elif model_name == 'Random_Forest':
                            # CHANGED (grids, 2026-12-16; not used: this stage
                            # fits Lasso only): 100 trees, depth {1, 2, 4}.
                            model = RandomForestRegressor(n_estimators=100)
                            param_grid = {'max_depth': [1, 2, 4]}
                            grid_search = GridSearchCV(model, param_grid, cv=3)
                            grid_search.fit(x_train, y_train)
                            yhat_test = grid_search.predict(x_test)
                        
                        elif model_name == 'Gradient_Boosting':
                            # CHANGED (grids, 2026-12-16; not used): 100 trees,
                            # depth {1, 2, 4}, learning rate 0.1, leaf not tuned.
                            model = GradientBoostingRegressor(n_estimators=100, learning_rate=.1)
                            param_grid = {'max_depth': [1, 2, 4]}
                            grid_search = GridSearchCV(model, param_grid, cv=3)
                            grid_search.fit(x_train, y_train)
                            yhat_test = grid_search.predict(x_test)
                        
                        elif model_name == 'Asset_Index':
                            x_train = x_train[assets[country]]
                            x_test = x_test[assets[country]]
                            model = PCA(n_components=1)
                            yhat_train = model.fit_transform(x_train).flatten()
                            yhat_test = model.transform(x_test).flatten()
                        
                        elif model_name == 'Stepwise':
                            x_train['intercept'], x_test['intercept'] = np.ones(len(y_train)), \
                            np.ones(len(y_test))
                            if not selected:
                                selected = forward_stepwise_OLS(x_train, y_train, train['Weight'], random_seed, 
                                                                n_folds)
                            model = sm.WLS(y_train, x_train[selected], weights=train['Weight'])
                            fitted_model = model.fit()
                            yhat_test = fitted_model.predict(x_test[selected])
                            
                        else:
                            print('Not a valid model')
                        
                        if policy == 'fixed_cov' or policy == 'falling_cov':
                            yhat_test = np.array(yhat_test)
                            yhat_test[new_hh_mask] = 999

                        results = pd.DataFrame([list(y_test), list(yhat_test), list(test['Weight']), 
                                               list(test['capita'])]).T
                        results.columns = ['y_test', 'yhat_test', 'weight', 'hh members']
                        
                        if np.std(results['yhat_test']) > 100000:
                            print('Warning: Crazy prediction SD')
                                                
                        # CHANGED (weight fix): weighted metrics computed directly
                        # (pmt_weights.py) instead of expanding each household into
                        # `weight` copies; identical for integer weights.
                        y = results['y_test'].to_numpy(dtype=float)
                        yhat = results['yhat_test'].to_numpy(dtype=float)
                        w = results['weight'].to_numpy(dtype=float)

                        r2[(t1, t2, t3)] = weighted_r2(y, yhat, w)
                        spearman[(t1, t2, t3)] = weighted_spearman(y, yhat, w)

                        for threshold in np.arange(10, 100, 10):
                            y_test_cutoff = weighted_percentile(y, w, threshold)
                            if policy == 'falling_cov':
                                registered = yhat < 999
                                yhat_test_cutoff = weighted_percentile(yhat[registered], w[registered], threshold)
                            else:
                                yhat_test_cutoff = weighted_percentile(yhat, w, threshold)
                            rec, ee, ie = weighted_targeting_rates(y < y_test_cutoff, yhat < yhat_test_cutoff, w)
                            recall[threshold][(t1, t2, t3)] = rec
                            eer[threshold][(t1, t2, t3)] = ee
                            ier[threshold][(t1, t2, t3)] = ie


        metrics['r2'].append(r2)
        metrics['spearman'].append(spearman)
        for threshold in np.arange(10, 100, 10):
            metrics['recall_' + str(threshold)].append(recall[threshold])
            metrics['eer_' + str(threshold)].append(eer[threshold])
            metrics['ier_' + str(threshold)].append(ier[threshold])

    data = []
    for t1, model_wave in enumerate(wave_labels):
        for t2, data_wave in enumerate(wave_labels):
            for t3, evaluation_wave in enumerate(wave_labels):
                if t1 <= t3 and t2 <= t3:
                    row = [model_wave,
                           data_wave,
                           evaluation_wave,
                           evaluation_wave - model_wave, 
                           evaluation_wave - data_wave, 
                           np.mean([metrics['r2'][i][(t1, t2, t3)] for i in range(len(metrics['r2']))]),
                           np.std([metrics['r2'][i][(t1, t2, t3)] for i in range(len(metrics['r2']))]),
                           np.mean([metrics['spearman'][i][(t1, t2, t3)] for i in range(bootstraps)]), 
                           np.std([metrics['spearman'][i][(t1, t2, t3)] for i in range(bootstraps)])]
                    row = row + [np.mean([metrics['recall_' + str(threshold)][i][(t1, t2, t3)] 
                               for i in range(bootstraps)]) for threshold in np.arange(10, 100, 10)]
                    row = row + [np.std([metrics['recall_' + str(threshold)][i][(t1, t2, t3)] 
                              for i in range(bootstraps)]) for threshold in np.arange(10, 100, 10)] 
                    row = row + [np.mean([metrics['eer_' + str(threshold)][i][(t1, t2, t3)] 
                               for i in range(bootstraps)]) for threshold in np.arange(10, 100, 10)]
                    row = row + [np.std([metrics['eer_' + str(threshold)][i][(t1, t2, t3)] 
                              for i in range(bootstraps)]) for threshold in np.arange(10, 100, 10)]
                    row = row + [np.mean([metrics['ier_' + str(threshold)][i][(t1, t2, t3)] 
                               for i in  range(bootstraps)]) for threshold in np.arange(10, 100, 10)]
                    row = row + [np.std([metrics['ier_' + str(threshold)][i][(t1, t2, t3)] 
                              for i in range(bootstraps)]) for threshold in np.arange(10, 100, 10)]
                    data.append(row)
                    
    data = pd.DataFrame(data)
    columns = ['Model year', 'Data year', 'Evaluation year', 'Model time gap', 'Data time gap','R2 mean', 
                    'R2 std', 'Spearman mean', 'Spearman std'] + \
                        ['Recall(%i) mean' % threshold for threshold in np.arange(10, 100, 10)] + \
                        ['Recall(%i) std' % threshold for threshold in np.arange(10, 100, 10)] + \
                        ['EER/TER(%i) mean' % threshold for threshold in np.arange(10, 100, 10)] + \
                        ['EER/TER(%i) std' % threshold for threshold in np.arange(10, 100, 10)] + \
                        ['IER(%i) mean' % threshold for threshold in np.arange(10, 100, 10)] + \
                        ['IER(%i) std' % threshold for threshold in np.arange(10, 100, 10)]
    data.columns = columns
    
    if not os.path.exists('RegisterDecay/Results/' + model_name + '/'):
        os.makedirs('RegisterDecay/Results/' + model_name + '/', exist_ok=True)  # CHANGED: parallel jobs raced here 
    data.to_csv('RegisterDecay/Results/' + model_name + '/' + country + '_' + scenario + '_' + policy + '.csv', index=False)

GROWTH_FILE = 'PMT_Replication/output/intermediate/household_growth.csv'
LEGACY_WEIGHTS = False


def _load_growth():
    g = pd.read_csv(GROWTH_FILE).dropna(subset=['hh_growth_pct'])
    return dict(zip(g['country'], g['hh_growth_pct'] / 100))


HH_GROWTH = _load_growth() if os.path.exists(GROWTH_FILE) else None

TASKS = ([('Uganda', scene, pol) for scene in ['actual', 'random']
          for pol in ['falling_cov', 'fixed_cov', 'on-demand']]
         + [(c, 'random', pol) for c in ['Nigeria', 'Ethiopia', 'Tanzania', 'Ghana', 'Peru']
            for pol in ['falling_cov', 'fixed_cov', 'on-demand']])


def run_task(country, scene, pol, bootstraps):
    out = f'RegisterDecay/Results/Lasso/{country}_{scene}_{pol}.csv'
    if os.path.exists(out):
        return f'{out}: skipped'
    run_ml(country, 'Lasso', bootstraps, scenario=scene, policy=pol)
    return f'{out}: done'


if __name__ == '__main__':
    import argparse
    from joblib import Parallel, delayed
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, default=7)
    p.add_argument('--bootstraps', type=int, default=100)
    p.add_argument('--legacy-weights', action='store_true')
    args = p.parse_args()
    if HH_GROWTH is None:
        raise SystemExit(f'{GROWTH_FILE} not found: run PMT_Replication/code/table_s9.py first.')
    LEGACY_WEIGHTS = args.legacy_weights  # module global, captured when tasks are sent
    print('Legacy (compounding) weights:', LEGACY_WEIGHTS)
    print('Household growth rates (Table S8):', {k: round(v, 4) for k, v in HH_GROWTH.items()})
    for r in Parallel(n_jobs=args.jobs, backend='loky', verbose=5)(
            delayed(run_task)(c, s, pol, args.bootstraps)
            for c, s, pol in TASKS):
        print(r, flush=True)
    print('ALL DONE')
