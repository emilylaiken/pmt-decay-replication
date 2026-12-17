"""
Distributionally robust models (Table 5, Table S7, Figure 2).

Extracted from AddressingModelDecay.ipynb: cells 0 and 1 (imports, weighted
statistics; plotting imports dropped), 17-31 (GroupDRO, IRM, importance
reweighting, conditional shift, penalized Lasso, time-series models) and 33
(simulation loop), with cell 34's driver replaced by the command line below.
Only change to the logic: a bootstrap whose output already exists is skipped,
so an interrupted run can resume.

Writes AddressingModelDecay/<country>/<seed>.csv.

Usage: python run_robust_models.py [--countries ...] [--bootstraps 100] [--jobs 7]
"""


import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV, LassoCV, LinearRegression, Lasso
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, recall_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from scipy.stats import spearmanr
import cvxpy as cp
import statsmodels.api as sm
import os
import math
import warnings

warnings.filterwarnings("ignore")

def m(x, w):
    """Weighted Mean"""
    return np.sum(x * w) / np.sum(w)

def cov(x, y, w):
    """Weighted Covariance"""
    return np.sum(w * (x - m(x, w)) * (y - m(y, w))) / np.sum(w)

def weighted_corr(x, y, w):
    """Weighted Correlation"""
    return cov(x, y, w) / np.sqrt(cov(x, x, w) * cov(y, y, w))

def _group_dro_problem(x_train, y_train, groupids, weights):
    """
    GroupDRO problem with the L1 strength alpha as a cvxpy Parameter.

    CHANGED (speed): the problem is built once and re-solved for each alpha
    instead of being rebuilt for every grid value; same objective and solver.
    """
    if isinstance(x_train, pd.DataFrame):
        x_train = x_train.values

    y_train = np.asarray(y_train)
    weights = np.asarray(weights)
    groupids = np.asarray(groupids)

    n_features = x_train.shape[1]

    beta = cp.Variable(n_features)
    c = cp.Variable()
    t = cp.Variable()
    alpha = cp.Parameter(nonneg=True)

    constraints = []

    for group in np.unique(groupids):
        ix = groupids == group

        X_g = x_train[ix]
        y_g = y_train[ix]
        w_g = weights[ix]

        residuals_g = X_g @ beta + c - y_g
        group_loss_g = cp.sum(cp.multiply(w_g, cp.square(residuals_g))) / np.sum(w_g)

        constraints.append(group_loss_g <= t)

    objective = cp.Minimize(t + alpha * cp.norm1(beta))
    problem = cp.Problem(objective, constraints)

    def solve(alpha_value):
        alpha.value = alpha_value
        problem.solve(solver=cp.CLARABEL)
        return beta.value, c.value

    return solve


def group_dro_fit(x_train, y_train, groupids, weights, alpha):
    return _group_dro_problem(x_train, y_train, groupids, weights)(alpha)

def group_dro_predict(beta_value, c_value, x_test):
    
    if isinstance(x_test, pd.DataFrame):
        x_test = x_test.values
    
    return x_test @ beta_value + c_value

def group_dro_cv_fit(x, y, groupids, weights):
    
    x_train, x_val, y_train, y_val, groups_train, groups_val, weights_train, weights_val = \
        train_test_split(x, y, groupids, weights, random_state=0, test_size=0.25, shuffle=True)
        
    alpha_values = np.logspace(-5, 2, 20)
    r2s = []
    solve = _group_dro_problem(x_train, y_train, groups_train, weights_train)

    for alpha in alpha_values:
        beta, c = solve(alpha)
        yhat_val = group_dro_predict(beta, c, x_val)
        r2s.append(r2_score(y_val, yhat_val, sample_weight=weights_val))
    
    best_alpha = alpha_values[np.argmax(r2s)]
    beta, c = group_dro_fit(x, y, groupids, weights, best_alpha)
    
    return beta, c

def _irm_problem(x_train, y_train, environments, weights):
    """
    IRM problem with the L1 strength alpha and penalty weight eta as cvxpy
    Parameters.

    CHANGED (speed): the problem is built once and re-solved for each
    (alpha, eta) instead of being rebuilt for each of the 100 grid points;
    same objective and default solver.
    """
    n_features = len(x_train.columns)

    if isinstance(x_train, pd.DataFrame):
        x_train = x_train.values

    environments = pd.Series(np.asarray(environments))
    env_values = environments.to_numpy()
    y_train = np.asarray(y_train)
    weights = np.asarray(weights)

    # Initialize model parameters
    beta = cp.Variable(n_features)  # Coefficients
    c = cp.Variable()               # Intercept
    alpha = cp.Parameter(nonneg=True)
    eta = cp.Parameter(nonneg=True)

    env_losses = []  # Environment-specific losses
    penalty_terms = []  # Environment-specific penalties

    for e in environments.unique():
        mask = env_values == e
        X_e, y_e = x_train[mask], y_train[mask]
        weights_e = weights[mask]
        residuals = X_e @ beta + c - y_e
        loss_e = cp.sum(cp.multiply(weights_e, cp.square(residuals))) / (2 * np.sum(weights_e))
        env_losses.append(loss_e)

        # Invariance penalty: squared gradient norm of loss
        grad_penalty = cp.norm2(X_e.T @ cp.multiply(weights_e, residuals) / np.sum(weights_e)) ** 2
        penalty_terms.append(grad_penalty)

    total_loss = cp.sum(cp.hstack(env_losses))
    penalty_term = cp.sum(cp.hstack(penalty_terms))
    regularization = alpha * cp.norm1(beta)

    problem = cp.Problem(cp.Minimize(total_loss + eta * penalty_term + regularization))

    def solve(alpha_value, eta_value):
        alpha.value = alpha_value
        eta.value = eta_value
        problem.solve()
        return beta.value, c.value

    return solve


def irm_fit(x_train, y_train, environments, weights, alpha, eta=1):
    return _irm_problem(x_train, y_train, environments, weights)(alpha, eta)

def irm_predict(beta_value, c_value, x_test):
    
    if isinstance(x_test, pd.DataFrame):
        x_test = x_test.values
    
    return x_test @ beta_value + c_value

def irm_cv_fit(x, y, groupids, weights):
    
    x_train, x_val, y_train, y_val, groups_train, groups_val, weights_train, weights_val = \
        train_test_split(x, y, groupids, weights, random_state=0, test_size=0.25, shuffle=True)
        
    alpha_grid = np.logspace(-4, 1, 10)  # Regularization strength grid
    eta_grid = np.logspace(-2, 2, 10) 
    r2s = {}
    solve = _irm_problem(x_train, y_train, groups_train, weights_train)

    for alpha in alpha_grid:
        r2s[alpha] = {}
        for eta in eta_grid:
            beta, c = solve(alpha, eta)
            yhat_val = irm_predict(beta, c, x_val)
            r2s[alpha][eta] = r2_score(y_val, yhat_val, sample_weight=weights_val)
            
    max_value = float('-inf')
    max_indices = None

    for outer_key, inner_dict in r2s.items():
        for inner_key, value in inner_dict.items():
            if value > max_value:
                max_value = value
                max_indices = (outer_key, inner_key)
    
    best_alpha, best_eta = max_indices
    beta, c = irm_fit(x, y, groupids, weights, best_alpha, best_eta)
    
    return beta, c

def tuned_discriminator(random_seed):
    """
    Random-forest discriminator for importance reweighting and conditional
    shift correction.

    CHANGED (grids, 2026-12-16): 100 trees; depth from {1, 2, 4} by 3-fold CV.
    Was RandomForestClassifier with sklearn defaults (100 trees, no depth
    limit) and no tuning.
    """
    return GridSearchCV(
        RandomForestClassifier(n_estimators=100, random_state=random_seed),
        {"max_depth": [1, 2, 4]}, cv=3)


def get_reweighting_weights(wave_source, wave_target, train_ids, outcome, extras, random_seed, eps=0.01,
                            test_ids=None):
    # CHANGED (2026-12-17): with test_ids, also returns the discriminator's AUC
    # on the held-out test households of both waves (Figure S9 reads it, so it
    # no longer refits every discriminator).

    wave_source = wave_source.copy()
    wave_target = wave_target.copy()

    wave_source['descriminator'] = 0
    wave_target['descriminator'] = 1

    train_descriminator = pd.concat([
        wave_source[wave_source['hhid'].isin(train_ids)],
        wave_target[wave_target['hhid'].isin(train_ids)]
    ])

    train_descriminator = train_descriminator.sample(frac=1, random_state=random_seed)

    x_train_descriminator = train_descriminator.drop([outcome] + extras + ['descriminator'], axis=1)
    y_train_descriminator = train_descriminator['descriminator']

    descriminator = tuned_discriminator(random_seed)
    descriminator.fit(x_train_descriminator, y_train_descriminator)

    train_pmt = wave_source[wave_source['hhid'].isin(train_ids)]

    x_train_pmt = train_pmt.drop([outcome] + extras + ['descriminator'], axis=1)

    p1 = np.clip(descriminator.predict_proba(x_train_pmt)[:, 1], eps, 1 - eps)
    p0 = np.clip(descriminator.predict_proba(x_train_pmt)[:, 0], eps, 1 - eps)

    weights = p1

    if test_ids is None:
        return weights

    test_disc = pd.concat([
        wave_source[wave_source['hhid'].isin(test_ids)],
        wave_target[wave_target['hhid'].isin(test_ids)]
    ])
    p_test = descriminator.predict_proba(
        test_disc.drop([outcome] + extras + ['descriminator'], axis=1))[:, 1]
    auc = (roc_auc_score(test_disc['descriminator'], p_test)
           if test_disc['descriminator'].nunique() == 2 else np.nan)
    return weights, auc

def reweighted_fit(wave_source, wave_target, train_ids, outcome, extras, random_seed,
                   test_ids=None):
    weights = get_reweighting_weights(wave_source, wave_target, train_ids, outcome, extras,
                                      random_seed, test_ids=test_ids)
    auc = None
    if test_ids is not None:
        weights, auc = weights
    train_pmt = wave_source[wave_source['hhid'].isin(train_ids)]
    x_train = train_pmt.drop([outcome] + extras, axis=1)
    y_train = np.log(train_pmt[outcome])
    model = LassoCV()
    model.fit(x_train, y_train, sample_weight=weights)
    if test_ids is not None:
        return model, auc
    return model

def conditional_shift_weights(wave_prev, wave_current, train_ids, outcome, extras, random_seed, eps=0.01):

    wave_prev = wave_prev.copy()
    wave_current = wave_current.copy()

    wave_prev['descriminator'] = 0
    wave_current['descriminator'] = 1

    train_descriminator = pd.concat([
        wave_prev[wave_prev['hhid'].isin(train_ids)],
        wave_current[wave_current['hhid'].isin(train_ids)]
    ])

    train_descriminator = train_descriminator.sample(frac=1, random_state=random_seed)

    # For conditional shift correction, outcome is included as a discriminator feature
    # CHANGED (bug fix, 2026-12-16): drop the label. `descriminator` was left
    # among the features (only `extras` were dropped), so the discriminator
    # could read its own label; at prediction time it was 1 for everyone.
    x_disc = train_descriminator.drop(extras + ['descriminator'], axis=1)
    y_disc = train_descriminator['descriminator']

    descriminator = tuned_discriminator(random_seed)
    descriminator.fit(x_disc, y_disc)

    train_current = wave_current[wave_current['hhid'].isin(train_ids)]

    # Include outcome here too, matching discriminator training
    x_current = train_current.drop(extras + ['descriminator'], axis=1)

    p1 = np.clip(descriminator.predict_proba(x_current)[:, 1], eps, 1 - eps)

    return p1

def conditional_shift_fit(waves, t1, train_ids, outcome, extras, random_seed):

    train_current = waves[t1][waves[t1]['hhid'].isin(train_ids)]

    x_train = train_current.drop([outcome] + extras, axis=1)
    y_train = np.log(train_current[outcome])

    model = LassoCV()

    if t1 == 0:
        model.fit(x_train, y_train)
    else:
        weights = conditional_shift_weights(waves[t1 - 1], waves[t1], train_ids, outcome, extras, random_seed)
        model.fit(x_train, y_train, sample_weight=weights)

    return model

def penalized_lasso_fit(X_train, y_train, weights_train, penalty_factors, alpha):
    
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.values
    
    n, p = X_train.shape
    beta = cp.Variable(p)  # Coefficients
    c = cp.Variable()  
    residuals = X_train @ beta + c - y_train
    loss = cp.sum(cp.multiply(weights_train, cp.square(residuals))) / (2 * cp.sum(weights_train))
    objective = cp.Minimize(loss + alpha * cp.norm1(cp.multiply(penalty_factors, beta)))
    problem = cp.Problem(objective)
    problem.solve()
    if beta.value is None:
        problem.solve(solver=cp.ECOS)
    return beta.value, c.value

def penalized_lasso_predict(beta_value, c_value, X_val):
    
    if isinstance(X_val, pd.DataFrame):
        X_val = X_val.values
        
    return X_val @ beta_value + c_value

def penalized_lasso_cv_fit(x, y, weights, x_val, y_val, weights_val, penalty_factors):

    x_train, _, y_train, _, weights_train, _, _, x_val, _, y_val, _, weights_val = \
        train_test_split(x, y, weights, x_val, y_val, weights_val, random_state=0, test_size=0.25, 
                         shuffle=True)

    alpha_values = alpha_values = np.logspace(-12, -2, 50)
    val_scores = []
    for alpha in alpha_values:
        beta, c = penalized_lasso_fit(x_train, y_train, weights_train, penalty_factors, alpha)
        yhat_val = penalized_lasso_predict(beta, c, x_val)
        val_scores.append(r2_score(y_val, yhat_val, sample_weight=weights_val))
    best_alpha = alpha_values[np.argmax(val_scores)]
    
    beta, c = penalized_lasso_fit(x, y, weights, penalty_factors, best_alpha)
    return beta, c

def build_time_series_features(
    waves,
    wave_id,
    outcome,
    extras,
    n_lags=None,
    include_differences=False,
    include_variances=False
):
    # By default, use every prior wave available
    n_lags = wave_id if n_lags is None else min(n_lags, wave_id)

    covariates = waves[0].drop(
        columns=[outcome] + extras
    ).columns.tolist()

    # --------------------------------------------------------
    # 1. Current wave
    # --------------------------------------------------------

    current = waves[wave_id][
        ["hhid"] + covariates + [outcome]
        + [c for c in extras if c != "hhid"]
    ].copy()

    current = current.rename(
        columns={c: f"{c}_current" for c in covariates}
    )

    panel = current

    features = [
        f"{c}_current" for c in covariates
    ]

    # --------------------------------------------------------
    # 2. Add lagged covariates
    # --------------------------------------------------------

    for lag in range(1, n_lags + 1):

        lagged = waves[wave_id - lag][
            ["hhid"] + covariates
        ].copy()

        lagged = lagged.rename(
            columns={
                c: f"{c}_lag{lag}"
                for c in covariates
            }
        )

        panel = panel.merge(
            lagged,
            on="hhid",
            how="inner"
        )

        features.extend(
            f"{c}_lag{lag}" for c in covariates
        )

    # Convert numeric/Boolean covariates to floats
    features = list(dict.fromkeys(features))

    panel[features] = panel[features].astype(float)

    # --------------------------------------------------------
    # 3. Differences between consecutive waves
    #
    # Construct all columns together instead of inserting
    # them individually into the DataFrame.
    # --------------------------------------------------------

    if include_differences and n_lags >= 1:

        difference_features = {}

        for lag in range(n_lags):

            newer = (
                "current" if lag == 0
                else f"lag{lag}"
            )

            older = f"lag{lag + 1}"

            for c in covariates:

                name = f"{c}_diff_{newer}_{older}"

                difference_features[name] = (
                    panel[f"{c}_{newer}"].to_numpy()
                    - panel[f"{c}_{older}"].to_numpy()
                )

        differences_df = pd.DataFrame(
            difference_features,
            index=panel.index
        )

        panel = pd.concat(
            [panel, differences_df],
            axis=1
        )

        features.extend(difference_features.keys())

    # --------------------------------------------------------
    # 4. Variances across current and lagged observations
    #
    # Again, construct columns in a batch.
    # --------------------------------------------------------

    if include_variances and n_lags >= 1:

        variance_features = {}

        for c in covariates:

            columns = (
                [f"{c}_current"]
                + [
                    f"{c}_lag{lag}"
                    for lag in range(1, n_lags + 1)
                ]
            )

            name = f"{c}_variance"

            variance_features[name] = (
                panel[columns]
                .var(axis=1, ddof=0)
                .to_numpy()
            )

        variances_df = pd.DataFrame(
            variance_features,
            index=panel.index
        )

        panel = pd.concat(
            [panel, variances_df],
            axis=1
        )

        features.extend(variance_features.keys())

    # --------------------------------------------------------
    # 5. Return
    # --------------------------------------------------------

    return panel, features

def fit_time_series_model(waves, model_wave_id, train_ids, outcome, extras,
                          include_differences=False, include_variances=False):

    n_lags = model_wave_id

    panel, features = build_time_series_features(
        waves, model_wave_id, outcome, extras, n_lags=n_lags,
        include_differences=include_differences, include_variances=include_variances
    )

    panel = panel[panel["hhid"].isin(train_ids)]

    model = LassoCV()
    model.fit(panel[features], np.log(panel[outcome]), sample_weight=panel["Weight"])

    # Store the specification so prediction uses the identical feature structure
    model.n_lags_ = n_lags
    model.include_differences_ = include_differences
    model.include_variances_ = include_variances

    return model

def evaluate_time_series_model(model, waves, evaluation_wave_id, test_ids, outcome, extras):

    # Evaluation requires at least as many prior waves as the training model used
    if evaluation_wave_id < model.n_lags_:
        return np.nan

    panel, features = build_time_series_features(
        waves, evaluation_wave_id, outcome, extras, n_lags=model.n_lags_,
        include_differences=model.include_differences_,
        include_variances=model.include_variances_
    )

    panel = panel[panel["hhid"].isin(test_ids)]
    yhat = model.predict(panel[features])

    return r2_score(np.log(panel[outcome]), yhat, sample_weight=panel["Weight"])

import os
import numpy as np
import pandas as pd

from functools import lru_cache
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso, LassoCV


# ============================================================
# 1. Settings
# ============================================================

thresholds = [10, 20, 30, 40]

metric_names = (
    ["R2", "Spearman"]
    + [f"EER/TER({p})" for p in thresholds]
)

approaches = [
    "Vanilla LASSO",
    "Multi-wave LASSO",
    "GroupDRO",
    "IRM",
    "Importance reweighting",
    "Conditional shift correction",
    "Time series (lags+differences+variances)"
]

outcome = "Per Capita Consumption"
extras = ["hhid", "Weight", "Wave", "capita"]


# ============================================================
# 2. Efficient weighted evaluation metrics
#
# Reproduces expanding each observation by its integer weight,
# without actually expanding the dataset.
# ============================================================

# CHANGED (weight fix): these now come from pmt_weights.py, which gives the
# same results for integer weights and also accepts float weights.
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pmt_weights import (normalize_weights, normalize_weights_by_wave,  # noqa: E402
                         weighted_percentile as weighted_percentile_expanded,
                         weighted_spearman as weighted_spearman_expanded)


def evaluate_predictions(y_true, y_pred, weights):
    """
    Compute R2, Spearman and EER/TER without weight expansion.

    Weights are treated as observation frequencies (floats allowed).
    """

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    weights = np.asarray(weights, dtype=float)

    valid = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & (weights > 0)
    )

    y_true = y_true[valid]
    y_pred = y_pred[valid]
    weights = weights[valid]

    if weights.sum() < 2:
        return {
            metric: np.nan
            for metric in metric_names
        }

    scores = {
        "R2": r2_score(
            y_true,
            y_pred,
            sample_weight=weights
        ),
        "Spearman": weighted_spearman_expanded(
            y_true,
            y_pred,
            weights
        )
    }

    for threshold in thresholds:

        true_cutoff = weighted_percentile_expanded(
            y_true, weights, threshold
        )

        pred_cutoff = weighted_percentile_expanded(
            y_pred, weights, threshold
        )

        eligible = y_true < true_cutoff
        chosen = y_pred < pred_cutoff

        eligible_weight = weights[eligible].sum()

        if eligible_weight == 0:
            eer = np.nan
        else:
            wrongly_excluded = eligible & (~chosen)

            eer = (
                weights[wrongly_excluded].sum()
                / eligible_weight
            )

        scores[f"EER/TER({threshold})"] = eer

    return scores


# ============================================================
# 3. Precompute wave-level data
# ============================================================

def prepare_country_data(country):

    df = pd.read_csv(f"Data/{country}.csv")

    df = df.drop_duplicates(
        subset=["hhid", "Wave"]
    ).copy()

    # CHANGED (weight fix): weights divided by the country mean, as floats.
    # Was 100 * (w - min) / (max - min) truncated to int, which zeroed 0.6-11.5%
    # of households. See pmt_weights.py.
    # CHANGED (2026-12-16): normalized by each wave's mean, not the country mean.
    df["Weight"] = normalize_weights_by_wave(df)

    wave_labels = sorted(df["Wave"].unique())

    waves = [
        df.loc[df["Wave"] == label].copy()
        for label in wave_labels
    ]

    panel_ids = df["hhid"].unique()

    return waves, panel_ids


def prepare_split_data(waves, train_ids, test_ids):
    """
    Precompute train/test subsets and matrices once per
    bootstrap, instead of repeatedly filtering each wave.
    """

    train_id_set = set(train_ids)
    test_id_set = set(test_ids)

    train_waves = []
    test_waves = []

    train_data = []
    test_data = []

    for wave in waves:

        train = wave[
            wave["hhid"].isin(train_id_set)
        ].copy()

        test = wave[
            wave["hhid"].isin(test_id_set)
        ].copy()

        train_waves.append(train)
        test_waves.append(test)

        train_data.append({
            "X": train.drop(
                columns=[outcome] + extras
            ),
            "y": np.log(train[outcome]),
            "w": train["Weight"]
        })

        test_data.append({
            "X": test.drop(
                columns=[outcome] + extras
            ),
            "y": np.log(test[outcome]),
            "w": test["Weight"]
        })

    return (
        train_waves,
        test_waves,
        train_data,
        test_data
    )


# ============================================================
# 4. Run one bootstrap
# ============================================================

def run_one_bootstrap(
    country,
    random_seed,
    waves,
    panel_ids
):

    outfolder = f"AddressingModelDecay/{country}/"
    os.makedirs(outfolder, exist_ok=True)

    output_file = os.path.join(
        outfolder, f"{random_seed}.csv"
    )

    # Added for the script version: resume after an interruption.
    if os.path.exists(output_file):
        return random_seed

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------

    train_ids, test_ids = train_test_split(
        panel_ids,
        random_state=random_seed,
        test_size=0.25
    )

    (
        train_waves,
        test_waves,
        train_data,
        test_data
    ) = prepare_split_data(
        waves, train_ids, test_ids
    )

    n_waves = len(waves)

    # --------------------------------------------------------
    # Cache cumulative training data
    # --------------------------------------------------------

    cumulative_train = []

    for t1 in range(n_waves):

        combined = pd.concat(
            train_waves[:t1 + 1],
            ignore_index=True
        )

        cumulative_train.append({
            "X": combined.drop(
                columns=[outcome] + extras
            ),
            "y": np.log(combined[outcome]),
            "w": combined["Weight"],
            "groups": combined["Wave"]
        })

    # --------------------------------------------------------
    # Cache time-series evaluation features
    #
    # The same evaluation panel may be needed by multiple
    # models and training waves within this bootstrap.
    # --------------------------------------------------------

    test_id_set = set(test_ids)

    @lru_cache(maxsize=128)
    def get_time_series_test_data(
        evaluation_wave_id,
        n_lags,
        include_differences,
        include_variances
    ):

        panel, features = build_time_series_features(
            waves,
            evaluation_wave_id,
            outcome,
            extras,
            n_lags=n_lags,
            include_differences=include_differences,
            include_variances=include_variances
        )

        panel = panel[
            panel["hhid"].isin(test_id_set)
        ]

        return (
            panel[features],
            np.log(panel[outcome]),
            panel["Weight"]
        )

    def evaluate_time_series_cached(model, evaluation_wave_id):

        if evaluation_wave_id < model.n_lags_:
            return {
                metric: np.nan
                for metric in metric_names
            }

        X, y, w = get_time_series_test_data(
            evaluation_wave_id,
            model.n_lags_,
            model.include_differences_,
            model.include_variances_
        )

        if len(X) < 2:
            return {
                metric: np.nan
                for metric in metric_names
            }

        yhat = model.predict(X)

        return evaluate_predictions(y, yhat, w)

    # --------------------------------------------------------
    # Main simulation
    # --------------------------------------------------------

    table = []

    # Limit numerical-library threading within each worker
    # to avoid oversubscription during parallel execution.
    with threadpool_limits(limits=1):

        for t1 in range(n_waves):

            wave1 = waves[t1]

            current = train_data[t1]
            combined = cumulative_train[t1]

            x_train = current["X"]
            y_train = current["y"]
            weights_train = current["w"]

            x_train_all_waves = combined["X"]
            y_train_all_waves = combined["y"]
            weights_train_all_waves = combined["w"]
            groupids = combined["groups"]

            # -----------------------------------------------
            # Vanilla LASSO
            # -----------------------------------------------

            vanilla_lasso = LassoCV()

            vanilla_lasso.fit(
                x_train,
                y_train,
                sample_weight=weights_train
            )

            # -----------------------------------------------
            # Multi-wave LASSO
            # -----------------------------------------------

            vanilla_lasso_all_waves = LassoCV()

            vanilla_lasso_all_waves.fit(
                x_train_all_waves,
                y_train_all_waves,
                sample_weight=weights_train_all_waves
            )

            # CHANGED (2026-12-16): the "Fine tuning" model was removed. It was
            # fit every bootstrap but is not in `approaches`, so it was never
            # written out.

            # -----------------------------------------------
            # GroupDRO
            # -----------------------------------------------

            beta_dro, c_dro = group_dro_cv_fit(
                x_train_all_waves,
                y_train_all_waves,
                groupids,
                weights_train_all_waves
            )

            # -----------------------------------------------
            # IRM
            # -----------------------------------------------

            beta_irm, c_irm = irm_cv_fit(
                x_train_all_waves,
                y_train_all_waves,
                groupids,
                weights_train_all_waves
            )

            # -----------------------------------------------
            # Conditional shift correction
            # -----------------------------------------------

            conditional_shift = conditional_shift_fit(
                waves,
                t1,
                train_ids,
                outcome,
                extras,
                random_seed
            )

            # -----------------------------------------------
            # Time-series models
            # -----------------------------------------------

            # CHANGED (speed): fit only the time-series variants listed in
            # `approaches`. The output CSV keeps only those columns, so the
            # other two variants (lags; lags+differences) were fit,
            # evaluated and then discarded.
            time_series_specs = {
                "Time series (lags)": dict(),
                "Time series (lags+differences)": dict(include_differences=True),
                "Time series (lags+differences+variances)": dict(
                    include_differences=True, include_variances=True),
            }

            time_series_models = {
                name: fit_time_series_model(
                    waves, t1, train_ids, outcome, extras, **spec)
                for name, spec in time_series_specs.items()
                if name in approaches
            }

            # -----------------------------------------------
            # Evaluate on each subsequent survey wave
            #
            # No redundant t2 loop: t2 == t3 throughout.
            # -----------------------------------------------

            for t3 in range(t1, n_waves):

                wave3 = waves[t3]

                evaluation = test_data[t3]

                x_test = evaluation["X"]
                y_test = evaluation["y"]
                weights_test = evaluation["w"]

                row = {
                    "Model wave": t1,
                    "Data wave": t3,
                    "Evaluation wave": t3
                }

                # -------------------------------------------
                # Importance reweighting
                #
                # Depends on both training and target waves.
                # Must be fitted separately for each pair.
                # -------------------------------------------

                reweighted, discriminator_auc = reweighted_fit(
                    wave1,
                    wave3,
                    train_ids,
                    outcome,
                    extras,
                    random_seed,
                    test_ids=test_ids
                )
                # Saved for Figure S9 (same-wave pairs are not plotted).
                row["Discriminator AUC"] = discriminator_auc

                # -------------------------------------------
                # Standard model predictions
                # -------------------------------------------

                predictions = {
                    "Vanilla LASSO":
                        vanilla_lasso.predict(x_test),

                    "Multi-wave LASSO":
                        vanilla_lasso_all_waves.predict(x_test),

                    "GroupDRO":
                        group_dro_predict(
                            beta_dro, c_dro, x_test
                        ),

                    "IRM":
                        irm_predict(
                            beta_irm, c_irm, x_test
                        ),

                    "Importance reweighting":
                        reweighted.predict(x_test),

                    "Conditional shift correction":
                        conditional_shift.predict(x_test)
                }

                # -------------------------------------------
                # Evaluate standard models
                # -------------------------------------------

                for approach, yhat in predictions.items():

                    scores = evaluate_predictions(
                        y_test,
                        yhat,
                        weights_test
                    )

                    for metric, value in scores.items():
                        row[f"{approach} | {metric}"] = value

                # -------------------------------------------
                # Evaluate time-series models
                # -------------------------------------------

                for approach, model in time_series_models.items():

                    scores = evaluate_time_series_cached(
                        model,
                        t3
                    )

                    for metric, value in scores.items():
                        row[f"{approach} | {metric}"] = value

                table.append(row)

    # --------------------------------------------------------
    # Save one CSV per bootstrap
    # --------------------------------------------------------

    cols = [
        "Model wave",
        "Data wave",
        "Evaluation wave"
    ]

    for approach in approaches:
        for metric in metric_names:
            cols.append(f"{approach} | {metric}")
    cols.append("Discriminator AUC")

    result = pd.DataFrame(table)
    result = result.reindex(columns=cols)

    result.to_csv(output_file, index=False)

    # Release cached panels after this bootstrap
    get_time_series_test_data.cache_clear()

    return random_seed


# ============================================================
# 5. Parallel simulation wrapper
# ============================================================

def run_sims(country, bootstraps, n_jobs=8):

    waves, panel_ids = prepare_country_data(country)

    print(
        f"Running {country}: "
        f"{bootstraps} bootstraps, "
        f"{len(waves)} survey waves, "
        f"{n_jobs} workers"
    )

    completed = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        verbose=10
    )(
        delayed(run_one_bootstrap)(
            country,
            random_seed,
            waves,
            panel_ids
        )
        for random_seed in range(bootstraps)
    )

    print(
        f"Completed {country}: "
        f"{len(completed)} bootstraps"
    )

    return completed



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--countries", nargs="+",
                        default=["Ethiopia", "Ghana", "Nigeria", "Peru", "Tanzania", "Uganda"])
    parser.add_argument("--bootstraps", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    for country in args.countries:
        run_sims(country=country, bootstraps=args.bootstraps, n_jobs=args.jobs)
    print("ALL DONE")
