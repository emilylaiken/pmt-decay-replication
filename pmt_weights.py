"""
Survey weights and weighted evaluation metrics shared by every pipeline
(ML/run_ml_one_bootstrap.py, selective_reassessment/run_pipeline.py,
run_robust_models.py, run_register_decay.py).

Weights. Earlier runs rescaled each country's weights to integers 0-100 with
100 * (w - min) / (max - min). That set every household below 1% of the weight
range to zero (0.6-11.5% of households, depending on the country), distorted
the ratios between weights and kept only 43-75 distinct values.
normalize_weights() instead divides by the country mean: ratios are kept, no
household drops out, and weights are floats with mean 1.

Metrics. Evaluation used to expand each test household into `weight` copies
and compute unweighted metrics (np.percentile, scipy.stats.spearmanr, ...).
That needs integer weights, and numpy.repeat silently truncated fractional
ones. The functions below give the same results as the expanded data when the
weights are integers (checked by tests/test_pmt_weights.py), and work directly
with float weights.
"""

import numpy as np
from sklearn.metrics import r2_score


def normalize_weights(weights):
    """Survey weights divided by their mean (within the data passed in)."""
    w = np.asarray(weights, dtype=float)
    mean = np.nanmean(w)
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError('Survey weights must have a positive mean.')
    return w / mean


def normalize_weights_by_wave(df, weight_col='Weight', wave_col='Wave'):
    """
    Survey weights divided by the mean weight of their own wave (2026-12-16).
    Every wave then has mean weight 1, so in a balanced panel each wave carries
    the same total weight when waves are pooled (mean survey weights differ up
    to 5x between waves, e.g. Tanzania 2014/2019). Ratios within a wave are kept
    and no household gets weight 0.
    """
    w = df[weight_col].astype(float)
    means = w.groupby(df[wave_col]).transform('mean')
    if not (np.isfinite(means) & (means > 0)).all():
        raise ValueError('Survey weights must have a positive mean in every wave.')
    return (w / means).to_numpy()


def _clean(*arrays, weights):
    """Drop rows with non-finite values or non-positive weight."""
    weights = np.asarray(weights, dtype=float)
    arrays = [np.asarray(a, dtype=float) for a in arrays]
    valid = np.isfinite(weights) & (weights > 0)
    for a in arrays:
        valid &= np.isfinite(a)
    return [a[valid] for a in arrays], weights[valid]


def weighted_percentile(values, weights, percentile):
    """
    Percentile with NumPy's default linear interpolation, treating weights as
    frequencies: with integer weights, equal to
    np.percentile(np.repeat(values, weights), percentile).
    """
    (values,), weights = _clean(values, weights=weights)
    if len(values) == 0:
        return np.nan
    order = np.argsort(values, kind='stable')
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    n = cumulative[-1]
    position = (n - 1) * percentile / 100
    lower, upper = np.floor(position), np.ceil(position)
    last = len(values) - 1
    lower_idx = min(np.searchsorted(cumulative, lower, side='right'), last)
    upper_idx = min(np.searchsorted(cumulative, upper, side='right'), last)
    fraction = position - lower
    return values[lower_idx] + fraction * (values[upper_idx] - values[lower_idx])


def weighted_average_ranks(values, weights):
    """
    Average ranks (ties share the mean rank), treating weights as
    frequencies. With integer weights these are the ranks scipy.stats.spearmanr
    assigns to the expanded data.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    unique_values, inverse = np.unique(values, return_inverse=True)
    group_weights = np.bincount(inverse, weights=weights, minlength=len(unique_values))
    cumulative = np.cumsum(group_weights)
    starts = cumulative - group_weights + 1
    return ((starts + cumulative) / 2)[inverse]


def weighted_spearman(y_true, y_pred, weights):
    """Spearman correlation, equal to spearmanr on the expanded data for integer weights."""
    (y_true, y_pred), weights = _clean(y_true, y_pred, weights=weights)
    if weights.sum() <= 0 or len(weights) < 2:
        return np.nan
    r_true = weighted_average_ranks(y_true, weights)
    r_pred = weighted_average_ranks(y_pred, weights)
    c_true = r_true - np.average(r_true, weights=weights)
    c_pred = r_pred - np.average(r_pred, weights=weights)
    var_true = np.sum(weights * c_true ** 2)
    var_pred = np.sum(weights * c_pred ** 2)
    if var_true <= 0 or var_pred <= 0:
        return np.nan
    return np.sum(weights * c_true * c_pred) / np.sqrt(var_true * var_pred)


def weighted_r2(y_true, y_pred, weights):
    """R2, equal to r2_score on the expanded data for integer weights."""
    (y_true, y_pred), weights = _clean(y_true, y_pred, weights=weights)
    return r2_score(y_true, y_pred, sample_weight=weights)


def weighted_targeting_rates(eligible, chosen, weights):
    """
    Weighted recall, exclusion error rate (EER/TER) and inclusion error rate
    for boolean eligibility and selection, as weight shares.
    """
    eligible = np.asarray(eligible, dtype=bool)
    chosen = np.asarray(chosen, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    eligible_weight = weights[eligible].sum()
    ineligible_weight = weights[~eligible].sum()
    recall = weights[eligible & chosen].sum() / eligible_weight if eligible_weight > 0 else np.nan
    eer = weights[eligible & ~chosen].sum() / eligible_weight if eligible_weight > 0 else np.nan
    ier = weights[~eligible & chosen].sum() / ineligible_weight if ineligible_weight > 0 else np.nan
    return recall, eer, ier
