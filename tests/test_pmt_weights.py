"""
Checks that pmt_weights reproduces the old evaluation (expand each household
into `weight` copies, then compute unweighted metrics) when the weights are
integers. Run from the PMT folder: python tests/test_pmt_weights.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pmt_weights import (normalize_weights, weighted_percentile, weighted_r2,  # noqa: E402
                         weighted_spearman, weighted_targeting_rates)


def ee_rate(eligible, chosen):
    return np.sum(np.logical_and(eligible, 1 - np.array(chosen))) / np.sum(eligible)


def ie_rate(eligible, chosen):
    return np.sum(np.logical_and(1 - np.array(eligible), chosen)) / np.sum(1 - np.array(eligible))


def old_metrics(y, yhat, w, threshold, subset_pred=None):
    """The old code path: expand rows by integer weight."""
    r = pd.DataFrame({'y': y, 'yhat': yhat, 'w': w})
    r = pd.DataFrame(r.values.repeat(r['w'].astype(int), axis=0), columns=r.columns)
    yc = np.percentile(r['y'], threshold)
    if subset_pred is None:
        pc = np.percentile(r['yhat'], threshold)
    else:
        pc = np.percentile(r['yhat'].loc[r['yhat'] < subset_pred], threshold)
    e = (r['y'] < yc).astype(int)
    c = (r['yhat'] < pc).astype(int)
    return dict(r2=r2_score(r['y'], r['yhat']), sp=spearmanr(r['y'], r['yhat'])[0],
                recall=recall_score(e, c), eer=ee_rate(e, c), ier=ie_rate(e, c),
                yc=yc, pc=pc)


def new_metrics(y, yhat, w, threshold, subset_pred=None):
    yc = weighted_percentile(y, w, threshold)
    if subset_pred is None:
        pc = weighted_percentile(yhat, w, threshold)
    else:
        keep = yhat < subset_pred
        pc = weighted_percentile(yhat[keep], w[keep], threshold)
    recall, eer, ier = weighted_targeting_rates(y < yc, yhat < pc, w)
    pos = w > 0
    return dict(r2=weighted_r2(y, yhat, w), sp=weighted_spearman(y, yhat, w),
                recall=recall if pos.any() else np.nan, eer=eer, ier=ier, yc=yc, pc=pc)


def main():
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(300):
        n = int(rng.integers(20, 400))
        # rounded values create ties, as in real consumption/prediction data
        y = np.round(rng.normal(size=n), int(rng.integers(1, 4)))
        yhat = np.round(y + rng.normal(scale=0.7, size=n), int(rng.integers(1, 4)))
        w = rng.integers(0, 101, size=n)          # old weights: integers 0-100
        subset = None
        if trial % 3 == 0:                       # register pipeline: new households
            yhat[rng.random(n) < 0.1] = 999       # pushed out of the selection
            subset = 999
        for threshold in range(10, 100, 10):
            old = old_metrics(y, yhat, w, threshold, subset)
            new = new_metrics(y, yhat, w.astype(float), threshold, subset)
            for k in old:
                d = abs(old[k] - new[k])
                worst = max(worst, d)
                assert d < 1e-9, (trial, threshold, k, old[k], new[k])
    print(f'Expanded vs direct metrics: max abs difference {worst:.2e} over 300 trials x 9 quotas')

    # Utility: mean over expanded rows == weighted average
    c = rng.lognormal(size=50)
    w = rng.integers(0, 50, size=50)
    old = np.mean(np.repeat(c ** -2 / -2, w))
    new = np.average(c ** -2 / -2, weights=w.astype(float))
    assert abs(old - new) < 1e-12
    print('Utility (weighted mean): identical')

    w = normalize_weights([1.0, 2.0, 3.0, 6.0])
    assert np.allclose(w, [1 / 3, 2 / 3, 1, 2]) and np.isclose(w.mean(), 1)
    print('normalize_weights: keeps ratios, mean 1')
    print('All checks passed.')


if __name__ == '__main__':
    main()
