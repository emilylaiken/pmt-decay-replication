"""
Run the five-model comparison (Table S5, Figure S2) on one machine instead of
Slurm: every (country, model, bootstrap seed) cell of run_ml_one_bootstrap.py,
in parallel, slowest models first. A cell whose output file already exists is
skipped, so an interrupted run can resume. Aggregate afterwards with
aggregate_ml_bootstraps.py.

Usage (from the PMT folder):
    python ML/run_all_local.py [--models ...] [--countries ...] [--seeds 100] [--jobs 7]
"""
import argparse
import os
import sys
import time

from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_ml_one_bootstrap import COUNTRIES, MODEL_NAMES, run_ml_one_bootstrap  # noqa: E402

# Rough cost order, slowest first, so long tasks don't straggle at the end.
ORDER = ['Gradient_Boosting', 'Random_Forest', 'Stepwise', 'Lasso', 'OLS']


def run_cell(country, model, seed, results_dir):
    out = os.path.join(results_dir, model, 'bootstrap_parts', country, f'seed_{seed}.csv')
    if os.path.exists(out):
        return 'skipped'
    t = time.time()
    run_ml_one_bootstrap(country=country, model_name=model, random_seed=seed,
                         n_folds=2, data_dir='Data', results_dir=results_dir)
    return f'{country} {model} {seed}: {time.time() - t:.0f}s'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='*', default=MODEL_NAMES)
    p.add_argument('--countries', nargs='*', default=COUNTRIES)
    p.add_argument('--seeds', type=int, default=100)
    p.add_argument('--jobs', type=int, default=7)
    p.add_argument('--results-dir', default='Results')
    args = p.parse_args()

    models = sorted(args.models, key=lambda m: ORDER.index(m) if m in ORDER else len(ORDER))
    tasks = [(c, m, s) for m in models for c in args.countries for s in range(args.seeds)]
    print(f'{len(tasks)} tasks, {args.jobs} workers', flush=True)
    Parallel(n_jobs=args.jobs, backend='loky', verbose=5)(
        delayed(run_cell)(c, m, s, args.results_dir) for c, m, s in tasks)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
