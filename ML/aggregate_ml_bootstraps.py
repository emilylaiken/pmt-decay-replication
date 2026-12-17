"""
Aggregate per-bootstrap CSV files created by run_ml_one_bootstrap.py.

For each country/model, reads:
    Results/<model_name>/bootstrap_parts/<country>/seed_*.csv

Writes final file matching the original mean/std style:
    Results/<model_name>/<country>.csv
"""

import argparse
import glob
import os

import pandas as pd

COUNTRIES = ['Nigeria', 'Ethiopia', 'Tanzania', 'Uganda', 'Ghana', 'Peru']
MODEL_NAMES = ['Stepwise', 'Lasso', 'OLS', 'Random_Forest', 'Gradient_Boosting']
ID_COLS = ['Model year', 'Data year', 'Evaluation year', 'Model time gap', 'Data time gap']


def aggregate_one(country, model_name, results_dir='Results', expected_bootstraps=100):
    indir = os.path.join(results_dir, model_name, 'bootstrap_parts', country)
    files = sorted(glob.glob(os.path.join(indir, 'seed_*.csv')))

    if len(files) == 0:
        raise FileNotFoundError(f'No bootstrap files found in {indir}')

    if len(files) != expected_bootstraps:
        print(f'Warning: expected {expected_bootstraps} files for {country}/{model_name}, found {len(files)}')

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    value_cols = [c for c in df.columns if c not in ID_COLS + ['bootstrap_seed']]
    grouped = df.groupby(ID_COLS, as_index=False)[value_cols]

    mean_df = grouped.mean()
    std_df = grouped.std()

    out = mean_df[ID_COLS].copy()

    # Preserve the column style/order of the original function.
    base_metrics = ['R2', 'Spearman']
    threshold_metrics = []
    for metric in ['Recall', 'EER/TER', 'IER']:
        threshold_metrics.extend([f'{metric}({t})' for t in range(10, 100, 10)])

    ordered_value_cols = []
    ordered_value_cols.extend([c for c in base_metrics if c in value_cols])
    ordered_value_cols.extend([c for c in threshold_metrics if c in value_cols])
    ordered_value_cols.extend([c for c in value_cols if c.startswith('Utility(')])
    ordered_value_cols.extend([c for c in value_cols if c not in ordered_value_cols])

    for col in ordered_value_cols:
        out[f'{col} mean'] = mean_df[col]
        out[f'{col} std'] = std_df[col]

    outdir = os.path.join(results_dir, model_name)
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f'{country}.csv')
    out.to_csv(outfile, index=False)
    print(f'Wrote {outfile}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--country', type=str, default=None)
    parser.add_argument('--model-name', type=str, default=None)
    parser.add_argument('--results-dir', type=str, default='Results')
    parser.add_argument('--expected-bootstraps', type=int, default=100)
    args = parser.parse_args()

    countries = [args.country] if args.country else COUNTRIES
    models = [args.model_name] if args.model_name else MODEL_NAMES

    for model_name in models:
        for country in countries:
            aggregate_one(
                country=country,
                model_name=model_name,
                results_dir=args.results_dir,
                expected_bootstraps=args.expected_bootstraps,
            )


if __name__ == '__main__':
    main()
