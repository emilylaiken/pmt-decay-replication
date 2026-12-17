"""
Copy the inputs the replication scripts need into PMT_Replication/inputs/.

The heavy simulation runs (server SLURM jobs and the 50-56 core notebooks) write
their aggregated results into the main PMT project folder. This script is the
hand-off step: it copies only the files the table/figure scripts actually read,
keeping the original relative paths, so that `inputs/` is a self-contained
snapshot of the results the paper is built from.

Usage:
    python collect_inputs.py                 # source = parent folder (../)
    python collect_inputs.py /path/to/PMT    # explicit source folder
"""

import fnmatch
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
DEST = HERE / 'inputs'

COUNTRIES = ['Ethiopia', 'Ghana', 'Nigeria', 'Peru', 'Tanzania', 'Uganda']
# Selective reassessment results come from the desktop re-run
# (selective_reassessment/run_pipeline.py, 100 bootstraps), not the
# older server run in TargetedReassessment/. They are copied into
# inputs/TargetedReassessment/ so the scripts' relative paths are unchanged.
SR = 'selective_reassessment/results'
TR = 'TargetedReassessment/ml_results_aggregated'

# (source folder, filename glob patterns[, destination folder]). Paths are
# relative to SOURCE and DEST; the destination defaults to the source folder.
MANIFEST = [
    # Cleaned survey panels (desktop data-cleaning notebooks)
    ('Data', [f'{c}.csv' for c in COUNTRIES]),

    # Selective reassessment pipeline (desktop re-run of
    # TargetedReassessment.ipynb sections 1-3). Lasso: all strategies
    # (Table 3 family, Figs 1, 3, S1).
    (f'{SR}/ml_results_aggregated/Prediction_PMT/Lasso', ['*.csv'],
     f'{TR}/Prediction_PMT/Lasso'),
    # Multi-wave Lasso: targeted-difference files.
    (f'{SR}/ml_results_aggregated/Prediction_PMT/Multi-wave Lasso',
     ['*_targeted_difference_*.csv'], f'{TR}/Prediction_PMT/Multi-wave Lasso'),
    # Oracle selection (Fig 3).
    (f'{SR}/ml_results_aggregated/Oracle_Consumption/Lasso',
     ['*_value_difference_*.csv', '*_targeted_difference_*.csv'],
     f'{TR}/Oracle_Consumption/Lasso'),
    # Selective-only design: registry from one full survey, then only the
    # selected households re-surveyed at each later wave (Fig 4, Table 4, Fig S3).
    (f'{SR}/selective_only_aggregated/Prediction_PMT/Lasso',
     ['*_targeted_difference_*.csv', '*_random_*.csv'],
     'TargetedReassessment/selective_only_aggregated/Prediction_PMT/Lasso'),
    (f'{SR}/selective_only_aggregated/Prediction_PMT/Multi-wave Lasso',
     ['*_targeted_difference_*.csv'],
     'TargetedReassessment/selective_only_aggregated/Prediction_PMT/Multi-wave Lasso'),
    # Accuracy of instability predictions (Fig S7).
    (f'{SR}/instability_prediction_accuracy/Prediction_PMT', ['*.csv'],
     'TargetedReassessment/instability_prediction_accuracy/Prediction_PMT'),

    # Distributionally robust models (run_robust_models.py, from
    # AddressingModelDecay.ipynb). Table 5, Table S8, Fig 2.
    *[(f'AddressingModelDecay/{c}', ['*.csv']) for c in COUNTRIES],

    # Five-model comparison (ML/run_all_local.py, incl. OLS).
    # Table S5, Fig S2: the aggregated per-country files.
    *[(f'Results/{m}', [f'{c}.csv' for c in COUNTRIES])
      for m in ['Lasso', 'OLS', 'Stepwise', 'Random_Forest', 'Gradient_Boosting']],
    # Table S6 (model decay by ML model): the per-bootstrap files.
    *[(f'Results/{m}/bootstrap_parts/{c}', ['seed_*.csv'])
      for m in ['Lasso', 'OLS', 'Stepwise', 'Random_Forest', 'Gradient_Boosting']
      for c in COUNTRIES],

    # Register decay (run_register_decay.py). Tables S10, S11.
    ('RegisterDecay/Results/Lasso', ['*.csv']),

    # External data for Table 4
    ('Real World Programs',
     ['HouseholdSize.csv', 'SPExpenditure.csv', 'RegistryCoverage.csv']),

    # Public data snapshots and survey costs for Tables S1, S2, S8 and Table 4
    # (sources and download dates: External Data/README.md).
    ('External Data', ['README.md']),
    ('External Data/WorldBank', ['*.json']),
    ('External Data/UN_HouseholdSize', ['*.xlsx']),
    ('External Data/UN_WPP2024', ['*.xlsx']),
    ('External Data/GlobalDataLab', ['*.csv']),
    ('External Data/SurveyCosts', ['*.csv']),
]


def main():
    n_files = 0
    n_bytes = 0
    missing = []
    for entry in MANIFEST:
        folder, patterns = entry[0], entry[1]
        src_dir = SOURCE / folder
        if not src_dir.exists():
            missing.append(folder)
            continue
        dst_dir = DEST / (entry[2] if len(entry) > 2 else folder)
        dst_dir.mkdir(parents=True, exist_ok=True)
        names = [p.name for p in src_dir.iterdir() if p.is_file()]
        for pattern in patterns:
            matched = fnmatch.filter(names, pattern)
            if not matched:
                missing.append(f'{folder}/{pattern}')
            for name in matched:
                src = src_dir / name
                dst = dst_dir / name
                if not dst.exists() or dst.stat().st_mtime != src.stat().st_mtime:
                    shutil.copy2(src, dst)
                n_files += 1
                n_bytes += src.stat().st_size
    print(f'Collected {n_files:,} files ({n_bytes / 1e6:,.0f} MB) into {DEST}')
    if missing:
        print('Missing:')
        for m in missing:
            print('  ', m)
        sys.exit(1)


if __name__ == '__main__':
    main()
