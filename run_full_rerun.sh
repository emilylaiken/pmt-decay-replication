#!/bin/bash
# Full rerun of every simulation behind the paper (all but Table 1, which is a
# literature table), then every table and figure.
#
#   1. Selective reassessment pipeline (Tables 3, 4, S3, S4, S6; Figures 1, 3, 4,
#      S1, S3, S6-S8). Benefits $5-2,005 in $5 steps, then to $5,000 in $50 steps.
#   2. Distributionally robust models (Table 5, Table S7, Figure 2).
#   3. Five-model comparison incl. OLS (Table S5, Figure S2), then aggregation.
#   4. Register decay (Tables S9, S10): run_register_decay.py, if present.
#   5. PMT_Replication: collect inputs, run every table/figure script, render PDFs.
#
# Run from the PMT folder:  nohup caffeinate -i nice -n 10 bash run_full_rerun.sh &
# Each stage skips outputs that already exist, so rerunning resumes after a crash.
set -euo pipefail
cd "$(dirname "$0")"
PMT="$PWD"
LOG="$PMT/logs/full_rerun"
mkdir -p "$LOG"
JOBS=7

stage() {  # stage <name> <command...>
    local name=$1; shift
    echo "[$(date '+%a %H:%M')] START $name" | tee -a "$LOG/progress.log"
    if "$@" > "$LOG/$name.log" 2>&1; then
        echo "[$(date '+%a %H:%M')] DONE  $name" | tee -a "$LOG/progress.log"
    else
        echo "[$(date '+%a %H:%M')] FAILED $name (see $LOG/$name.log)" | tee -a "$LOG/progress.log"
        exit 1
    fi
}

stage 1_selective_reassessment bash -c "cd '$PMT/selective_reassessment' && python3 run_pipeline.py --out results --jobs $JOBS"
stage 2_robust_models python3 run_robust_models.py --jobs $JOBS
stage 3a_five_models python3 ML/run_all_local.py --jobs $JOBS
stage 3b_five_models_aggregate python3 ML/aggregate_ml_bootstraps.py
# Stage 4 reads household growth rates from Table S9 (public data only).
stage 4a_household_growth bash -c "cd '$PMT/PMT_Replication' && (python3 collect_inputs.py > /dev/null || true) && python3 run_all.py table_s9"
if [ -f run_register_decay.py ]; then
    stage 4_register_decay python3 run_register_decay.py --jobs $JOBS
else
    echo "[$(date '+%a %H:%M')] SKIP  4_register_decay (run_register_decay.py not written yet)" | tee -a "$LOG/progress.log"
fi
stage 5a_collect_inputs bash -c "cd '$PMT/PMT_Replication' && python3 collect_inputs.py"
stage 5b_tables_figures bash -c "cd '$PMT/PMT_Replication' && PATH=/Library/TeX/texbin:\$PATH python3 run_all.py"
echo "[$(date '+%a %H:%M')] ALL DONE" | tee -a "$LOG/progress.log"
