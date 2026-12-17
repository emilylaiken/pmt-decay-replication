#!/bin/bash
#SBATCH --job-name=ml_bootstrap
#SBATCH --array=0-99
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/ml_%x_%A_%a.out
#SBATCH --error=logs/ml_%x_%A_%a.err

mkdir -p logs

# Usage:
# sbatch --export=ALL,COUNTRY=Nigeria,MODEL_NAME=Stepwise run_ml_bootstrap_array_by_model.sh

if [ -z "${COUNTRY}" ] || [ -z "${MODEL_NAME}" ]; then
  echo "ERROR: submit with --export=ALL,COUNTRY=<country>,MODEL_NAME=<model>"
  exit 1
fi

module load python

python run_ml_one_bootstrap.py \
  --country "${COUNTRY}" \
  --model-name "${MODEL_NAME}" \
  --random-seed "${SLURM_ARRAY_TASK_ID}" \
  --n-folds 2
