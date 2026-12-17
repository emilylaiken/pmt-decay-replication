#!/bin/bash
#SBATCH --job-name=ml_aggregate
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/aggregate_%j.out
#SBATCH --error=logs/aggregate_%j.err

mkdir -p logs
module load python

python aggregate_ml_bootstraps.py --expected-bootstraps 100
