#!/bin/bash

countries=(Nigeria Ethiopia Tanzania Uganda Ghana Peru)
models=(Stepwise Lasso OLS Random_Forest Gradient_Boosting)

for country in "${countries[@]}"; do
  for model in "${models[@]}"; do
    echo "Submitting ${country} ${model}"
    sbatch --export=ALL,COUNTRY="${country}",MODEL_NAME="${model}" run_ml_bootstrap_array_by_model.sh
  done
done
