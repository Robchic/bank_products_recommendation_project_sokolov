#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

python -m bank_product_recommender.train \
  --data-path data/train_ver2.csv.zip \
  --output-model models/bank_product_recommender.joblib \
  --negative-ratio 8 \
  --max-negatives 250000 \
  --n-jobs 2
