#!/usr/bin/env bash
set -euo pipefail

MLFLOW_HOST="${MLFLOW_HOST:-0.0.0.0}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"
BACKEND_STORE_URI="${BACKEND_STORE_URI:-sqlite:///mlflow.db}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$(pwd)/mlruns}"

mkdir -p "${ARTIFACT_ROOT}"

echo "Starting MLflow Tracking Server"
echo "backend-store-uri=${BACKEND_STORE_URI}"
echo "default-artifact-root=${ARTIFACT_ROOT}"

mlflow server \
  --backend-store-uri "${BACKEND_STORE_URI}" \
  --default-artifact-root "${ARTIFACT_ROOT}" \
  --host "${MLFLOW_HOST}" \
  --port "${MLFLOW_PORT}"
