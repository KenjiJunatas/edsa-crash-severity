#!/usr/bin/env bash
# Runs the analysis stages in order. Stage 00 must be reviewed and the config completed first.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
for s in 01_prepare 02_validate 03_learning_curves 04_final_test 05_bootstrap 06_shap 07_dashboard_assets 08_descriptives 09_mmaras_comparison; do
  echo "=== stage ${s} ==="
  (cd src && "../${PY}" "stage_${s}.py")
done
