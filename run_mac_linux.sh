#!/usr/bin/env bash
# Reproduction of the analyses. Run from this folder:  bash run_mac_linux.sh              (figures in Arial)
#                                                      bash run_mac_linux.sh "DejaVu Sans" (if Arial is not installed)
set -u
cd "$(dirname "$0")"
FONT="${1:-Arial}"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
"$PY" scripts/run_all.py \
  --code code \
  --workbook "data/De-identified clinical and laboratory dataset of surgically treated MRONJ patients.xlsx" \
  --reference-results reference/uploaded_results \
  --reference-internal reference/internal_results \
  --out run_output \
  --confirm-one-row-per-patient \
  --font "$FONT"
echo "exit code: $?"
