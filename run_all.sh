#!/usr/bin/env bash
# Full pipeline. Expects the OULAD CSV files in ./oulad_raw (see README). ~2 h on 2 CPU cores.
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
python -I scripts/audit_oulad.py      oulad_raw audit
python -I scripts/audit_riskset.py    oulad_raw audit/audit_riskset_lt.json
python -I scripts/audit_duplicates.py oulad_raw
python -I scripts/features.py         oulad_raw features
python -I scripts/test_leakage.py     oulad_raw features
for m in lr hgb rf; do
  python -I scripts/run_experiments.py features results --models $m --stage main
  python -I scripts/run_experiments.py features results --models $m --stage aux
  python -I scripts/run_experiments.py features results --models $m --stage main --protocols lomo --transform rank
done
python -I scripts/analyse.py          results
python -I scripts/em_bcts.py          features results --models lr,hgb,rf
python -I scripts/figures.py          results paper/figs
python -I scripts/paper_numbers.py    results paper/paper_numbers.json
python -I scripts/label_shift_bound.py results
python -I scripts/verify_numbers.py   oulad_raw results paper/paper_numbers.json
