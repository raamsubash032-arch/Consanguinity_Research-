#!/usr/bin/env bash
# Run from this folder. Requires the four NFHS .DTA files (see README, "Data").
set -euo pipefail
python3 v3/00_inventory.py
for r in NFHS-4 NFHS-5; do
  python3 v3/01_extract.py "$r" IR
  python3 v3/01_extract.py "$r" BR
done
python3 v3/02_step0.py
python3 v3/03_build.py
python3 v3/04_stats.py
python3 v3/05_extra.py
python3 v3/09_loss_adjustment.py
mkdir -p export_v3
python3 v3/10_export.py
python3 -I manuscript_checks/sensitivity_continuous_terms_and_unknown_terminations.py "$PWD/export_v3"
python3 -I manuscript_checks/tables_2_3_characteristics_and_sample_flow.py "$PWD/export_v3"
python3 manuscript_checks/figure1_participant_flow.py
