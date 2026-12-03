#!/usr/bin/env bash
# Regenerate every number and figure of VP0015 from the raw data.
# Requirements: Python 3 (numpy, pandas, scipy, statsmodels, matplotlib), FreeFEM >= 4.15 on PATH.
# The FreeFEM runs take a few hours on a 16-core laptop; they are cached in $HOME/papers_runs/vp0015.
set -euo pipefail
PY=${PY:-python3}
cd "$(dirname "$0")"
$PY parse_raw.py          # raw files -> per-file / per-loop tables
$PY analyze_stats.py      # pad-level statistics, compliance regression, mediation
$PY pristine_iv.py        # pre-forming I-V medians and field-enhancement slopes
$PY robustness.py         # trimmed and Huber versions of the mediation
$PY sim_driver.py         # Ea calibration, predictions, decomposition, sensitivity (FreeFEM)
$PY sim_refit_rs.py       # spot-radius sensitivity with re-fitted Ea
$PY sim_conduction_sens.py
$PY make_fig1_schematic.py; $PY make_fig_stats.py; $PY make_fig_mediation.py; $PY make_fig_model.py
$PY make_numbers.py       # -> manuscript/numbers.tex
