#!/usr/bin/env bash
# Tables 2-4 and 6-12 and Figs. 1-4 of the paper from results/ (and data/ for the dataset figures), training environment.
source "$(dirname "$0")/common.sh"
set -e
if [ -d data ]; then                      # the dataset figures need the datasets; the tables below need only results/
  $PY analysis/make_fig_dataset.py        # Fig. 1, Fig. 2, results/dataset_summary.json
  $PY analysis/make_fig_action_latent.py  # Fig. 3
fi
$PY analysis/make_table_bc.py             # Table 2, Table 10
$PY analysis/make_table_factorial.py      # Tables 3, 6, 11, 12
$PY analysis/make_table_compare.py        # Table 4
$PY analysis/make_table_eta.py            # Table 7, Appendix D
$PY analysis/make_table_repro.py          # Table 9, Appendix F
$PY -m omiga_rev.diagnostics.analyze      # Table 8
$PY analysis/make_fig_spread.py           # Fig. 4
