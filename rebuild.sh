#!/bin/sh
# Regenerates everything that depends on the results: per-image scores, summary, figures, README tables.
cd "$(dirname "$0")" || exit 1
PY="${PY:-.venv/bin/python}"; [ -x "$PY" ] || PY=.venv/Scripts/python.exe      # Windows venv layout
export PYTHONUTF8=1
"$PY" per_image.py > /dev/null &&
"$PY" summarize.py > results/summary.txt &&
"$PY" make_figures.py > /dev/null &&
"$PY" make_readme.py
