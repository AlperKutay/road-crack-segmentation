#!/bin/sh
# Runs a list of "arch extra seed" experiments one after another; finished runs are skipped.
#   ./run_queue.sh "unet none 0" "unet frangi 0" ...
cd "$(dirname "$0")" || exit 1
mkdir -p results/logs
EPOCHS="${EPOCHS:-50}"
PY="${PY:-.venv/bin/python}"; [ -x "$PY" ] || PY=.venv/Scripts/python.exe      # Windows venv layout
for spec in "$@"; do
  set -- $spec
  run="$1_$(echo "$2" | tr '+' '-')_s$3"
  # FORCE=1 trains again even if a result file exists (e.g. to redo the committed runs on another GPU)
  if [ -z "$FORCE" ] && [ -f "results/runs/$run.json" ]; then echo "skip $run"; continue; fi
  echo "$(date +%H:%M:%S) start $run"
  PYTORCH_ENABLE_MPS_FALLBACK=1 "$PY" train.py --arch "$1" --extra "$2" --seed "$3" \
      --epochs "$EPOCHS" --save-preds > "results/logs/$run.log" 2>&1 || echo "FAILED $run"
done
echo "$(date +%H:%M:%S) queue done"
