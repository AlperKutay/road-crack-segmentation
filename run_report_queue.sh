#!/bin/sh
# Extra experiments, kept in results/report/ and apart from the main comparison (results/runs).
#   ./run_report_queue.sh            finished runs are skipped; JOBS runs at a time (default 2)
cd "$(dirname "$0")" || exit 1
OUT=report
mkdir -p "results/$OUT/logs"
export PY="${PY:-.venv/bin/python}"; [ -x "$PY" ] || PY=.venv/Scripts/python.exe
export OUT PYTHONUTF8=1
{
  # A. does more training data help on the unseen dataset? 507 images, same number of updates as the 270-image runs
  for s in 0 1 2 3 4; do for a in unet deeplabv3plus segformer; do echo "$a none $s all 67"; done; echo "unet frangi $s all 67"; done
  #    two more seeds of the 270-image baseline (seeds 0-2 are in results/runs)
  for s in 3 4; do for a in unet deeplabv3plus segformer; do echo "$a none $s train 0"; done; echo "unet frangi $s train 0"; done
  # B. the other two hybrid inputs of the proposal
  for s in 0 1 2; do echo "unet gabor $s train 0"; echo "unet frangi+gabor $s train 0"; done
  # C. control for A: 507 images with 50 full passes (1.9 x more updates)
  for s in 0 1 2; do for a in unet deeplabv3plus segformer; do echo "$a none $s all 0"; done; echo "unet frangi $s all 0"; done
} | xargs -P "${JOBS:-2}" -L 1 sh -c '
  run="$0_$(echo "$1" | tr "+" "-")_s$2"
  if [ "$3" != train ] || [ "$4" != 0 ]; then
    if [ "$4" = 0 ]; then run="${run}_$3_pass"; else run="${run}_$3_$4"; fi
  fi
  if [ -f "results/$OUT/runs/$run.json" ]; then echo "skip $run"; exit 0; fi
  echo "$(date +%H:%M:%S) start $run"
  "$PY" train.py --arch "$0" --extra "$1" --seed "$2" --train-set "$3" --steps-per-epoch "$4" --out "$OUT" \
      --epochs 50 --save-preds > "results/$OUT/logs/$run.log" 2>&1 || echo "FAILED $run"
'
echo "$(date +%H:%M:%S) report queue done"
