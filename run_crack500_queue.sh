#!/bin/sh
# Crack500 experiments (results/report/, like run_report_queue.sh).   JOBS=4 ./run_crack500_queue.sh
cd "$(dirname "$0")" || exit 1
OUT=report
mkdir -p "results/$OUT/logs"
export PY="${PY:-.venv/bin/python}"; [ -x "$PY" ] || PY=.venv/Scripts/python.exe
export OUT PYTHONUTF8=1
{
  # D. 270 DeepCrack + 237 Crack500 crops, 67 steps per epoch: the counterpart of experiment A (same size, other source)
  for s in 0 1 2 3 4; do for a in unet deeplabv3plus segformer; do echo "$a none $s c500sub 67"; done; echo "unet frangi $s c500sub 67"; done
  # E. DeepCrack + all Crack500 crops; 134 steps, so every DeepCrack image is seen as often as in the baseline
  for s in 0 1 2; do for a in unet deeplabv3plus segformer; do echo "$a none $s both 134"; done; echo "unet frangi $s both 134"; done
} | xargs -P "${JOBS:-2}" -L 1 sh -c '
  run="$0_$1_s$2_$3_$4"
  if [ -f "results/$OUT/runs/$run.json" ]; then echo "skip $run"; exit 0; fi
  echo "$(date +%H:%M:%S) start $run"
  "$PY" train.py --arch "$0" --extra "$1" --seed "$2" --train-set "$3" --steps-per-epoch "$4" --out "$OUT" \
      --epochs 50 --save-preds > "results/$OUT/logs/$run.log" 2>&1 || echo "FAILED $run"
'
echo "$(date +%H:%M:%S) crack500 queue done"
