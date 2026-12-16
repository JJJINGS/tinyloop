#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p outputs

PYTHON_BIN="/home/ma-user/modelarts/user-job-dir/yzh/envs/deq/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

echo "============================================================"
echo "Starting Tiny Loop Controlled Experiments on npu:1"
echo "Time: $(date)"
echo "Python: $PYTHON_BIN"
echo "============================================================"

"$PYTHON_BIN" -u run_experiments.py \
  --device npu:1 \
  --epochs 15 \
  --batch-size 512 \
  --chan 32 \
  --inner-chan 64 \
  --k-steps 5 \
  --deq-tol 1e-2 \
  --deq-max-iter 25 \
  --lr 1.5e-3 \
  --weight-decay 1e-3 \
  2>&1 | tee outputs/train.log

"$PYTHON_BIN" -u plot_results.py --results outputs/results.json 2>&1 | tee -a outputs/train.log

echo "============================================================"
echo "ALL DONE! Figures saved under $(pwd)/outputs/"
echo "Time: $(date)"
echo "============================================================"
