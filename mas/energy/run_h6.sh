#!/bin/bash

cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
OUT=artifacts_energy; mkdir -p $OUT/logs
N=128
declare -A F=(
 [qwen35_4b]="--thinking off --budget_tokens 995"
 [qwen35_9b]="--thinking off --budget_tokens 2939"
 [qwen25_7b]="--budget_tokens 522"
 [llada_8b]=""
 [dream_7b_t02]="")
lane() { local g=$1; shift
  for m in "$@"; do for p in energy count; do
    ../.venv/bin/python energy/h6_probe.py --model $m --gpu $g --pass $p --out $OUT -- \
      --subset gsm8k_heldout_819 --n $N ${F[$m]} > $OUT/logs/$m.$p.log 2>&1
    echo "$(date +%H:%M) $m $p gpu$g rc=$?" >> $OUT/logs/lanes.log
  done; done; }
lane 3 dream_7b_t02 &
lane 4 qwen25_7b qwen35_4b llada_8b qwen35_9b &
wait
echo "$(date +%H:%M) ALL DONE" >> $OUT/logs/lanes.log
