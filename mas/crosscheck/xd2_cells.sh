#!/usr/bin/env bash
# xd2_cells.sh <gpu> <preset> <chips> <age...> : Table 17 screening cells (layer XD)
set -u
GPU=$1; P=$2; N=$3; shift 3
MAS="$(cd "$(dirname "$0")/.." && pwd)"
cd "$MAS"
SEEDS=$(seq 0 $((N-1)) | tr '\n' ' ')
for AGE in "$@"; do
  CUDA_VISIBLE_DEVICES=$GPU MAS_MEM_CAP_GIB=16 ../.venv/bin/python run_mas.py --models phi3_mini_b25 \
    --presets $P --seeds $SEEDS --task battery --subset battery_arc_c --layer XD --age $AGE
done
