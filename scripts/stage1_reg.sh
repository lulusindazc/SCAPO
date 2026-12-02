#!/usr/bin/env bash
# stage1_reg.sh <category> [ENV=value ...] : scripts/s1_reg.py (or S1SCRIPT=scripts/s1reg_prior.py) with the given settings
# -> log/s1reg/<c><SUF>.pt (frames) or PRIOR_OUT (prior). CUDA_VISIBLE_DEVICES set by the caller.
source "$(dirname "$0")/env.sh" "$1"; c=$1; shift; for kv in "$@"; do export "$kv"; done; cat_args $c
export S1REG_OUT=${S1REG_OUT:-log/s1reg/${c}${SUF}.pt}; mkdir -p log/s1reg
{ echo "== $c $* $(date '+%F %T')"
  python -W ignore -I ${S1SCRIPT:-scripts/s1_reg.py} train --resume-path $(s1_ckpt $c) experiment --experiment-id s1reg \
    --model-dir log/_smoke --run-mode test equi_settings $DATA_ARGS model $MODEL_ARGS < /dev/null 2>&1 | grep -vE "Warning|warn|^\s*$" | tail -40
  echo "-- end $c $(date '+%F %T')"; } >> log/s1reg_logs/${c}${SUF}_$(basename ${S1SCRIPT:-s1_reg.py} .py).txt
