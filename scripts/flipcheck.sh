#!/usr/bin/env bash
# flipcheck.sh <category> <tag> <epoch> : test-time flip check, then base-part re-registration (basereg.sh)
# -> $RES/x_<c>_<tag>${SUF:-_fv}br.result. CUDA_VISIBLE_DEVICES set by the caller.
source "$(dirname "$0")/env.sh" "$1"; c=$1; TAG=$2; EP=$3; SUF=${SUF:-_fv}; cat_args $c
export FV_TRAIN_ROUNDS=${FV_TRAIN_ROUNDS:-1} FV_IT=${FV_IT:-4} FV_MARGIN=${FV_MARGIN:-0}
EX=$(run_extra $c $TAG); CK=$(run_ckpt $c $TAG $EP); P=$(arg_of "$EX" shape-prior-dir); FR=$(arg_of "$EX" s1_rot)
NEW=${FR%.pt}${SUF}_$TAG.pt; ARGS="$MODEL_ARGS $EX"
FV_OUT=$NEW python -W ignore -I scripts/s2_flipver.py train --resume-path $CK --shape-prior-dir $P experiment --experiment-id s2fv \
  --model-dir log/_smoke --run-mode test equi_settings $DATA_ARGS model $ARGS --s1_rot $FR 2>&1 | grep -E "round|saved|Error" \
  > $RES/x_${c}_${TAG}${SUF}.log
[ -f $NEW ] || { echo "flipcheck: no $NEW"; exit 1; }
SUF=${SUF}br bash "$SD/basereg.sh" $c $TAG $EP $NEW
