#!/usr/bin/env bash
# basereg.sh <category> <tag> <epoch> [<frames .pt>] : test-time base-part re-registration and evaluation
# -> $RES/x_<c>_<tag>${SUF:-_br}.result. CUDA_VISIBLE_DEVICES set by the caller.
source "$(dirname "$0")/env.sh" "$1"; c=$1; TAG=$2; EP=$3; SUF=${SUF:-_br}; cat_args $c
EX=$(run_extra $c $TAG); CK=$(run_ckpt $c $TAG $EP); P=$(arg_of "$EX" shape-prior-dir); FR=${4:-$(arg_of "$EX" s1_rot)}
NEW=${FR%.pt}${SUF}_$TAG.pt; ARGS="$MODEL_ARGS $EX"; ID=${c}_x_${TAG}$SUF
{ echo "== ${c}_x_$TAG epoch $EP ckpt $CK frames $FR -> $NEW ($(date '+%F %T'))"
  BR_OUT=$NEW python -W ignore -I scripts/s2_basereg.py train --resume-path $CK --shape-prior-dir $P experiment \
    --experiment-id s2br --model-dir log/_smoke --run-mode test equi_settings $DATA_ARGS model $ARGS --s1_rot $FR 2>&1 | grep -E "refined|saved|Error"
  echo "--- epoch $EP with refined frames"
  python train_stage2.py train --resume-path $CK --shape-prior-dir $P experiment --experiment-id $ID --run-mode test \
    equi_settings $DATA_ARGS model $ARGS --s1_rot $NEW 2>&1 | grep -a "mean_seg" | sed 's/-mean_time.*//'; } > $RES/x_${c}_${TAG}$SUF.result
