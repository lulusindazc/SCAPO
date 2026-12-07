#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" "$1"; c=$1; TAG=$2; shift 2; EXTRA="$*"; E=${EPOCHS:-200}; cat_args $c
ID=${c}_x_$TAG; OUT=$RES/x_${c}_$TAG.result; P=$(arg_of "$EXTRA" shape-prior-dir)
ARGS="$MODEL_ARGS $EXTRA"
echo "== $ID  extra: $EXTRA  epochs: $E" > $OUT
python train_stage2.py train -e $E --resume-path $(s1_ckpt $c) --shape-prior-dir $P \
  experiment --experiment-id $ID --run-mode train equi_settings $DATA_ARGS model $ARGS > log/${ID}_train.log 2>&1 < /dev/null &
TP=$!
wait $TP; rc=$?; CK=$(run_ckpt $c $TAG $E)
[ -f "$CK" ] || { echo "--- final epoch $E: checkpoint missing (train exit=$rc)" >> $OUT; exit 1; }
{ echo "--- final epoch $E (train exit=$rc, $(date '+%F %T'))"
  python train_stage2.py train --resume-path $CK --shape-prior-dir $P experiment --experiment-id $ID --run-mode test \
    equi_settings $DATA_ARGS model $ARGS 2>&1 | grep -a "mean_seg" | sed 's/-mean_time.*//'; } >> $OUT
