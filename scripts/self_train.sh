#!/usr/bin/env bash
# self_train.sh <category> <source tag> <epoch> <round name> : self-training labels from a trained Stage 2
# -> log/pseudo/<c>_<round>{h}{,_joint}.pt and $RES/next_<c>_<round>.args (the next run's args).
source "$(dirname "$0")/env.sh" "$1"; c=$1; SRC=$2; EP=$3; N=${1}_$4; P=log/pseudo; cat_args $c
EX=$(run_extra $c $SRC); FR=$(arg_of "$EX" s1_rot); CK=$(run_ckpt $c $SRC $EP)
[ -n "$FR" ] && [ -f "$CK" ] || { echo "self_train: need --s1_rot in the args of $SRC and its epoch-$EP checkpoint"; exit 1; }
DUMP_OUT=$P/${N}_dump.pt python -W ignore -I scripts/s2_dump_seg.py train --resume-path $CK experiment --experiment-id s2dump \
  --model-dir log/_smoke --run-mode test equi_settings $DATA_ARGS model $MODEL_ARGS $EX > $P/${N}_dump.log 2>&1 || exit 1
export PSEUDO_FRAMES=$FR
python scripts/pseudo_self.py $c $P/${N}_dump.pt --out $P/$N.pt > $P/$N.log 2>&1 || exit 1
python scripts/pseudo_joint.py $c --seg $P/$N.pt --out $P/${N}_joint.pt > $P/${N}_joint.log 2>&1 || exit 1
L=$N
if [ "$c" = safe ] || [ "$c" = laptop_h ]; then
  python scripts/pseudo_hinge.py $c --seg $P/$N.pt --joint $P/${N}_joint.pt --out $P/${N}h.pt > $P/${N}h.log 2>&1 &&
  python scripts/pseudo_joint.py $c --seg $P/${N}h.pt --out $P/${N}h_joint.pt > $P/${N}h_joint.log 2>&1 || exit 1
  L=${N}h
fi
echo "$EX" | sed "s#--s2_pseudo_seg [^ ]*#--s2_pseudo_seg $P/$L.pt#; s#--s2_pseudo_joint [^ ]*#--s2_pseudo_joint $P/${L}_joint.pt#" > $RES/next_${c}_$4.args
echo "labels $P/$L.pt; next run args in $RES/next_${c}_$4.args"
