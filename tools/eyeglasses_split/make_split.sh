#!/usr/bin/env bash
cd "$(dirname "$0")/../.." || exit 1
MDV=$1; OP=$2; OUT=${3:-dataset/eyeglasses_split}; TRAIN=${SCAPO_LIGHT_ROOT:-dataset/pc}/full/eyeglasses/train
python tools/eyeglasses_split/unfold_mesh.py $MDV $OUT/MDV02 || exit 1
OPALIGN_ROOT=$OP python tools/eyeglasses_split/regen_test.py $OUT/MDV02 $OUT/pc/full/eyeglasses 0 || exit 1
ln -sfn "$(cd "$TRAIN" && pwd)" $OUT/pc/full/eyeglasses/train && echo "corrected split in $OUT/pc"
