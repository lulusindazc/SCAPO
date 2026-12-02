#!/usr/bin/env bash
# make_split.sh <MDV02 root> <OP-Align checkout> [out root, default dataset/regen_fix] : the corrected eyeglasses test split.
#   1. unfold_mesh.py: object 9 with open temples          -> <out>/MDV02/eyeglasses
#   2. regen_test.py : test split regenerated (seed 0)      -> <out>/pc/full/eyeglasses/test
#   3. the train split is the released one (symlink)       -> <out>/pc/full/eyeglasses/train
# Then run every eyeglasses step with SCAPO_LIGHT_ROOT=<out>/pc (scripts/env.sh does this: EYEGLASSES_ROOT).
cd "$(dirname "$0")/../.." || exit 1
MDV=$1; OP=$2; OUT=${3:-dataset/regen_fix}; TRAIN=${SCAPO_LIGHT_ROOT:-dataset/pc}/full/eyeglasses/train
python tools/eyeglasses_fix/unfold_mesh.py $MDV $OUT/MDV02 || exit 1
OPALIGN_ROOT=$OP python tools/eyeglasses_fix/regen_test.py $OUT/MDV02 $OUT/pc/full/eyeglasses 0 || exit 1
ln -sfn "$(cd "$TRAIN" && pwd)" $OUT/pc/full/eyeglasses/train && echo "corrected split in $OUT/pc"
