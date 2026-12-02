#!/usr/bin/env bash
# train_s1.sh <category> : Stage 1 from scratch for S1_EPOCHS (200) epochs; the final checkpoint -> log/stage1/<c>/<c>_stage1.pth.
# CUDA_VISIBLE_DEVICES set by the caller.
source "$(dirname "$0")/env.sh" "$1"; c=$1; E=${S1_EPOCHS:-200}; cat_args $c; ID=${c}_s1
python train_stage1.py train -e $E experiment --experiment-id $ID --run-mode train equi_settings $DATA_ARGS model $MODEL_ARGS \
  > log/${ID}_train.log 2>&1 < /dev/null
CK=$(ls log/$ID/model_*/ckpt/${ID}_net_Epoch$E.pth 2>/dev/null | tail -1)
[ -f "$CK" ] || { echo "train_s1: no epoch-$E checkpoint for $c (see log/${ID}_train.log)"; exit 1; }
mkdir -p "$(dirname "$(s1_ckpt $c)")" && cp "$CK" "$(s1_ckpt $c)"
