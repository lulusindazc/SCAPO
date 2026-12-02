#!/usr/bin/env bash
# prior_s1.sh <category> : shape prior of the Stage-1 model -> log/s1pre/<c>/viz_cano. CUDA_VISIBLE_DEVICES set by the caller.
source "$(dirname "$0")/env.sh" "$1"; c=$1; cat_args $c
python train_stage1.py train --resume-path $(s1_ckpt $c) --shape-prior-dir log/s1pre/$c experiment --experiment-id ${c}_s1pre \
  --run-mode test equi_settings $DATA_ARGS model $MODEL_ARGS --save_vis 1
