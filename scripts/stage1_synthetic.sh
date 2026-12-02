#!/usr/bin/env bash
# stage1_synthetic.sh <category> : Stage-1 frames, prior and pseudo labels of a synthetic category -> log/s1reg/<c>_lf.pt,
# log/s1regpre/<c>_lf/viz_cano, log/pseudo/<c>_lf{h}{,_joint}.pt. Needs log/s1pre/<c>/viz_cano (prior_s1.sh).
# CUDA_VISIBLE_DEVICES set by the caller.
source "$(dirname "$0")/env.sh" "$1"; c=$1; R=$SD
if [ "$c" = eyeglasses ]; then
  bash $R/stage1_reg.sh $c S1REG_STARTS=id,s1 S1REG_GROUP=ico S1REG_IT=3 SUF=_lf || exit 1
  bash $R/stage1_reg.sh $c S1SCRIPT=scripts/s1reg_prior.py S1REG_IN=log/s1reg/${c}_lf.pt PRIOR_OUT=log/s1regpre/${c}_lf/viz_cano SUF=_lf PRIOR_NEAR=45
  bash $R/labels_eyeglasses.sh log/s1reg/${c}_lf.pt ${c}_lf; exit $?
fi
case $c in laptop_h|safe|oven) FINE="S1REG_NP=1024 S1REG_REF=64";; *) FINE="";; esac
case $c in oven) NEAR=0;; *) NEAR=45;; esac
case $c in safe|laptop_h) LA=${c}_lf0h;; *) LA=${c}_lf0;; esac   # base labels for step 3 (safe, laptop_h: hinge-completed)
REG="S1REG_STARTS=s1 S1REG_GROUP=none S1REG_IT=3 $FINE"
bash $R/stage1_reg.sh $c $REG SUF=_lf0; [ -f log/s1reg/${c}_lf0.pt ] || exit 1
bash $R/labels.sh $c log/s1reg/${c}_lf0.pt ${c}_lf0 || exit 1
bash $R/stage1_reg.sh $c $REG S1REG_SEG=log/pseudo/$LA.pt SUF=_lf; [ -f log/s1reg/${c}_lf.pt ] || exit 1
bash $R/stage1_reg.sh $c S1SCRIPT=scripts/s1reg_prior.py S1REG_IN=log/s1reg/${c}_lf.pt PRIOR_OUT=log/s1regpre/${c}_lf/viz_cano SUF=_lf PRIOR_NEAR=$NEAR
[ -f log/s1regpre/${c}_lf/viz_cano/prior_Mb.pt ] || exit 1
bash $R/labels.sh $c log/s1reg/${c}_lf.pt ${c}_lf
