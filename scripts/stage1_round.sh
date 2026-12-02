#!/usr/bin/env bash
# stage1_round.sh <category> <labels .pt> <round j >= 1> : Stage-1 frames, prior and pseudo labels of round j
# -> log/s1reg/<c>_lr<j>.pt (+ .conv), log/s1regpre/<c>_lr<j>/viz_cano, log/pseudo/<c>_lr<j>{h}{,_joint}.pt.
# CUDA_VISIBLE_DEVICES set by the caller.
source "$(dirname "$0")/env.sh" "$1"; c=$1; LB=$2; j=$3; R=$SD; F=lr$j; F0=lr$((j-1)); [ $j = 1 ] && F0=lf
case $c in laptop_h|safe|oven) FINE="S1REG_NP=1024 S1REG_REF=64";; *) FINE="";; esac
case $c in oven) NEAR=0;; *) NEAR=45;; esac
[ -f log/s1reg/${c}_$F.pt ] || bash $R/stage1_reg.sh $c S1REG_STARTS=s1 S1REG_GROUP=none S1REG_IT=3 $FINE S1REG_SEG=$LB SUF=_$F
[ -f log/s1reg/${c}_$F.pt ] || exit 1
python scripts/s1_conv.py log/s1reg/${c}_$F0.pt log/s1reg/${c}_$F.pt | tee log/s1reg/${c}_$F.conv || exit 1
bash $R/stage1_reg.sh $c S1SCRIPT=scripts/s1reg_prior.py S1REG_IN=log/s1reg/${c}_$F.pt PRIOR_OUT=log/s1regpre/${c}_$F/viz_cano SUF=_$F PRIOR_NEAR=$NEAR
[ -f log/s1regpre/${c}_$F/viz_cano/prior_Mb.pt ] || exit 1
bash $R/labels.sh $c log/s1reg/${c}_$F.pt ${c}_$F
