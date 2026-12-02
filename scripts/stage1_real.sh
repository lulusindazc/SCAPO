#!/usr/bin/env bash
# stage1_real.sh <category> : Stage-1 frames and prior of a real-world category -> log/s1reg/<c>_s2.pt,
# log/s1regpre/<c>_seg/viz_cano. Needs log/s1pre/<c>/viz_cano (prior_s1.sh). CUDA_VISIBLE_DEVICES set by the caller.
source "$(dirname "$0")/env.sh" "$1"; c=$1; R=$SD
G=local; [ "$c" = scissor_output ] && G=ico
bash $R/stage1_reg.sh $c S1REG_IT=3 S1REG_STARTS=id S1REG_GROUP=$G S1REG_SEG=gt SUF=_seg; [ -f log/s1reg/${c}_seg.pt ] || exit 1
bash $R/stage1_reg.sh $c S1SCRIPT=scripts/s1reg_prior.py S1REG_IN=log/s1reg/${c}_seg.pt PRIOR_OUT=log/s1regpre/${c}_seg/viz_cano SUF=_seg
F=log/s1reg/${c}_seg.pt
case $c in
  basket_output)  PLANE_MODE=box python scripts/s1_plane.py $c $F log/s1reg/${c}_seg_box.pt > log/s1reg_logs/${c}_plane.txt 2>&1 && F=log/s1reg/${c}_seg_box.pt;;
  laptop_output)  PLANE_MODE=two PLANE_FULL=1 python scripts/s1_plane.py $c $F log/s1reg/${c}_seg_plf.pt > log/s1reg_logs/${c}_plane.txt 2>&1 && F=log/s1reg/${c}_seg_plf.pt;;
  scissor_output) python scripts/s1_plane.py $c $F log/s1reg/${c}_seg_pl.pt > log/s1reg_logs/${c}_plane.txt 2>&1 && F=log/s1reg/${c}_seg_pl.pt;;
esac
cp $F log/s1reg/${c}_s2.pt
