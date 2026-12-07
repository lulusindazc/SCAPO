#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" "$1"; c=$1; R=$SD
case $c in
  basket_output) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_sup_seg 1 --s2_sup_joint 1 --s2_pj_w 10 --s2_pj_axang 1 --s2_pj_axw 10 --s2_segnet_xyz 1 --s2_ps_end 40 --s2_segnet_enc dgcnn";;
  drawer_output) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_sup_seg 1 --s2_sup_joint 1 --s2_pj_w 10 --s2_pj_axang 1 --s2_pj_axw 10 --s2_segnet_xyz 1 --s2_ps_end 40";;
  laptop_output) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_sup_seg 1 --s2_sup_joint 1 --s2_pj_w 10 --s2_pj_axang 1 --s2_pj_axw 10 --s2_segnet_xyz 1 --s2_ps_end 40 --s2_segnet_enc dgcnn";;
  scissor_output) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_sup_seg 1 --s2_sup_joint 1 --s2_pj_w 10 --s2_pj_axang 1 --s2_pj_axw 10 --s2_segnet_xyz 1 --s2_ps_end 40 --s2_segnet_enc dgcnn --s2_segnet_xyz_raug 10";;
  suitcase_output) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_sup_seg 1 --s2_sup_joint 1 --s2_pj_w 10 --s2_pj_axang 1 --s2_pj_axw 10 --s2_segnet_xyz 1 --s2_ps_end 40";;
  *) echo "unknown real-world category $c"; exit 1;;
esac
A="$A --s2_segnet_feat 0 --s2_segnet_xyz_raug 30"; case "$A" in *"--s2_segnet_enc dgcnn"*) ;; *) A="$A --s2_segnet_enc dgcnn";; esac
case $c in drawer_output|suitcase_output) SEEDS=${SEEDS:-1 2};; *) SEEDS=${SEEDS:-1 2 3};; esac
[ -f $(s1_ckpt $c) ] || bash $R/train_s1.sh $c || exit 1
[ -f log/s1pre/$c/viz_cano/shape_prior_train_finer.ply ] || bash $R/prior_s1.sh $c || exit 1
[ -f log/s1reg/${c}_s2.pt ] || bash $R/stage1_real.sh $c || exit 1
A="$A --s1_rot log/s1reg/${c}_s2.pt --shape-prior-dir log/s1regpre/${c}_seg/viz_cano"
for k in $SEEDS; do
  T=sj; [ $k -gt 1 ] && T=sjs$k
  [ -n "$(run_ckpt $c $T 200)" ] || bash $R/train.sh $c $T $A
  grep -q mean_seg $RES/x_${c}_${T}_fvbr.result 2>/dev/null || bash $R/flipcheck.sh $c $T 200
done
