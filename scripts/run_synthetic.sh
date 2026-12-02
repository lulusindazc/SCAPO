#!/usr/bin/env bash
# run_synthetic.sh <category> : the synthetic pipeline end to end on one GPU (CUDA_VISIBLE_DEVICES): Stage 1, Stage 2 (seed repeats
# "st", "sts2", "sts3", env SEEDS, default "1 2 3"), test-time refinement and evaluation -> $RES/x_<c>_<st|sts2|sts3>_br.result.
# Finished steps are skipped, so the script can be rerun.
source "$(dirname "$0")/env.sh" "$1"; c=$1; R=$SD; SEEDS=${SEEDS:-1 2 3}
case $c in
  laptop_h) A="--s2_delta_shape 0 --s2_as_w 0.1 --s2_as_ang_w 1 --s2_as_start 20 --s2_base_w 10 --s2_ps_end 200 --s2_pj_cat 0 --s2_pj_w 1 --s2_pj_axang 1 --s2_pj_axw 10 --s2_pa_w 10";;
  safe) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_ps_end 200 --s2_pj_cat 0 --s2_pj_w 10 --s2_pa_w 0 --s2_pj_axang 1 --s2_pj_axw 10 --s2_segnet_xyz 1";;
  eyeglasses) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_ps_end 200 --s2_pj_cat 0 --s2_pj_w 10 --s2_pj_axang 1 --s2_pj_axw 10 --s2_pa_w 0 --s2_segnet_xyz 2 --s2_segnet_xyz_aug 0.1 --s2_segnet_enc dgcnn";;
  oven) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_ps_end 200 --s2_pj_w 10 --s2_pa_w 0 --s2_pj_cat 0 --s2_segnet_xyz 1 --s2_pj_axang 1 --s2_pj_axw 10";;
  washing_machine) A="--s2_seg_source segnet --s2_seg_w 0 --s2_delta_shape 0 --s2_base_w 10 --s2_ps_end 200 --s2_pj_w 10 --s2_pa_w 0 --s2_pj_cat 0 --s2_segnet_xyz 1";;
  *) echo "unknown synthetic category $c"; exit 1;;
esac
H=; case $c in safe|laptop_h) H=h;; esac
EP=200; [ $c = laptop_h ] && EP=100        # epoch read by the self-training rounds of the loop; every Stage 2 run trains 200 epochs
[ -f $(s1_ckpt $c) ] || bash $R/train_s1.sh $c || exit 1
[ -f log/s1pre/$c/viz_cano/shape_prior_train_finer.ply ] || bash $R/prior_s1.sh $c || exit 1
[ -f log/pseudo/${c}_lf${H}_joint.pt ] || bash $R/stage1_synthetic.sh $c || exit 1
A="$A --s2_pseudo_seg log/pseudo/${c}_lf$H.pt --s2_pseudo_joint log/pseudo/${c}_lf${H}_joint.pt"
A="$A --s1_rot log/s1reg/${c}_lf.pt --shape-prior-dir log/s1regpre/${c}_lf/viz_cano"
[ -n "$(run_ckpt $c lf)" ] || bash $R/train.sh $c lf $A
SRC=lf; MAXR=6; THR=5
moved() { sed -n 's/.*| all n [0-9]* moved>5 \([0-9.]*\)%.*/\1/p' log/s1reg/${c}_lr$1.conv; }
if [ $c != eyeglasses ]; then
  for j in $(seq 1 $MAXR); do
    i=$((j - 1)); [ -f $RES/next_${c}_st$i.args ] || bash $R/self_train.sh $c $SRC $EP st$i || exit 1
    LB=log/pseudo/${c}_st$i$H.pt                                                  # base labels (safe, laptop_h: hinge-completed)
    [ -f log/pseudo/${c}_lr$j${H}_joint.pt ] || bash $R/stage1_round.sh $c $LB $j || exit 1
    M=$(moved $j); [ -n "$M" ] || { echo "no frame change in log/s1reg/${c}_lr$j.conv"; exit 1; }
    if [ $j -ge 2 ] && awk "BEGIN{exit !($M < $THR)}"; then echo "round $j: $M% of scans moved > 5 deg -> converged, round $i is the last"; break; fi
    Aj=$(echo "$A" | sed "s#log/pseudo/${c}_lf#log/pseudo/${c}_lr$j#g; s#log/s1reg/${c}_lf.pt#log/s1reg/${c}_lr$j.pt#; s#log/s1regpre/${c}_lf/#log/s1regpre/${c}_lr$j/#")
    [ -n "$(run_ckpt $c r$j)" ] || bash $R/train.sh $c r$j $Aj
    SRC=r$j
  done
fi
[ -f $RES/next_${c}_st.args ] || bash $R/self_train.sh $c $SRC 200 st || exit 1
for k in $SEEDS; do
  T=st; [ $k -gt 1 ] && T=sts$k
  [ -n "$(run_ckpt $c $T 200)" ] || bash $R/train.sh $c $T $(cat $RES/next_${c}_st.args)
  grep -q mean_seg $RES/x_${c}_${T}_br.result 2>/dev/null || BR_LABELS=log/pseudo/${c}_st$H.pt SUF=_br bash $R/basereg.sh $c $T 200
done
