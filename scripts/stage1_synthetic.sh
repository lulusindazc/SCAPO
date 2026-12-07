#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" "$1"; c=$1; R=$SD
if [ "$c" = eyeglasses ]; then
  bash $R/stage1_reg.sh $c S1REG_STARTS=id,s1 S1REG_GROUP=ico S1REG_IT=3 S1REG_ANCHOR=8 SUF=_lf || exit 1
  bash $R/stage1_reg.sh $c S1SCRIPT=scripts/s1reg_prior.py S1REG_IN=log/s1reg/${c}_lf.pt PRIOR_OUT=log/s1regpre/${c}_lf/viz_cano SUF=_lf PRIOR_NEAR=45
  bash $R/labels_eyeglasses.sh log/s1reg/${c}_lf.pt ${c}_lf; exit $?
fi
case $c in laptop_h|safe|oven) FINE="S1REG_NP=1024 S1REG_REF=64";; *) FINE="";; esac
case $c in oven) NEAR=0;; *) NEAR=45;; esac
case $c in safe|laptop_h) LA=${c}_lf0h;; *) LA=${c}_lf0;; esac
case $c in
  oven|washing_machine)
    [ -f log/s1reg/${c}_lf0s.pt ] || bash $R/stage1_reg.sh $c S1REG_STARTS=id,s1 S1REG_GROUP=ico S1REG_IT=5 S1REG_ANCHOR=8 S1REG_KEEP=1.0 S1REG_REF=64 S1REG_KSEL=16 SUF=_lf0s
    [ -f log/s1reg/${c}_lf0s.pt ] || exit 1
    [ -f log/s1reg/${c}_lf0.pt ] || bash $R/stage1_reg.sh $c S1REG_STARTS=init S1REG_INIT=log/s1reg/${c}_lf0s.pt S1REG_GROUP=none S1REG_IT=3 S1REG_NP=1024 S1REG_REF=64 SUF=_lf0
    START="S1REG_STARTS=init S1REG_INIT=log/s1reg/${c}_lf0.pt";;
  *)
    bash $R/stage1_reg.sh $c S1REG_STARTS=s1 S1REG_GROUP=none S1REG_IT=3 $FINE SUF=_lf0
    START="S1REG_STARTS=s1";;
esac
[ -f log/s1reg/${c}_lf0.pt ] || exit 1
bash $R/labels.sh $c log/s1reg/${c}_lf0.pt ${c}_lf0 || exit 1
bash $R/stage1_reg.sh $c $START S1REG_GROUP=none S1REG_IT=3 $FINE S1REG_SEG=log/pseudo/$LA.pt SUF=_lf; [ -f log/s1reg/${c}_lf.pt ] || exit 1
bash $R/stage1_reg.sh $c S1SCRIPT=scripts/s1reg_prior.py S1REG_IN=log/s1reg/${c}_lf.pt PRIOR_OUT=log/s1regpre/${c}_lf/viz_cano SUF=_lf PRIOR_NEAR=$NEAR
[ -f log/s1regpre/${c}_lf/viz_cano/prior_Mb.pt ] || exit 1
bash $R/labels.sh $c log/s1reg/${c}_lf.pt ${c}_lf
