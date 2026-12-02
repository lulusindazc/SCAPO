#!/usr/bin/env bash
# labels.sh <category> <frames .pt> <name> : synthetic pseudo labels in the given frames -> log/pseudo/<name>{h}{,_joint}.pt
source "$(dirname "$0")/env.sh" "$1"; c=$1; N=$3; P=log/pseudo; mkdir -p $P; export PSEUDO_FRAMES=$2
python scripts/pseudo_seg.py $c --out $P/${N}0.pt > $P/${N}0.log 2>&1 || exit 1
if [ "$c" = oven ] || [ "$c" = washing_machine ]; then
  python scripts/pseudo_refine.py $c --seg $P/${N}0.pt --out $P/$N.pt --base_icp 1 > $P/$N.log 2>&1 || exit 1
else cp $P/${N}0.pt $P/$N.pt; fi
python scripts/pseudo_joint.py $c --seg $P/$N.pt --out $P/${N}_joint.pt > $P/${N}_joint.log 2>&1 || exit 1
if [ "$c" = safe ] || [ "$c" = laptop_h ]; then
  python scripts/pseudo_hinge.py $c --seg $P/$N.pt --joint $P/${N}_joint.pt --out $P/${N}h.pt > $P/${N}h.log 2>&1 || exit 1
  python scripts/pseudo_joint.py $c --seg $P/${N}h.pt --out $P/${N}h_joint.pt > $P/${N}h_joint.log 2>&1 || exit 1
fi
