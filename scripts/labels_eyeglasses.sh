#!/usr/bin/env bash
# labels_eyeglasses.sh <frames .pt> <name> : eyeglasses pseudo labels in the given frames -> log/pseudo/<name>{,_joint}.pt
source "$(dirname "$0")/env.sh" eyeglasses; N=$2; P=log/pseudo; mkdir -p $P; export PSEUDO_FRAMES=$1
python scripts/pseudo_seg.py eyeglasses --out $P/${N}0.pt > $P/${N}0.log 2>&1 &&
python scripts/pseudo_split.py eyeglasses --seg $P/${N}0.pt --out $P/$N.pt > $P/$N.log 2>&1 &&
python scripts/pseudo_joint.py eyeglasses --seg $P/$N.pt --out $P/${N}_joint.pt > $P/${N}_joint.log 2>&1
