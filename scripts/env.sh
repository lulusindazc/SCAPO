# Shared settings of the run scripts in scripts/ (sourced by each; they run from the repository root). Data: dataset/pc (synthetic),
# dataset/<category> (real world), dataset/regen_fix/pc (eyeglasses, see README.md); override with SCAPO_LIGHT_ROOT /
# SCAPO_REAL_ROOT / EYEGLASSES_ROOT.
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$SD/.." || exit 1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
source scripts/categories.sh
RES=${SCAPO_RESULTS:-log/results}; mkdir -p $RES log/s1reg_logs     # result files: $RES/x_<category>_<tag>.result
EYEGLASSES_ROOT=${EYEGLASSES_ROOT:-dataset/regen_fix/pc}
[ "$1" = eyeglasses ] && export SCAPO_LIGHT_ROOT=${SCAPO_LIGHT_ROOT:-$EYEGLASSES_ROOT}
s1_ckpt() { echo log/stage1/$1/$1_stage1.pth; }                                # Stage-1 weights (scripts/train_s1.sh)
run_extra() { head -1 $RES/x_$1_$2.result | sed 's/^== [^ ]*  extra: //; s/  epochs: .*//'; }   # training args of run <c> <tag>
run_ckpt() { ls log/$1_x_$2/model_*/ckpt/$1_x_$2_net_Epoch${3:-200}.pth 2>/dev/null | tail -1; }
arg_of() { echo "$1" | grep -o -- "--$2 [^ ]*" | tail -1 | cut -d' ' -f2; }     # value of --<name> in an args string
