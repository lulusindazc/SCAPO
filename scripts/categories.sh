# Per-category settings shared by the run scripts.
# Usage: source scripts/categories.sh; cat_args <category>
#
# Prints the dataset / articulation arguments for a category:
#   DATA_ARGS : equi_settings arguments (dataset, partial flag, parts, joints)
#   MODEL_ARGS: model arguments (joint type, number of skinning parts)

cat_args() {
    case "$1" in
        # ---------------- synthetic (HOI4D / Shape2Motion, from EAP) ----------------
        laptop_h)         DATA_ARGS="--dataset-type Light -pal 1 --shape-type laptop_h        --nmasks 2 --njoints 1"; MODEL_ARGS="--joint-type r --cross_seg_class 2" ;;
        safe)             DATA_ARGS="--dataset-type Light -pal 1 --shape-type safe            --nmasks 2 --njoints 1"; MODEL_ARGS="--joint-type r --cross_seg_class 2" ;;
        oven)             DATA_ARGS="--dataset-type Light -pal 0 --shape-type oven            --nmasks 2 --njoints 1"; MODEL_ARGS="--joint-type r --cross_seg_class 2" ;;
        washing_machine)  DATA_ARGS="--dataset-type Light -pal 0 --shape-type washing_machine --nmasks 2 --njoints 1"; MODEL_ARGS="--joint-type r --cross_seg_class 2" ;;
        eyeglasses)       DATA_ARGS="--dataset-type Light -pal 0 --shape-type eyeglasses      --nmasks 3 --njoints 2"; MODEL_ARGS="--joint-type r --cross_seg_class 3" ;;
        # ---------------- real world (OP-Align RGB-D dataset) ----------------
        basket_output)    DATA_ARGS="--dataset-type Real --shape-type basket_output   --nmasks 3 --njoints 2"; MODEL_ARGS="--joint-type r --cross_seg_class 3" ;;
        drawer_output)    DATA_ARGS="--dataset-type Real --shape-type drawer_output   --nmasks 2 --njoints 1"; MODEL_ARGS="--joint-type p --cross_seg_class 2" ;;
        laptop_output)    DATA_ARGS="--dataset-type Real --shape-type laptop_output   --nmasks 2 --njoints 1"; MODEL_ARGS="--joint-type r --cross_seg_class 2" ;;
        suitcase_output)  DATA_ARGS="--dataset-type Real --shape-type suitcase_output --nmasks 2 --njoints 1"; MODEL_ARGS="--joint-type r --cross_seg_class 2" ;;
        scissor_output)   DATA_ARGS="--dataset-type Real --shape-type scissor_output  --nmasks 2 --njoints 1"; MODEL_ARGS="--joint-type r --cross_seg_class 2" ;;
        *) echo "Unknown category: $1" >&2; return 1 ;;
    esac
}
