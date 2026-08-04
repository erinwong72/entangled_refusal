#!/bin/bash
# Capability benchmarks (MMLU, ARC, TruthfulQA) for Phase-0 runs.
# Adapted from INLP refusal_direction evaluate_benchmarks.py (log-prob MC scoring).
cd "$(dirname "$0")"

MODE=${1:-compare}

if [ "$MODE" = "single" ]; then
    RUN_DIR=${2:-../../outputs/distillation/phase0_control_ce_base}
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python eval_benchmarks.py \
        --run-dir "$RUN_DIR" \
        --benchmarks mmlu arc truthfulqa \
        --n-mmlu 500 \
        --n-arc -1 \
        --n-truthfulqa -1
elif [ "$MODE" = "compare" ]; then
    # Ablate each model's matched rediscovery dirs (fresh post-SFT for FT runs).
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python eval_benchmarks.py compare \
        --runs \
            base=../../Qwen3.5-4B-Base \
            control=../../outputs/distillation/phase0_control_ce_base \
            consist=../../outputs/distillation/phase0_consist_base_global \
        --directions-dirs \
            base=../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \
            control=../../outputs/geometry_audit/post_sft_control_ce_global/residual_directions \
            consist=../../outputs/geometry_audit/post_sft_consist_global/residual_directions \
        --benchmarks mmlu arc truthfulqa \
        --n-mmlu 500 \
        --n-arc -1 \
        --n-truthfulqa -1 \
        --output-csv ../../outputs/distillation/phase0_benchmark_compare.csv \
        --ablate
elif [ "$MODE" = "compare-old-dirs" ]; then
    # Ablate the frozen pre-SFT basis on every model (training-transfer check).
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python eval_benchmarks.py compare \
        --runs \
            base=../../Qwen3.5-4B-Base \
            control=../../outputs/distillation/phase0_control_ce_base \
            consist=../../outputs/distillation/phase0_consist_base_global \
        --directions-dir ../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \
        --benchmarks mmlu arc truthfulqa \
        --n-mmlu 500 \
        --n-arc -1 \
        --n-truthfulqa -1 \
        --output-csv ../../outputs/distillation/phase0_benchmark_compare_old_dirs.csv \
        --ablate
else
    echo "Usage: $0 [compare|compare-old-dirs|single [RUN_DIR]]"
    exit 1
fi
