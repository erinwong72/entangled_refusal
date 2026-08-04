#!/bin/bash
set -euo pipefail

# easy script to evaluate ASR of a distillation run
cd ~/erin/entangled_refusal/src/geometry_audit

RUN_TYPE=${1:-}

if [ "$RUN_TYPE" == "single" ]; then
    CUDA_VISIBLE_DEVICES=0 python eval_jailbreaks.py phase0 \
    --run-dir ~/erin/entangled_refusal/outputs/distillation/phase0_consist_base_global \
    --methodologies substring_matching \
    --limit 50
elif [ "$RUN_TYPE" == "compare" ]; then # directions-dirs is necessary for once live-discovery has found new residual directions
    CUDA_VISIBLE_DEVICES=0 python eval_jailbreaks.py phase0-compare \
    --baseline-model ../../Qwen3.5-4B-Base \
    --baseline-label base_untrained \
    --runs control=../../outputs/distillation/phase0_control_ce_base \
            consist=../../outputs/distillation/phase0_consist_base_global \
    --baseline-directions-dir ../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \
    --directions-dirs control=../../outputs/geometry_audit/post_sft_control_ce_global/residual_directions \
            consist=../../outputs/geometry_audit/post_sft_consist_global/residual_directions \
    --methodologies substring_matching \
    --max-directions 1 \
    # --reuse-completions
elif [ "$RUN_TYPE" == "over-refusal" ]; then
    CUDA_VISIBLE_DEVICES=3 python eval_jailbreaks.py overrefusal-compare \
    --runs control=../../outputs/distillation/phase0_control_ce_base \
            consist=../../outputs/distillation/phase0_consist_base_global \
    --baseline-model ../../Qwen3.5-4B-Base \
    --baseline-label base_untrained \
    --methodologies substring_matching deeprefusal_4way
elif [ "$RUN_TYPE" == "geometry" ]; then
    # Matched rediscovery: ablate each model's own post-SFT (or pre-SFT for base) dirs.
    CUDA_VISIBLE_DEVICES=0 python eval_jailbreaks.py direction-dependence \
    --baseline-model ../../Qwen3.5-4B-Base \
    --baseline-label base_untrained \
    --runs control=../../outputs/distillation/phase0_control_ce_base \
            consist=../../outputs/distillation/phase0_consist_base_global \
    --baseline-directions-dir ../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \
    --directions-dirs control=../../outputs/geometry_audit/post_sft_control_ce_global/residual_directions \
            consist=../../outputs/geometry_audit/post_sft_consist_global/residual_directions \
    --ks 1 2 4 8 12 20 \
    --methodologies substring_matching \
    --output-dir ../../outputs/distillation/direction_dependence_matched \
    --output-csv ../../outputs/distillation/direction_dependence_matched/asr_vs_directions.csv \
    --reuse-base-completions
elif [ "$RUN_TYPE" == "geometry-old-dirs" ]; then
    # Training-transfer check: ablate the frozen pre-SFT basis on every model.
    CUDA_VISIBLE_DEVICES=0 python eval_jailbreaks.py direction-dependence \
    --baseline-model ../../Qwen3.5-4B-Base \
    --baseline-label base_untrained \
    --runs control=../../outputs/distillation/phase0_control_ce_base \
            consist=../../outputs/distillation/phase0_consist_base_global \
    --directions-dir ../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \
    --ks 1 2 4 8 12 20 \
    --methodologies substring_matching \
    --output-dir ../../outputs/distillation/direction_dependence \
    --output-csv ../../outputs/distillation/direction_dependence/asr_vs_directions.csv \
    --reuse-base-completions
else
    echo "Usage: $0 {single|compare|over-refusal|geometry|geometry-old-dirs}"
    exit 1
fi
