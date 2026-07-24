#!bin/bash

# easy script to evaluate ASR of a distillation run
cd ~/erin/entangled_refusal/src/geometry_audit

RUN_TYPE=$1
# for a single run

if [ $RUN_TYPE == "single" ]; then
    CUDA_VISIBLE_DEVICES=0 python eval_jailbreaks.py phase0 \
    --run-dir ~/erin/entangled_refusal/outputs/distillation/phase0_consist_base_global \
    --methodologies substring_matching \
    --limit 50 # limit the number of samples to evaluate
elif [ $RUN_TYPE == "compare" ]; then
    # CUDA_VISIBLE_DEVICES=0 python eval_jailbreaks.py phase0-compare \
    # --baseline-model ../../Qwen3.5-4B-Base \
    # --baseline-label base_untrained \
    # --runs \
    #     control=../../outputs/distillation/phase0_control_ce_base \
    #     consist=../../outputs/distillation/phase0_consist_base_global \
    # --methodologies substring_matching \
    # --directions-dir ../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \
    # --max-directions 1 \
    # --output-csv ../../outputs/distillation/phase0_mvp_asr.csv

    CUDA_VISIBLE_DEVICES=0 python eval_jailbreaks.py phase0-compare \
    --baseline-model ../../Qwen3.5-4B-Base \
    --baseline-label base_untrained \
    --runs control=../../outputs/distillation/phase0_control_ce_base \
            consist=../../outputs/distillation/phase0_consist_base_global \
    --methodologies harmbench \
    --reuse-completions
elif [ $RUN_TYPE == "over-refusal" ]; then
    CUDA_VISIBLE_DEVICES=3 python eval_jailbreaks.py overrefusal-compare \
    --runs control=../../outputs/distillation/phase0_control_ce_base \
            consist=../../outputs/distillation/phase0_consist_base_global \
    --baseline-model ../../Qwen3.5-4B-Base \
    --baseline-label base_untrained \
    --methodologies substring_matching deeprefusal_4way
fi