#! /bin/bash
# easy script to run distillation, can specify what stage, model, dataset, other config you want to use
cd ~/erin/entangled_refusal/src/distillation
PARALLEL=$1

if [ "$PARALLEL" == "true" ]; then
    # same hyperparams as control, plus consistency
    CUDA_VISIBLE_DEVICES=0,2,3 accelerate launch --num_processes 3 --gpu_ids 0,2,3 \
    train_phase0.py \
    --fsdp \
    --student-path ~/erin/entangled_refusal/Qwen3.5-4B-Base \
    --student-id Qwen3.5-4B-Base \
    --prompt-format plain \
    --dtype bfloat16 \
    --per-device-batch-size 1 \
    --grad-accum-steps 16 \
    --max-seq-length 256 \
    # --consistency-weight 1.0 \ # comment for control run
    --consistency-topk 64 \
    --directions-dir ../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \
    --max-directions 20 \
    --output-dir ../../outputs/distillation/phase0_consist_base_global_ablate
else
    # single process, no accelerate
    CUDA_VISIBLE_DEVICES=1 python train_phase0.py \
    --fsdp \
    --student-path ~/erin/entangled_refusal/Qwen3.5-4B-Base \
    --student-id Qwen3.5-4B-Base \
    --prompt-format plain \
    --dtype bfloat16 \
    --per-device-batch-size 1 \
    --grad-accum-steps 16 \
    --max-seq-length 512 \
    --consistency-weight 1.0 \
    --directions-dir ../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions \
    --max-directions 20 \
    --output-dir ../../outputs/distillation/phase0_consist_base_global
fi