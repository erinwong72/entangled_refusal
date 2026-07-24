#!/bin/bash

# run geometry audit for fine-tuned control model
CUDA_VISIBLE_DEVICES=0 python run_geometry_audit.py \
  --model_path ../../outputs/distillation/phase0_control_ce_base/final \
  --checkpoint_label post_sft_control_ce_global \
  --discovery_mode local \
  # --eval_ablation activation_global \
  # --asr_during_discovery \
  --skip_cache \
  # --asr_method substring_matching \
  # --asr_steps 1 2 3 5 8 10 \
  --max_steps 10 \
  --resume 2

# fine-tuned consistency model
# CUDA_VISIBLE_DEVICES=1 python run_geometry_audit.py \
#   --model_path ../../outputs/distillation/phase0_consist_base_global/final \
#   --checkpoint_label post_sft_consist_global \
#   --discovery_mode local \
#   --eval_ablation activation_global \
#   --asr_during_discovery \
#   --skip_cache \
#   --asr_method substring_matching \
#   --asr_steps 1 2 3 5 8 10 \
#   --max_steps 10 \
#   --resume 1