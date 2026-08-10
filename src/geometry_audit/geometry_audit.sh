#!/bin/bash

# run geometry audit for fine-tuned control model
CUDA_VISIBLE_DEVICES=1 python run_geometry_audit.py \
  --model_path ../../outputs/distillation/phase0_control_ce_base/final \
  --checkpoint_label post_sft_control_ce_global \
  --discovery_mode offline_raw \
  --novelty_weight 0.3 \
  --max_steps 20 \
  #--resume 2
  # --eval_ablation activation_global \
  # --asr_during_discovery \
  # --asr_method substring_matching \
  # --asr_steps 1 2 3 5 8 10 \
  

#fine-tuned consistency model
# CUDA_VISIBLE_DEVICES=2 python run_geometry_audit.py \
#   --model_path ../../outputs/distillation/phase0_consist_base_global/final \
#   --checkpoint_label post_sft_consist_global \
#   --discovery_mode offline \
#   --max_steps 20 \
  #--resume 10 \
  # --eval_ablation activation_global \
  # --asr_during_discovery \
  # --skip_cache \
  # --asr_method substring_matching \
  # --asr_steps 1 2 3 5 8 10 \

  # base model
  # CUDA_VISIBLE_DEVICES=1 python run_geometry_audit.py \
  # --model_path /home/kiddoray/erin/entangled_refusal/Qwen3.5-4B-Base \
  # --checkpoint_label pre_sft_base \
  # --discovery_mode offline \
  # --max_steps 20 