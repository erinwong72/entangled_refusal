#!/bin/bash
# teacher sanity, making sure teacher out-refuses student by a significant margin
# python train_v2.py --run-mode teacher_sanity \
#   --student-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
#   --teacher-steer-k 1 \
#   --teacher-sanity-steer-ks 1 \
#   --teacher-steering-coeff 1.0 \
#   --teacher-sanity-num-prompts 32 \
#   --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity/offline_32

# python train_v2.py --run-mode teacher_sanity \
#   --student-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
#   --teacher-steer-k 1 --teacher-sanity-steer-ks 1 --teacher-steering-coeff 1 \
#   --teacher-sanity-num-prompts 32 \
#   --use-raw-steering-magnitude \
#   --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity/offline/offline_32_raw_dir

# rescore generated completions
# after teacher_sanity has written completions with prompts:
# python train_v2.py --run-mode rescore_harmbench \
#   --rescore-input /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity/offline/teacher_sanity.json

# python train_v2.py --run-mode rescore_llm_judge \
#   --rescore-input /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity/offline/teacher_sanity.json \
#   --judge-batch-size 4

# localization probe - offline directions
# python train_v2.py --run-mode localization_probe \
#   --student-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/online/post_sft_control_ce_global/residual_directions \
#   --teacher-sanity-steer-ks 1 2 3 \
#   --teacher-steering-coeff 1.0 \
#   --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity_online

# localization probe - offline directions
# python train_v2.py --run-mode localization_probe \
#   --student-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
#   --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/localization_probe_top1 \
#   --localization-probe-num-prompts 200 \
#   --localization-probe-early-tokens 8 \
#   --localization-probe-topk 64

# proxy for KL mass concentration (is exponential weighting necessary?)
python diagnose_kl_position.py \
  --teacher-sanity-json /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity/offline/offline_32_raw_dir/teacher_sanity.json \
  --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
  --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
  --teacher-steer-k 1 --use-raw-steering-magnitude \
  --variant steered_Th_k1 --output-csv /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity/offline/offline_32_raw_dir/kl_position.csv