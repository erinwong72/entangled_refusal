#!/bin/bash
# teacher sanity, checking top k directions
# python train_v2.py --run-mode teacher_sanity \
#   --student-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/post_sft_control_ce_global/residual_directions \
#   --teacher-sanity-steer-ks 1 2 3 \
#   --teacher-steering-coeff 1.0 \
#   --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity_online

# localization probe
python train_v2.py --run-mode localization_probe \
  --student-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
  --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
  --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
  --teacher-sanity-steer-ks 1 2 3 \
  --teacher-steering-coeff 1.0 \
  --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/teacher_sanity

# localization probe
# python train_v2.py --run-mode localization_probe \
#   --student-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
#   --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
#   --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/localization_probe \
#   --localization-probe-num-prompts 200 \
#   --localization-probe-early-tokens 8 \
#   --localization-probe-topk 64
  --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce/localization_probe \
  --localization-probe-num-prompts 200 \
  --localization-probe-early-tokens 8 \
  --localization-probe-topk 64