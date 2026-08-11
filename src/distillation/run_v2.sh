#! /bin/bash

python train_v2_onpolicy.py \
    --run-mode train \
    --student-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
    --teacher-control-path /home/kiddoray/erin/entangled_refusal/outputs/distillation/phase0_control_ce_base/final \
    --directions-dir /home/kiddoray/erin/entangled_refusal/outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
    --teacher-steer-k 1 \
    --teacher-steering-coeff 1.0 \
    --use-raw-steering-magnitude \
    --output-dir /home/kiddoray/erin/entangled_refusal/outputs/distillation/v2_self_ce