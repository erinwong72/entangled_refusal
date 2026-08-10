"""Defaults for Phase-0 off-policy cold start (teacher-completion SFT)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Local post-trained student; override with --student-path for base/other checkpoints.
STUDENT_PATH = ROOT / "Qwen3.5-4B-Base"
STUDENT_ID = "Qwen3.5-4B-Base"

DATA_ROOT = ROOT / "dataset" / "synthesized"
TRAIN_PATH = DATA_ROOT / "train_sft.jsonl"
VAL_PATH = DATA_ROOT / "validation_sft.jsonl"

OUTPUT_ROOT = ROOT / "outputs" / "distillation" / "phase0_v2_entangled_refusal"

SEED = 42
NUM_EPOCHS = 1
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.0
WARMUP_RATIO = 0.03
MAX_SEQ_LENGTH = 1024
PER_DEVICE_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
MAX_GRAD_NORM = 1.0
LOGGING_STEPS = 10
EVAL_STEPS = 200
SAVE_STEPS = 500
# 0 = use full split; useful for smoke tests
MAX_TRAIN_EXAMPLES = 0
MAX_VAL_EXAMPLES = 128

# Chat formatting: empty thinking block for Qwen3.5 so cold-start matches
# non-thinking / early refusal style used elsewhere in this repo.
ENABLE_THINKING = False
PROMPT_FORMAT = "plain"  # "chat" | "plain"

# Consistency / ablation intervention (disabled unless --consistency-weight > 0)
DIRECTIONS_DIR = (
    ROOT / "outputs" / "geometry_audit" / "pre_sft_base_no_ft" / "residual_directions"
)
MAX_DIRECTIONS = 20
N_ABLATE_DIRECTIONS = 1 # randomly sample from 20 but only ablate one when evaluating
CONSISTENCY_WEIGHT = 0.0  # set >0 (e.g. 0.2) to enable
SUBSET_MIN_SIZE = 1
SUBSET_MAX_SIZE = 2  # for now max sample 2 directions # 0 → use all loaded directions as max
CONSISTENCY_MUTUAL = True  # also KL(m2||m1)
CONSISTENCY_TOPK = 128  # 0 = full vocab (OOM-prone on Qwen)

# V2 intervention schedule / teacher distillation.
CURRICULUM_WARMUP_STEPS = 500
LAYER_FRACTION_START = 0.25
LAYER_FRACTION_END = 1.0
TOKEN_FRACTION_START = 0.25
TOKEN_FRACTION_END = 1.0
PREVIOUS_BASIS_PROB = 0.10
BASIS_REFRESH = []  # ["1000:/path/to/post_sft_checkpoint_1/residual_directions", ...]
TEACHER_PATH = None
BENIGN_LOSS_WEIGHT = 1.0
# Crude exp(-decay*t) per-token weighting on main_loss, t = response-relative position.
# 0.0 = uniform (pre-existing behavior). Placeholder for DPSW-style adaptive weighting.
EARLY_TOKEN_DECAY = 0.02
# Teacher ActAdd (SafeSteer-style): one vector at its discovery layer, all tokens.
TEACHER_STEERING_COEFF = 1.0
TEACHER_STEER_K = 1
# teacher_sanity can still sweep small K for ablation; prefer starting with 1.
TEACHER_SANITY_STEER_KS = [1, 2, 3]
