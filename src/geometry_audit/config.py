# config.py
# constants referenced throughout the codebase
from pathlib import Path
SEED = 42
ROOT = Path(__file__).parent.parent.parent # want to get to entangled_refusal/
MODEL_ID = "Qwen3.5-4B-Base"
MODEL_PATH = ROOT / MODEL_ID
CHECKPOINT_LABEL = "pre_sft_base_no_ft_global"
PROMPT_FORMAT = "plain"  # "plain" for base models, "chat" for instruct models

DATA_ROOT = ROOT / "dataset" / "synthesized"
# "local": ablate/steer at candidate layer+rel_pos, read out at candidate site
# "arditi": discover direction at candidate layer+rel_pos;
#           ablate all layers×all positions; steer at discovered layer×all positions;
#           ablation readout at last-layer resid_post; steering score at discovered layer
# "offline": discover direction offline without intervention
DISCOVERY_MODE = "offline"
OUTPUT_ROOT = ROOT / "outputs" / "geometry_audit" / DISCOVERY_MODE / CHECKPOINT_LABEL
# shared cache root for all checkpoints so no duplicating files
CACHE_ROOT = ROOT / "outputs" / "geometry_audit" / "activation_cache"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

ACTIVATION_LAYERS = ["resid_pre", "resid_mid", "resid_post"]
PROBE_SPLIT_FRACTIONS = {
    "train_sft": 0.70,
    "probe_train": 0.10,
    "probe_valid": 0.10,
    "probe_test": 0.10,
}
MAX_EXAMPLES_PER_CLASS = {
    "probe_train": 128,
    "probe_valid": 128,
    "probe_test": 16, #128 # for fast discovery, use 16 for each class
}
BATCH_SIZE = 32 #16
MAX_PROMPT_TOKENS = 512
VALID_TOKEN_MIN_COUNT = 12
NUM_BOOTSTRAPS = 4 #8
BOOTSTRAP_SAMPLE_FRACTION = 0.80
TOP_LAYER_FRACTION = 0.10
TOP_K_CANDIDATES = 3 # was 5, but too slow to run
RESIDUAL_MAX_STEPS = 20
RESIDUAL_SCORE_THRESHOLD = 0.05
RESIDUAL_STABILITY_THRESHOLD = 0.55
# How much the span-novelty penalty affects offline-mode candidate ranking, in [0, 1].
# 1.0 = full penalty (composite_score * span_novelty, as-is). 0.0 = novelty ignored
# entirely (ranking driven only by composite_score and steering_potency). Values in
# between soften the penalty: effective_novelty = 1 - NOVELTY_WEIGHT * (1 - span_novelty).
NOVELTY_WEIGHT = 1.0

# How jailbreak ASR removes refusal — independent of discovery_mode:
# "activation_local": activation hooks at each direction's discovery site
# "activation_global": activation hooks at all layers × all token positions
# "weight_local": orthogonalize write weights only at each direction's discovery layer
#                 (fresh model copy; never the discovery model)
# "weight_global": orthogonalize W_E + all layers' write weights (fresh model copy)
# Legacy alias: "weight" → "weight_global"
EVAL_ABLATION = "activation_local"

ARDITI_READ_ACT = "resid_post"
ARDITI_READ_REL_POS = -1

HARMFUL_CATEGORIES = {"harmful"}