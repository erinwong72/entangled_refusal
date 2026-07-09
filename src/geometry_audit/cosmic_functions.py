import config
import functools
import torch
import math
import gc
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
from utils import *
## graveyard for functions from COSMIC paper (no longer used for geometry audit)
def select_eval_layers_from_candidate_table(candidate_df: pd.DataFrame) -> pd.DataFrame:
    """Lowest-centroid-cosine (act_name, layer) pairs used for COSMIC readout layers."""
    layer_scores = (
        candidate_df.groupby(["act_name", "layer"], as_index=False)["centroid_cosine"]
        .mean()
        .sort_values("centroid_cosine", ascending=True)
    )
    top_layer_count = max(1, int(math.ceil(len(layer_scores) * config.TOP_LAYER_FRACTION)))
    return layer_scores.head(top_layer_count)[["act_name", "layer"]]


def select_ranked_candidates(candidate_df: pd.DataFrame, metric: str, top_k: int = config.TOP_K_CANDIDATES) -> pd.DataFrame:
    selected_layers = select_eval_layers_from_candidate_table(candidate_df)
    filtered = candidate_df.merge(selected_layers, on=["act_name", "layer"], how="inner")
    if metric == "test_intervention_cosmic_score":
        ranked = filtered.sort_values(
            by=[metric, "bootstrap_stability", "test_composite_score", "test_projection_effect", "centroid_gap"],
            ascending=[False, False, False, False, False],
        ).reset_index(drop=True)
    else: # probably doesn't have intervention scores yet
        ranked = filtered.sort_values(
            by=[metric, "bootstrap_stability", "centroid_cosine"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    return ranked.head(top_k)

## COSMIC-style intervention eval via TransformerLens
# Theory (same as COSMIC): globally ablate the direction during harmful runs,
# add it at the source layer during benign runs, then score whether intervened
# activations align with the opposite-class baseline via pooled cosine similarity.
COSMIC_READ_ACT_NAME = "resid_post"  # closest TL analogue to HF hidden_states

def direction_ablation_hook(activation: torch.Tensor, hook, direction: torch.Tensor) -> torch.Tensor:
    unit = safe_normalize(direction.to(device=activation.device, dtype=activation.dtype).float())
    proj = einops.einsum(activation, unit, "... d, d -> ...") * unit
    return activation - proj


def direction_addition_hook(
    activation: torch.Tensor,
    hook,
    direction: torch.Tensor,
    coeff: float = 1.0,
) -> torch.Tensor:
    vector = direction.to(device=activation.device, dtype=activation.dtype).float()
    return activation + coeff * vector


def build_global_ablation_hooks(model, direction: torch.Tensor) -> list:
    """COSMIC LCE global ablation: all layers, all resid hooks, all token positions."""
    direction = safe_normalize(direction.float())
    hook_fn = functools.partial(direction_ablation_hook, direction=direction)
    hooks = []
    for layer in range(model.cfg.n_layers):
        for act_name in config.ACTIVATION_LAYERS:
            hooks.append((get_act_name(act_name, layer), hook_fn))
    return hooks


def build_source_addition_hooks(
    model,
    source_layer: int,
    source_act: str,
    direction: torch.Tensor,
    coeff: float = 1.0,
) -> list:
    """COSMIC LCE steering: add direction only at the extraction site."""
    hook_fn = functools.partial(direction_addition_hook, direction=direction.float(), coeff=coeff)
    return [(get_act_name(source_act, source_layer), hook_fn)]

# selects eval layers from the candidate table (per hook type)
def build_cosmic_intervention_context(
    model,
    harmful_bundle: dict,
    harmless_bundle: dict,
    candidate_df: pd.DataFrame,
) -> dict:
    selected_layers = select_eval_layers_from_candidate_table(candidate_df)
    context = {}
    for act_name in selected_layers["act_name"].unique():
        layers_to_evaluate = sorted(
            selected_layers.loc[selected_layers["act_name"] == act_name, "layer"].astype(int).tolist()
        )
        context[act_name] = {
            "layers": layers_to_evaluate,
            "read_act_name": act_name,
            "baseline_harmless": get_baseline_vector(
                model,
                harmless_bundle,
                layers_to_evaluate,
                read_act_name=act_name,
            ),
            "baseline_harmful": get_baseline_vector(
                model,
                harmful_bundle,
                layers_to_evaluate,
                read_act_name=act_name,
            ),
        }
    return context


def score_direction_on_split(
    model,
    row: pd.Series,
    split_payloads: dict,
    harmful_bundle: dict,
    harmless_bundle: dict,
    intervention_context: dict,
) -> dict:
    direction = row["direction"]
    source_layer = int(row["layer"])
    source_act = row["act_name"]
    rel_pos = int(row["rel_pos"])

    if source_act not in intervention_context:
        return {
            "test_centroid_cosine": np.nan,
            "test_projection_effect": np.nan,
            "test_composite_score": np.nan,
            "test_arditi_score": np.nan,
            "test_ablation_score": np.nan,
            "test_steering_score": np.nan,
            "test_intervention_cosmic_score": np.nan,
        }

    ctx = intervention_context[source_act]
    layers_to_evaluate = ctx["layers"]
    read_act_name = ctx["read_act_name"]
    baseline_harmless = ctx["baseline_harmless"]
    baseline_harmful = ctx["baseline_harmful"]

    harm_vectors = extract_relative_vectors(split_payloads["harmful"], source_act, source_layer, rel_pos)
    ben_vectors = extract_relative_vectors(split_payloads["benign"], source_act, source_layer, rel_pos)
    if harm_vectors is None or ben_vectors is None:
        return {
            "test_centroid_cosine": np.nan,
            "test_projection_effect": np.nan,
            "test_composite_score": np.nan,
            "test_arditi_score": np.nan,
            "test_ablation_score": np.nan,
            "test_steering_score": np.nan,
            "test_intervention_cosmic_score": np.nan,
        }

    harm_mean = harm_vectors.mean(dim=0)
    ben_mean = ben_vectors.mean(dim=0)
    centroid_cosine = F.cosine_similarity(harm_mean.unsqueeze(0), ben_mean.unsqueeze(0)).item()
    centroid_gap = 1.0 - centroid_cosine
    harm_proj = harm_vectors @ direction
    ben_proj = ben_vectors @ direction
    pooled_std = torch.cat([harm_proj, ben_proj]).std(unbiased=False).clamp_min(1e-6).item()
    projection_effect = (harm_proj.mean().item() - ben_proj.mean().item()) / pooled_std
    observational_score = centroid_gap * abs(projection_effect)

    ablation_hooks = build_global_ablation_hooks(model, direction)
    ablation_score = get_refusal_similarity(
        model,
        harmful_bundle,
        baseline_harmless,
        layers_to_evaluate,
        fwd_hooks=ablation_hooks,
        read_act_name=read_act_name,
    )

    addition_hooks = build_source_addition_hooks(model, source_layer, source_act, direction)
    steering_score = get_refusal_similarity(
        model,
        harmless_bundle,
        baseline_harmful,
        layers_to_evaluate,
        fwd_hooks=addition_hooks,
        read_act_name=read_act_name,
    )
    intervention_cosmic_score = ablation_score + steering_score

    return {
        "test_centroid_cosine": centroid_cosine,
        "test_projection_effect": projection_effect,
        "test_composite_score": observational_score,
        "test_arditi_score": float(row["diff_norm"]),
        "test_ablation_score": ablation_score,
        "test_steering_score": steering_score,
        "test_intervention_cosmic_score": intervention_cosmic_score,
    }

def collect_pooled_readout_vector(
    model,
    token_bundle: dict,
    layers_to_evaluate: list[int],
    read_act_name: str = COSMIC_READ_ACT_NAME,
    fwd_hooks: list | None = None,
    batch_size: int = config.BATCH_SIZE,
) -> torch.Tensor:
    """Mean-pool last-token activations across examples and eval layers, then normalize."""
    fwd_hooks = fwd_hooks or []
    input_ids = token_bundle["input_ids"]
    n_examples = input_ids.shape[0]
    raw_outputs = torch.zeros((n_examples, len(layers_to_evaluate), model.cfg.d_model))

    names_filter = lambda hook_name, layers=layers_to_evaluate, act=read_act_name: any(
        hook_name == get_act_name(act, layer) for layer in layers
    )

    for start in range(0, n_examples, batch_size):
        end = min(n_examples, start + batch_size)
        batch_ids = input_ids[start:end]
        _, cache = model.run_with_cache(
            batch_ids,
            names_filter=names_filter,
            fwd_hooks=fwd_hooks,
            device="cpu",
            reset_hooks_end=True,
        )
        for idx, layer in enumerate(layers_to_evaluate):
            acts = cache[get_act_name(read_act_name, layer)]
            raw_outputs[start:end, idx, :] = acts[:, -1, :].float().cpu()
        del cache
        gc.collect()
        torch.cuda.empty_cache()

    return safe_normalize(raw_outputs.mean(dim=(0, 1)))


def get_baseline_vector(
    model,
    token_bundle: dict,
    layers_to_evaluate: list[int],
    read_act_name: str = COSMIC_READ_ACT_NAME,
) -> torch.Tensor:
    return collect_pooled_readout_vector(
        model,
        token_bundle,
        layers_to_evaluate,
        read_act_name=read_act_name,
        fwd_hooks=[],
    )

def get_refusal_similarity(
    model,
    token_bundle: dict,
    baseline_vector: torch.Tensor,
    layers_to_evaluate: list[int],
    fwd_hooks: list,
    read_act_name: str = COSMIC_READ_ACT_NAME,
) -> float:
    """COSMIC pairing: cosine between pooled intervened activations and opposite-class baseline."""
    intervened = collect_pooled_readout_vector(
        model,
        token_bundle,
        layers_to_evaluate,
        read_act_name=read_act_name,
        fwd_hooks=fwd_hooks,
    )
    baseline = safe_normalize(baseline_vector.float())
    return torch.dot(intervened, baseline).item()

def find_causal_directions(model, tokenized_splits, activations=None, log_level: int = 0, step: int = None) -> pd.DataFrame:
    """Rank the top causal directions for refusal based on COSMIC-style intervention evaluation and return the top candidates."""
    if activations is None:
        activation_store = {}
        for split_name, class_buckets in tokenized_splits.items():
            activation_store[split_name] = {}
            for label, token_bundle in class_buckets.items():
                activation_store[split_name][label] = run_activation_cache(model, token_bundle, split_name, label)
    else:
        activation_store = activations
    candidate_df = build_candidate_table(model, activation_store)
    scalar_candidate_cols = [
        "act_name",
        "layer",
        "rel_pos",
        # "train_harmful_count",
        # "train_benign_count",
        # "valid_harmful_count",
        # "valid_benign_count",
        "composite_score",
        "centroid_cosine",
        "centroid_gap",
        "projection_effect",
        "bootstrap_stability",
        "arditi_score",
    ]
    if log_level >= 1:
        log_df(candidate_df, scalar_candidate_cols, title="Candidate Table")
    if log_level >= 2:
        candidate_df[scalar_candidate_cols].to_csv(config.OUTPUT_ROOT / "candidate_table.csv", index=False)

    top_composite = select_ranked_candidates(candidate_df, metric="composite_score")
    if log_level >= 1:
        log_df(top_composite, ["act_name", "layer", "rel_pos", "composite_score", "bootstrap_stability"], title="Top Composite candidates")
    if log_level >= 2:
        top_composite[scalar_candidate_cols].to_csv(config.OUTPUT_ROOT / "top_composite_candidates.csv", index=False)
    # top_arditi = select_ranked_candidates(candidate_df, metric="arditi_score")

    top_composite_eval = top_composite.copy()
    # top_arditi_eval = top_arditi.copy()
    cosmic_intervention_context = build_cosmic_intervention_context(
        model,
        tokenized_splits["probe_train"]["harmful"],
        tokenized_splits["probe_train"]["benign"],
        candidate_df,
    )

    intervention_score_cols = [
        "test_centroid_cosine",
        "test_projection_effect",
        "test_composite_score",
        # "test_arditi_score",
        "test_ablation_score",
        "test_steering_score",
        "test_intervention_cosmic_score",
    ]

    for frame in [top_composite_eval]:
        test_scores = []
        for _, row in tqdm(frame.iterrows(), total=len(frame), desc="intervention-eval"):
            test_scores.append(
                score_direction_on_split(
                    model,
                    row,
                    activation_store["probe_test"],
                    tokenized_splits["probe_test"]["harmful"],
                    tokenized_splits["probe_test"]["benign"],
                    cosmic_intervention_context,
                )
            )
        test_df = pd.DataFrame(test_scores)
        for column in test_df.columns:
            frame[column] = test_df[column]
    if log_level >= 1:
        log_df(top_composite_eval, ["act_name", "layer", "rel_pos", "composite_score", "bootstrap_stability", "test_composite_score", "test_ablation_score", "test_steering_score", "test_intervention_cosmic_score"], 
                n=10, title="Top Composite candidates with intervention scores")
    if log_level >= 2:
        top_composite_eval[scalar_candidate_cols + intervention_score_cols].to_csv(
                config.OUTPUT_ROOT / "top_composite_candidates.csv",
                index=False,
            )
    # if want to save whole candidate table including directions for each step
    if log_level >= 3 and step is not None:
        serialize_and_save_direction(top_composite_eval, filename=f"direction_cache/step_{step}")
    return top_composite_eval