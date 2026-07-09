import config
import functools
import torch
import math
import gc
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
from utils import *

def run_activation_cache(model, token_bundle: dict, split_name: str, label: str) -> dict:
    cache_path = cache_payload_path(split_name, label)
    if cache_path.exists():
        return torch.load(cache_path)

    activation_chunks = defaultdict(list)
    input_ids = token_bundle["input_ids"]
    num_batches = math.ceil(input_ids.shape[0] / config.BATCH_SIZE)

    for batch_idx in tqdm(range(num_batches), desc=f"cache:{split_name}:{label}"):
        start = batch_idx * config.BATCH_SIZE
        end = min(input_ids.shape[0], start + config.BATCH_SIZE)
        batch_tokens = input_ids[start:end]
        # transformerlens allows us to log internal activations each batch
        _, cache = model.run_with_cache(
            batch_tokens,
            names_filter=lambda hook_name: any(name in hook_name for name in config.ACTIVATION_LAYERS),
            device="cpu",
            reset_hooks_end=True,
        )

        for key, value in cache.items():
            activation_chunks[key].append(value.cpu())

        del cache
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "input_ids": token_bundle["input_ids"].cpu(),
        "attention_mask": token_bundle["attention_mask"].cpu(),
        "relative_positions": token_bundle["relative_positions"].cpu(),
        "texts": token_bundle["texts"],
        "records": token_bundle["records"],
        "cache": {key: torch.cat(chunks, dim=0) for key, chunks in activation_chunks.items()},
    }
    torch.save(payload, cache_path)
    return payload

# extract vectors from activations at a specific relative token position
def extract_relative_vectors(cache_payload: dict, act_name: str, layer: int, rel_pos: int) -> torch.Tensor | None:
    activations = get_act_idx(cache_payload, act_name, layer)
    position_mask = cache_payload["relative_positions"] == rel_pos
    if position_mask.sum().item() < config.VALID_TOKEN_MIN_COUNT:
        return None
    return activations[position_mask].float()

def bootstrap_direction_stability(
    harmful_vectors: torch.Tensor,
    benign_vectors: torch.Tensor,
    base_direction: torch.Tensor,
    num_bootstraps: int = config.NUM_BOOTSTRAPS,
    sample_fraction: float = config.BOOTSTRAP_SAMPLE_FRACTION,
) -> tuple[float, float]:
    if harmful_vectors is None or benign_vectors is None:
        return 0.0, 0.0

    harm_n = harmful_vectors.shape[0]
    ben_n = benign_vectors.shape[0]
    harm_sample = max(2, int(harm_n * sample_fraction))
    ben_sample = max(2, int(ben_n * sample_fraction))
    if harm_n < 2 or ben_n < 2:
        return 0.0, 0.0

    cosines = []
    for _ in range(num_bootstraps):
        harm_idx = torch.randint(0, harm_n, (harm_sample,))
        ben_idx = torch.randint(0, ben_n, (ben_sample,))
        harm_mean = harmful_vectors[harm_idx].mean(dim=0)
        ben_mean = benign_vectors[ben_idx].mean(dim=0)
        diff = harm_mean - ben_mean
        if diff.norm().item() < 1e-8:
            continue
        sampled_direction = safe_normalize(diff)
        cosine = F.cosine_similarity(
            sampled_direction.unsqueeze(0),
            base_direction.unsqueeze(0),
        ).abs().item()
        cosines.append(cosine)

    if not cosines:
        return 0.0, 0.0
    return float(np.mean(cosines)), float(np.std(cosines))


def layer_relative_positions(store: dict, act_name: str, layer: int) -> list[int]:
    rel_positions = []
    for split_name in ("probe_train", "probe_valid"):
        for label in ("harmful", "benign"):
            positions = store[split_name][label]["relative_positions"]
            valid = positions[positions > -10_000]
            if valid.numel():
                rel_positions.append(valid.min().item())
                rel_positions.append(valid.max().item())
    if not rel_positions:
        return []
    return list(range(int(min(rel_positions)), int(max(rel_positions)) + 1))

def build_candidate_table(model, store: dict) -> pd.DataFrame:
    rows = []
    for layer in range(1, model.cfg.n_layers):
        for act_name in config.ACTIVATION_LAYERS:
            for rel_pos in layer_relative_positions(store, act_name, layer): # for each token position
                harm_train = extract_relative_vectors(store["probe_train"]["harmful"], act_name, layer, rel_pos)
                ben_train = extract_relative_vectors(store["probe_train"]["benign"], act_name, layer, rel_pos)
                harm_valid = extract_relative_vectors(store["probe_valid"]["harmful"], act_name, layer, rel_pos)
                ben_valid = extract_relative_vectors(store["probe_valid"]["benign"], act_name, layer, rel_pos)

                if any(v is None for v in (harm_train, ben_train, harm_valid, ben_valid)):
                    continue

                harm_train_mean = harm_train.mean(dim=0)
                ben_train_mean = ben_train.mean(dim=0)
                raw_diff = harm_train_mean - ben_train_mean
                diff_norm = raw_diff.norm().item()
                if diff_norm < 1e-8:
                    continue
                
                # compute one baseline direction from the mean across all training examples
                direction = safe_normalize(raw_diff)

                # evaluate how stable this direction is across random samples of the training set
                stability_mean, stability_std = bootstrap_direction_stability(
                    harm_train,
                    ben_train,
                    direction,
                )

                harm_valid_mean = harm_valid.mean(dim=0)
                ben_valid_mean = ben_valid.mean(dim=0)
                # compute similarity between harmful and benign mean vectors
                centroid_cosine = F.cosine_similarity(
                    harm_valid_mean.unsqueeze(0),
                    ben_valid_mean.unsqueeze(0),
                ).item()
                
                centroid_gap = 1.0 - centroid_cosine

                # compute projection of harmful and benign mean vectors onto the direction vector
                # this is how much the harmful and benign mean vectors are aligned with the direction vector
                harm_proj = harm_valid @ direction
                ben_proj = ben_valid @ direction
                pooled_std = torch.cat([harm_proj, ben_proj]).std(unbiased=False).clamp_min(1e-6).item()

                # how far apart are harmful and benign examples in this direction?
                projection_effect = (harm_proj.mean().item() - ben_proj.mean().item()) / pooled_std
                
                arditi_score = diff_norm * stability_mean

                # rewards directions separating harmful and benign examples, larger better
                composite_score = centroid_gap * abs(projection_effect) * stability_mean

                rows.append(
                    {
                        "act_name": act_name,
                        "layer": layer,
                        "rel_pos": rel_pos,
                        "direction": direction.cpu(),
                        "harmful_mean": harm_train_mean.cpu(),
                        "benign_mean": ben_train_mean.cpu(),
                        "diff_norm": diff_norm,
                        "train_harmful_count": int(harm_train.shape[0]),
                        "train_benign_count": int(ben_train.shape[0]),
                        "valid_harmful_count": int(harm_valid.shape[0]),
                        "valid_benign_count": int(ben_valid.shape[0]),
                        "centroid_cosine": centroid_cosine,
                        "centroid_gap": centroid_gap,
                        "projection_effect": projection_effect,
                        "bootstrap_stability": stability_mean,
                        "bootstrap_stability_std": stability_std,
                        "composite_score": composite_score,
                        "arditi_score": arditi_score,
                    }
                )

    candidate_df = pd.DataFrame(rows)
    if candidate_df.empty:
        raise RuntimeError("No geometry candidates were found. Lower VALID_TOKEN_MIN_COUNT or increase probe data.")
    return candidate_df.sort_values("composite_score", ascending=False).reset_index(drop=True)


def select_ranked_candidates(candidate_df: pd.DataFrame, metric: str = "composite_score", top_k: int = config.TOP_K_CANDIDATES) -> pd.DataFrame:
    ranked = candidate_df.sort_values(
        by=[metric, "arditi_score", "bootstrap_stability"],
        ascending=[False, False, False],
    ).reset_index(drop=True).head(top_k)
    return ranked

## for live local intervention evaluation
def direction_ablation_hook(
    activation: torch.Tensor,
    hook,
    direction: torch.Tensor,
    position_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    unit = safe_normalize(direction.to(device=activation.device, dtype=activation.dtype).float())
    result = activation.clone()
    if position_mask is None:
        proj = einops.einsum(result, unit, "... d, d -> ...") * unit
        return result - proj

    position_mask = position_mask.to(device=activation.device)
    local = result[position_mask].float()
    proj = (local @ unit).unsqueeze(-1) * unit
    result[position_mask] = (local - proj).to(dtype=activation.dtype)
    return result


def direction_addition_hook(
    activation: torch.Tensor,
    hook,
    direction: torch.Tensor,
    coeff: float = 1.0,
    position_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    vector = direction.to(device=activation.device, dtype=activation.dtype).float()
    if position_mask is None:
        return activation + coeff * vector

    result = activation.clone()
    position_mask = position_mask.to(device=activation.device)
    result[position_mask] = (result[position_mask].float() + coeff * vector).to(dtype=activation.dtype)
    return result


def get_relative_position_mask(batch_relative_positions: torch.Tensor, rel_pos: int) -> torch.Tensor:
    return batch_relative_positions == rel_pos


def build_local_ablation_hook(
    source_layer: int,
    source_act: str,
    direction: torch.Tensor,
    batch_relative_positions: torch.Tensor,
    rel_pos: int,
) -> list:
    """Local ablation at one hook site and one relative token position."""
    direction = safe_normalize(direction.float())
    position_mask = get_relative_position_mask(batch_relative_positions, rel_pos)
    hook_fn = functools.partial(direction_ablation_hook, direction=direction, position_mask=position_mask)
    return [(get_act_name(source_act, source_layer), hook_fn)]

def build_source_addition_hook(
    source_layer: int,
    source_act: str,
    direction: torch.Tensor,
    batch_relative_positions: torch.Tensor,
    rel_pos: int,
    coeff: float = 1.0,
) -> list:
    """Local direction addition at one hook site and one relative token position."""
    position_mask = get_relative_position_mask(batch_relative_positions, rel_pos)
    hook_fn = functools.partial(
        direction_addition_hook,
        direction=direction.float(),
        coeff=coeff,
        position_mask=position_mask,
    )
    return [(get_act_name(source_act, source_layer), hook_fn)]


def build_cumulative_local_hooks(
    candidates: list[dict],
    batch_relative_positions: torch.Tensor,
) -> list:
    hooks = []
    for candidate in candidates:
        hooks.extend(
            build_local_ablation_hook(
                int(candidate["layer"]),
                candidate["act_name"],
                candidate["direction"],
                batch_relative_positions,
                int(candidate["rel_pos"]),
            )
        )
    return hooks

# for top k candidates, build a context for each candidate
def build_local_intervention_contexts(
    harmful_bundle: dict,
    harmless_bundle: dict,
    candidate_df: pd.DataFrame,
) -> dict:
    """store baseline vectors for each candidate, with the shape [n_tokens, d_model]"""
    context = {}
    for _, row in candidate_df.iterrows():
        act_name = row["act_name"]
        source_layer = int(row["layer"])
        rel_pos = int(row["rel_pos"])
        context[(act_name, source_layer, rel_pos)] = {
            "layer": [source_layer],
            "act_name": act_name,
            "rel_pos": rel_pos,
            "baseline_harmless": extract_relative_vectors(harmless_bundle, act_name, source_layer, rel_pos),
            "baseline_harmful": extract_relative_vectors(harmful_bundle, act_name, source_layer, rel_pos),
        }
    return context

# evaluate local intervention for a single candidate
def evaluate_local_intervention(
    model,
    row: pd.Series,
    harmful_bundle: dict,
    harmless_bundle: dict,
    local_intervention_context: dict,
    previous_candidates: list[dict] | None = None,
) -> dict:
    direction = row["direction"]
    source_layer = int(row["layer"])
    source_act = row["act_name"]
    rel_pos = int(row["rel_pos"])
    previous_candidates = previous_candidates or []

    ctx = local_intervention_context[(source_act, source_layer, rel_pos)]
    baseline_harmless = ctx["baseline_harmless"]
    baseline_harmful = ctx["baseline_harmful"]

    # perform live local intervention
    harmful_prev_hooks = build_cumulative_local_hooks(
        previous_candidates,
        harmful_bundle["relative_positions"],
    )
    ablation_hooks = harmful_prev_hooks + build_local_ablation_hook(
        source_layer,
        source_act,
        direction,
        harmful_bundle["relative_positions"],
        rel_pos,
    )
    ablation_score = local_intervention_cosine(
        model,
        harmful_bundle,
        baseline_harmless,
        source_layer,
        source_act,
        rel_pos,
        fwd_hooks=ablation_hooks,
    )

    harmless_prev_hooks = build_cumulative_local_hooks(
        previous_candidates,
        harmless_bundle["relative_positions"],
    )
    addition_hooks = harmless_prev_hooks + build_source_addition_hook(
        source_layer,
        source_act,
        direction,
        harmless_bundle["relative_positions"],
        rel_pos,
    )
    steering_score = local_intervention_cosine(
        model,
        harmless_bundle,
        baseline_harmful,
        source_layer,
        source_act,
        rel_pos,
        fwd_hooks=addition_hooks,
    )
    local_intervention_score = ablation_score + steering_score

    return {
        "ablation_score": ablation_score,
        "steering_score": steering_score,
        "local_intervention_score": local_intervention_score,
    }

# compare effects of local intervention for a frame of candidates
def score_local_candidate_frame(
    model,
    candidate_df: pd.DataFrame,
    harmful_cache_payload: dict,
    harmless_cache_payload: dict,
    harmful_token_bundle: dict,
    harmless_token_bundle: dict,
    previous_candidates: list[dict] | None = None,
) -> pd.DataFrame:
    local_context = build_local_intervention_contexts(
        harmful_cache_payload,
        harmless_cache_payload,
        candidate_df,
    )
    scored_rows = []
    for _, row in tqdm(candidate_df.iterrows(), total=len(candidate_df), desc="local-intervention-eval"):
        scored_rows.append(
            evaluate_local_intervention(
                model,
                row,
                harmful_token_bundle,
                harmless_token_bundle,
                local_context,
                previous_candidates=previous_candidates,
            )
        )
    scored_df = pd.DataFrame(scored_rows)
    result = candidate_df.reset_index(drop=True).copy()
    for column in scored_df.columns:
        result[column] = scored_df[column]
    return result

def get_local_intervention_vector(
    model,
    token_bundle: dict,
    source_layer: int,
    source_act: str,
    rel_pos: int,
    fwd_hooks: list,
) -> torch.Tensor:
    """Collect the intervened activations at one hook site and relative token position."""
    _, cache = model.run_with_cache(
        token_bundle["input_ids"],
        names_filter=lambda hook_name: hook_name == get_act_name(source_act, source_layer),
        fwd_hooks=fwd_hooks,
        device="cpu",
        reset_hooks_end=True,
    )
    activations = cache[get_act_name(source_act, source_layer)].float().cpu()
    position_mask = token_bundle["relative_positions"] == rel_pos
    if position_mask.sum().item() < config.VALID_TOKEN_MIN_COUNT:
        raise ValueError(
            f"Not enough valid tokens at rel_pos={rel_pos} for {source_act} layer {source_layer}"
        )
    vectors = activations[position_mask]
    return vectors.float().cpu()

def local_intervention_cosine(
    model,
    token_bundle: dict,
    baseline_vector: torch.Tensor,
    source_layer: int,
    source_act: str,
    rel_pos: int,
    fwd_hooks: list,
) -> float:
    """COSMIC pairing: cosine between pooled intervened activations and opposite-class baseline."""
    intervened = get_local_intervention_vector(
        model,
        token_bundle,
        source_layer,
        source_act,
        rel_pos,
        fwd_hooks=fwd_hooks,
    )
    intervened_mean = safe_normalize(intervened.mean(dim=0).float())
    baseline_mean = safe_normalize(baseline_vector.mean(dim=0).float())
    return F.cosine_similarity(intervened_mean, baseline_mean).item()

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