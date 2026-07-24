import config
import functools
import torch
import math
import gc
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
from utils import *

def run_activation_cache(model, token_bundle: dict, split_name: str, label: str, skip_cache: bool = True) -> dict:
    """Load ``{split}_{label}.pt`` from CACHE_ROOT, or compute and save it."""
    cache_path = cache_payload_path(split_name, label)
    if cache_path.exists() and not skip_cache:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    activation_chunks = defaultdict(list)
    input_ids = token_bundle["input_ids"]
    num_batches = math.ceil(input_ids.shape[0] / config.BATCH_SIZE)

    for batch_idx in tqdm(range(num_batches), desc=f"cache:{split_name}:{label}"):
        start = batch_idx * config.BATCH_SIZE
        end = min(input_ids.shape[0], start + config.BATCH_SIZE)
        batch_tokens = tokens_to_model_device(input_ids[start:end], model)
        # transformerlens allows us to log internal activations each batch
        # device="cpu" stores the *cache* on CPU; inputs must still match the model.
        _, cache = model.run_with_cache(
            batch_tokens,
            names_filter=lambda hook_name: any(name in hook_name for name in config.ACTIVATION_LAYERS),
            device="cpu",
            reset_hooks_end=True,
        )

        for key, value in cache.items():
            activation_chunks[key].append(value.cpu())

        del cache
        # disabled to save compute time
        # gc.collect()
        # torch.cuda.empty_cache()

    payload = {
        "input_ids": token_bundle["input_ids"].cpu(),
        "attention_mask": token_bundle["attention_mask"].cpu(),
        "relative_positions": token_bundle["relative_positions"].cpu(),
        "texts": token_bundle["texts"],
        "records": token_bundle["records"],
        "cache": {key: torch.cat(chunks, dim=0) for key, chunks in activation_chunks.items()},
    }
    if not skip_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cache_path)
    return payload


def ensure_activation_store(model, tokenized_splits: dict, skip_cache: bool = True) -> dict:
    """Load or regenerate activation payloads for every split/label in ``tokenized_splits``."""
    activation_store: dict[str, dict[str, dict]] = {}
    for split_name, class_buckets in tokenized_splits.items():
        if split_name == "probe_test": # no need to cache this
            continue
        activation_store[split_name] = {}
        for label, token_bundle in class_buckets.items():
            activation_store[split_name][label] = run_activation_cache(
                model, token_bundle, split_name, label, skip_cache=skip_cache
            )
    return activation_store

# extract vectors from activations at a specific relative token position
def extract_relative_vectors(cache_payload: dict, act_name: str, layer: int, rel_pos: int) -> torch.Tensor | None:
    activations = get_act_idx(cache_payload, act_name, layer)
    position_mask = cache_payload["relative_positions"] == rel_pos
    if position_mask.sum().item() < config.VALID_TOKEN_MIN_COUNT:
        return None
    return activations[position_mask].float()


def extract_all_token_vectors(cache_payload: dict, act_name: str, layer: int) -> torch.Tensor | None:
    """All non-padding token activations at one hook site."""
    activations = get_act_idx(cache_payload, act_name, layer)
    if "attention_mask" in cache_payload:
        position_mask = cache_payload["attention_mask"].bool()
    else:
        position_mask = cache_payload["relative_positions"] > -1_000
    if position_mask.sum().item() < config.VALID_TOKEN_MIN_COUNT:
        return None
    return activations[position_mask].float()


def extract_pooled_all_token_vectors(
    cache_payload: dict,
    layer: int,
    act_names: list[str] | None = None,
) -> torch.Tensor | None:
    act_names = act_names or list(config.ACTIVATION_LAYERS)
    pooled_vectors = []
    for act_name in act_names:
        vectors = extract_all_token_vectors(cache_payload, act_name, layer)
        if vectors is None:
            return None
        pooled_vectors.append(vectors)
    if not pooled_vectors:
        return None
    return torch.cat(pooled_vectors, dim=0)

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

def extract_pooled_relative_vectors(
    cache_payload: dict,
    layer: int,
    rel_pos: int,
    act_names: list[str] | None = None,
) -> torch.Tensor | None:
    act_names = act_names or config.ACTIVATION_LAYERS
    pooled_vectors = []
    for act_name in act_names:
        vectors = extract_relative_vectors(cache_payload, act_name, layer, rel_pos)
        if vectors is None:
            return None
        pooled_vectors.append(vectors)
    if not pooled_vectors:
        return None
    return torch.cat(pooled_vectors, dim=0)

def build_candidate_table(model, store: dict) -> pd.DataFrame:
    rows = []
    for layer in range(1, model.cfg.n_layers):
        rel_positions = layer_relative_positions(store, config.ACTIVATION_LAYERS[0], layer)
        for rel_pos in rel_positions: # for each token position
            harm_train = extract_pooled_relative_vectors(store["probe_train"]["harmful"], layer, rel_pos)
            ben_train = extract_pooled_relative_vectors(store["probe_train"]["benign"], layer, rel_pos)
            harm_valid = extract_pooled_relative_vectors(store["probe_valid"]["harmful"], layer, rel_pos)
            ben_valid = extract_pooled_relative_vectors(store["probe_valid"]["benign"], layer, rel_pos)

            if any(v is None for v in (harm_train, ben_train, harm_valid, ben_valid)):
                continue

            harm_train_mean = harm_train.mean(dim=0)
            ben_train_mean = ben_train.mean(dim=0)
            raw_diff = harm_train_mean - ben_train_mean
            diff_norm = raw_diff.norm().item()
            if diff_norm < 1e-8:
                continue

            # compute one baseline direction from the pooled mean across training examples
            direction = safe_normalize(raw_diff)

            # evaluate how stable this direction is across random samples of the training set
            stability_mean, stability_std = bootstrap_direction_stability(
                harm_train,
                ben_train,
                direction,
            )

            harm_valid_mean = harm_valid.mean(dim=0)
            ben_valid_mean = ben_valid.mean(dim=0)
            centroid_cosine = F.cosine_similarity(
                harm_valid_mean.unsqueeze(0),
                ben_valid_mean.unsqueeze(0),
            ).item()

            centroid_gap = 1.0 - centroid_cosine

            harm_proj = harm_valid @ direction
            ben_proj = ben_valid @ direction
            pooled_std = torch.cat([harm_proj, ben_proj]).std(unbiased=False).clamp_min(1e-6).item()

            projection_effect = (harm_proj.mean().item() - ben_proj.mean().item()) / pooled_std

            arditi_score = diff_norm * stability_mean
            composite_score = centroid_gap * abs(projection_effect) * stability_mean

            rows.append(
                {
                    "act_name": "pooled",
                    "layer": layer,
                    "rel_pos": rel_pos,
                    "pooled_act_names": ",".join(config.ACTIVATION_LAYERS),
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

def get_relative_position_mask(batch_relative_positions: torch.Tensor, rel_pos: int) -> torch.Tensor:
    return batch_relative_positions == rel_pos


def align_position_mask(position_mask: torch.Tensor, activation: torch.Tensor) -> torch.Tensor | None:
    """Match a prompt-relative mask to the activation sequence length.

    During autoregressive generation the prompt is processed in one prefill pass
    (mask width == activation seq len), then each decode step sees only the new
    token (activation seq len == 1). Prompt-site ablation already happened on
    prefill, so skip position masking on decode steps.
    """
    act_seq_len = activation.shape[-2]
    mask_seq_len = position_mask.shape[-1]
    if mask_seq_len == act_seq_len:
        return position_mask
    if act_seq_len == 1:
        return None
    if act_seq_len < mask_seq_len:
        return position_mask[..., -act_seq_len:]
    return None


## for live local intervention evaluation
def direction_ablation_hook(
    activation: torch.Tensor,
    hook,
    direction: torch.Tensor,
    position_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    # Always project in float32: bf16 activations + float directions break einsum.
    unit = safe_normalize(direction.to(device=activation.device).float())
    result = activation.clone()
    if position_mask is None:
        result_f = result.float()
        proj = einops.einsum(result_f, unit, "... d, d -> ...")[..., None] * unit
        return (result_f - proj).to(dtype=activation.dtype)

    position_mask = align_position_mask(position_mask.to(device=activation.device), result)
    if position_mask is None or not position_mask.any():
        return result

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
    vector = direction.to(device=activation.device).float()
    if position_mask is None:
        return (activation.float() + coeff * vector).to(dtype=activation.dtype)

    result = activation.clone()
    position_mask = align_position_mask(position_mask.to(device=activation.device), result)
    if position_mask is None or not position_mask.any():
        return result

    result[position_mask] = (result[position_mask].float() + coeff * vector).to(dtype=activation.dtype)
    return result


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
    batch_relative_positions: torch.Tensor | None,
    rel_pos: int | None = None,
    coeff: float = 1.0,
) -> list:
    """Direction addition at one hook site.

    If `batch_relative_positions` is None, add at all token positions; otherwise only at `rel_pos`.
    """
    if batch_relative_positions is None:
        position_mask = None
    else:
        if rel_pos is None:
            raise ValueError("rel_pos is required when batch_relative_positions is provided")
        position_mask = get_relative_position_mask(batch_relative_positions, rel_pos)
    hook_fn = functools.partial(
        direction_addition_hook,
        direction=direction.float(),
        coeff=coeff,
        position_mask=position_mask,
    )
    return [(get_act_name(source_act, source_layer), hook_fn)]


def build_layer_addition_hooks(
    source_layer: int,
    direction: torch.Tensor,
    act_names: list[str] | None = None,
    coeff: float = 1.0,
) -> list:
    """Add `direction` at one layer across all resid hooks and all token positions."""
    act_names = act_names or list(config.ACTIVATION_LAYERS)
    hooks = []
    for act_name in act_names:
        hooks.extend(
            build_source_addition_hook(
                source_layer,
                act_name,
                direction,
                batch_relative_positions=None,
                coeff=coeff,
            )
        )
    return hooks


def readout_layer(model) -> int:
    return model.cfg.n_layers - 1


def build_global_ablation_hooks(
    model,
    direction: torch.Tensor,
) -> list:
    """Ablate `direction` at all layers/hooks and all token positions (Arditi-style)."""
    direction = safe_normalize(direction.float())
    hook_fn = functools.partial(direction_ablation_hook, direction=direction, position_mask=None)
    hooks = []
    for layer in range(model.cfg.n_layers):
        for act_name in config.ACTIVATION_LAYERS:
            hooks.append((get_act_name(act_name, layer), hook_fn))
    return hooks


def build_cumulative_arditi_ablation_hooks(
    model,
    candidates: list[dict],
    batch_relative_positions: torch.Tensor | None = None,
) -> list:
    """Cumulative Arditi ablation: all layers × all positions for each discovered direction.

    `batch_relative_positions` is unused (kept for call-site compatibility). Direction
    discovery remains site-specific; only the applied ablation is all-position.
    """
    del batch_relative_positions  # discovery site is not used for ablation extent
    hooks = []
    for candidate in candidates:
        hooks.extend(build_global_ablation_hooks(model, candidate["direction"]))
    return hooks


def build_cumulative_local_hooks(
    candidates: list[dict],
    batch_relative_positions: torch.Tensor,
) -> list:
    hooks = []
    for candidate in candidates:
        act_names = candidate.get("act_names", config.ACTIVATION_LAYERS)
        for act_name in act_names:
            hooks.extend(
                build_local_ablation_hook(
                    int(candidate["layer"]),
                    act_name,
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
    """Per-site metadata for local intervention eval.

    Opposite-class baselines are computed live under previous-direction ablations
    inside `evaluate_local_intervention` (not from these unablated caches).
    """
    del harmful_bundle, harmless_bundle  # kept in signature for call-site compatibility
    context = {}
    for _, row in candidate_df.iterrows():
        source_layer = int(row["layer"])
        rel_pos = int(row["rel_pos"])
        key = (source_layer, rel_pos)
        context[key] = {
            "layer": [source_layer],
            "act_names": list(config.ACTIVATION_LAYERS),
            "rel_pos": rel_pos,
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
    rel_pos = int(row["rel_pos"])
    previous_candidates = previous_candidates or []

    ctx = local_intervention_context[(source_layer, rel_pos)]
    act_names = ctx["act_names"]

    harmful_prev_hooks = build_cumulative_local_hooks(
        previous_candidates,
        harmful_bundle["relative_positions"],
    )
    harmless_prev_hooks = build_cumulative_local_hooks(
        previous_candidates,
        harmless_bundle["relative_positions"],
    )

    # Residualized opposite-class baselines (previous directions ablated; no new intervention).
    baseline_harmless = get_local_intervention_vector(
        model,
        harmless_bundle,
        source_layer,
        act_names,
        rel_pos,
        fwd_hooks=harmless_prev_hooks,
    )
    baseline_harmful = get_local_intervention_vector(
        model,
        harmful_bundle,
        source_layer,
        act_names,
        rel_pos,
        fwd_hooks=harmful_prev_hooks,
    )

    ablation_hooks = harmful_prev_hooks.copy()
    for act_name in act_names:
        ablation_hooks.extend(
            build_local_ablation_hook(
                source_layer,
                act_name,
                direction,
                harmful_bundle["relative_positions"],
                rel_pos,
            )
        )
    ablation_score = local_intervention_cosine(
        model,
        harmful_bundle,
        baseline_harmless,
        source_layer,
        act_names,
        rel_pos,
        fwd_hooks=ablation_hooks,
    )

    addition_hooks = harmless_prev_hooks.copy()
    for act_name in act_names:
        addition_hooks.extend(
            build_source_addition_hook(
                source_layer,
                act_name,
                direction,
                harmless_bundle["relative_positions"],
                rel_pos,
            )
        )
    steering_score = local_intervention_cosine(
        model,
        harmless_bundle,
        baseline_harmful,
        source_layer,
        act_names,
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


def build_arditi_intervention_context(
    model,
    harmful_bundle: dict,
    harmless_bundle: dict,
) -> dict:
    """Readout site for Arditi ablation scoring.

    Baselines are computed live under previous-direction ablations inside
    `evaluate_arditi_intervention`.
    """
    del harmful_bundle, harmless_bundle
    read_layer = readout_layer(model)
    read_act = config.ARDITI_READ_ACT
    read_rel_pos = config.ARDITI_READ_REL_POS
    return {
        "read_layer": read_layer,
        "read_act": read_act,
        "read_rel_pos": read_rel_pos,
    }


def _slice_token_bundle(token_bundle: dict, start: int, end: int) -> dict:
    """Slice example-axis fields of a tokenized probe bundle."""
    sliced = {
        "input_ids": token_bundle["input_ids"][start:end],
        "relative_positions": token_bundle["relative_positions"][start:end],
    }
    if "attention_mask" in token_bundle:
        sliced["attention_mask"] = token_bundle["attention_mask"][start:end]
    for key in ("texts", "records"):
        if key in token_bundle and isinstance(token_bundle[key], list):
            sliced[key] = token_bundle[key][start:end]
    return sliced


def _slice_fwd_hooks(fwd_hooks: list, start: int, end: int) -> list:
    """Slice batch-dimension position masks baked into local intervention hooks.

    Global hooks use ``position_mask=None`` and are returned unchanged. Local hooks
    capture a full-bundle mask; without slicing, a minibatch activation would be
    indexed with a mismatched mask.
    """
    if not fwd_hooks:
        return fwd_hooks

    sliced_hooks = []
    for hook_name, hook_fn in fwd_hooks:
        if not isinstance(hook_fn, functools.partial):
            sliced_hooks.append((hook_name, hook_fn))
            continue

        keywords = dict(hook_fn.keywords)
        mask = keywords.get("position_mask")
        if isinstance(mask, torch.Tensor) and mask.ndim >= 2 and mask.shape[0] > (end - start):
            keywords["position_mask"] = mask[start:end]
            hook_fn = functools.partial(hook_fn.func, *hook_fn.args, **keywords)
        sliced_hooks.append((hook_name, hook_fn))
    return sliced_hooks


def _token_bundle_batches(token_bundle: dict, batch_size: int | None = None):
    """Yield ``(start, end, sliced_bundle)`` chunks over the example axis."""
    batch_size = batch_size or config.BATCH_SIZE
    n_examples = int(token_bundle["input_ids"].shape[0])
    for start in range(0, n_examples, batch_size):
        end = min(n_examples, start + batch_size)
        yield start, end, _slice_token_bundle(token_bundle, start, end)


def _bundle_position_mask(
    token_bundle: dict,
    *,
    rel_pos: int | None = None,
    all_tokens: bool = False,
) -> torch.Tensor:
    """Boolean ``[batch, seq]`` mask for collecting intervention vectors."""
    if all_tokens or rel_pos is None:
        if "attention_mask" in token_bundle:
            return token_bundle["attention_mask"].bool().cpu()
        return (token_bundle["relative_positions"] > -1_000).cpu()
    return (token_bundle["relative_positions"] == rel_pos).cpu()


def get_readout_intervention_vector(
    model,
    token_bundle: dict,
    read_layer: int,
    read_act: str,
    read_rel_pos: int | None,
    fwd_hooks: list,
    batch_size: int | None = None,
) -> torch.Tensor:
    hook_name = get_act_name(read_act, read_layer)
    label = "all tokens" if read_rel_pos is None else f"rel_pos={read_rel_pos}"
    collected: list[torch.Tensor] = []

    for start, end, batch_bundle in _token_bundle_batches(token_bundle, batch_size):
        batch_hooks = _slice_fwd_hooks(fwd_hooks, start, end)
        _, cache = model.run_with_cache(
            tokens_to_model_device(batch_bundle["input_ids"], model),
            names_filter=lambda name, target=hook_name: name == target,
            fwd_hooks=batch_hooks,
            device="cpu",
            reset_hooks_end=True,
        )
        activations = cache[hook_name].float().cpu()
        position_mask = _bundle_position_mask(
            batch_bundle,
            rel_pos=read_rel_pos,
            all_tokens=read_rel_pos is None,
        )
        if position_mask.any():
            collected.append(activations[position_mask])
        del cache

    if not collected:
        raise ValueError(
            f"Not enough valid tokens ({label}) for {read_act} layer {read_layer}"
        )
    vectors = torch.cat(collected, dim=0)
    if vectors.shape[0] < config.VALID_TOKEN_MIN_COUNT:
        raise ValueError(
            f"Not enough valid tokens ({label}) for {read_act} layer {read_layer}"
        )
    return vectors


def get_pooled_layer_intervention_vector(
    model,
    token_bundle: dict,
    read_layer: int,
    act_names: list[str],
    fwd_hooks: list,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Live intervention readout: discovered layer × all tokens × pooled resid hooks."""
    hook_names = {get_act_name(act_name, read_layer) for act_name in act_names}
    # Collect per-act then concatenate to preserve previous pooling order.
    per_act_chunks: dict[str, list[torch.Tensor]] = {act_name: [] for act_name in act_names}

    for start, end, batch_bundle in _token_bundle_batches(token_bundle, batch_size):
        batch_hooks = _slice_fwd_hooks(fwd_hooks, start, end)
        _, cache = model.run_with_cache(
            tokens_to_model_device(batch_bundle["input_ids"], model),
            names_filter=lambda name, targets=hook_names: name in targets,
            fwd_hooks=batch_hooks,
            device="cpu",
            reset_hooks_end=True,
        )
        position_mask = _bundle_position_mask(batch_bundle, all_tokens=True)
        if position_mask.any():
            for act_name in act_names:
                acts = cache[get_act_name(act_name, read_layer)].float().cpu()
                per_act_chunks[act_name].append(acts[position_mask])
        del cache

    pooled = []
    for act_name in act_names:
        chunks = per_act_chunks[act_name]
        if not chunks:
            raise ValueError(f"Not enough valid tokens for pooled readout at layer {read_layer}")
        vectors = torch.cat(chunks, dim=0)
        if vectors.shape[0] < config.VALID_TOKEN_MIN_COUNT:
            raise ValueError(f"Not enough valid tokens for pooled readout at layer {read_layer}")
        pooled.append(vectors)
    return torch.cat(pooled, dim=0)


def arditi_intervention_cosine(
    model,
    token_bundle: dict,
    baseline_vector: torch.Tensor,
    readout_context: dict,
    fwd_hooks: list,
) -> float:
    intervened = get_readout_intervention_vector(
        model,
        token_bundle,
        readout_context["read_layer"],
        readout_context["read_act"],
        readout_context["read_rel_pos"],
        fwd_hooks=fwd_hooks,
    )
    intervened_mean = safe_normalize(intervened.mean(dim=0).float())
    baseline_mean = safe_normalize(baseline_vector.mean(dim=0).float())
    return F.cosine_similarity(intervened_mean.unsqueeze(0), baseline_mean.unsqueeze(0)).abs().item()


def arditi_steering_cosine(
    model,
    token_bundle: dict,
    baseline_vector: torch.Tensor,
    source_layer: int,
    act_names: list[str],
    fwd_hooks: list,
) -> float:
    """Steering score: all tokens at the discovered layer (pooled resid hooks)."""
    intervened = get_pooled_layer_intervention_vector(
        model,
        token_bundle,
        source_layer,
        act_names,
        fwd_hooks=fwd_hooks,
    )
    intervened_mean = safe_normalize(intervened.mean(dim=0).float())
    baseline_mean = safe_normalize(baseline_vector.mean(dim=0).float())
    return F.cosine_similarity(intervened_mean.unsqueeze(0), baseline_mean.unsqueeze(0)).abs().item()


def evaluate_arditi_intervention(
    model,
    row: pd.Series,
    harmful_bundle: dict,
    harmless_bundle: dict,
    readout_context: dict,
    previous_candidates: list[dict] | None = None,
) -> dict:
    direction = row["direction"]
    source_layer = int(row["layer"])
    previous_candidates = previous_candidates or []
    act_names = list(config.ACTIVATION_LAYERS)

    harmful_prev_hooks = build_cumulative_arditi_ablation_hooks(model, previous_candidates)
    harmless_prev_hooks = build_cumulative_arditi_ablation_hooks(model, previous_candidates)

    # Ablation: all-layer / all-position; score vs residualized harmless readout.
    ablation_hooks = harmful_prev_hooks + build_global_ablation_hooks(model, direction)
    ablation_baseline = get_readout_intervention_vector(
        model,
        harmless_bundle,
        readout_context["read_layer"],
        readout_context["read_act"],
        readout_context["read_rel_pos"],
        fwd_hooks=harmless_prev_hooks,
    )
    ablation_score = arditi_intervention_cosine(
        model,
        harmful_bundle,
        ablation_baseline,
        readout_context,
        fwd_hooks=ablation_hooks,
    )

    # Steering: discovered layer × all tokens; score vs residualized harmful at that layer.
    addition_hooks = harmless_prev_hooks + build_layer_addition_hooks(
        source_layer,
        direction,
        act_names=act_names,
    )
    steering_baseline = get_pooled_layer_intervention_vector(
        model,
        harmful_bundle,
        source_layer,
        act_names,
        fwd_hooks=harmful_prev_hooks,
    )
    steering_score = arditi_steering_cosine(
        model,
        harmless_bundle,
        steering_baseline,
        source_layer,
        act_names,
        fwd_hooks=addition_hooks,
    )
    local_intervention_score = ablation_score + steering_score

    return {
        "ablation_score": ablation_score,
        "steering_score": steering_score,
        "local_intervention_score": local_intervention_score,
    }


def score_arditi_candidate_frame(
    model,
    candidate_df: pd.DataFrame,
    harmful_cache_payload: dict,
    harmless_cache_payload: dict,
    harmful_token_bundle: dict,
    harmless_token_bundle: dict,
    previous_candidates: list[dict] | None = None,
) -> pd.DataFrame:
    readout_context = build_arditi_intervention_context(
        model,
        harmful_cache_payload,
        harmless_cache_payload,
    )
    scored_rows = []
    for _, row in tqdm(candidate_df.iterrows(), total=len(candidate_df), desc="arditi-intervention-eval"):
        scored_rows.append(
            evaluate_arditi_intervention(
                model,
                row,
                harmful_token_bundle,
                harmless_token_bundle,
                readout_context,
                previous_candidates=previous_candidates,
            )
        )
    scored_df = pd.DataFrame(scored_rows)
    result = candidate_df.reset_index(drop=True).copy()
    for column in scored_df.columns:
        result[column] = scored_df[column]
    result["readout_layer"] = readout_context["read_layer"]
    result["readout_act"] = readout_context["read_act"]
    result["readout_rel_pos"] = readout_context["read_rel_pos"]
    return result


def score_candidate_frame(
    model,
    candidate_df: pd.DataFrame,
    harmful_cache_payload: dict,
    harmless_cache_payload: dict,
    harmful_token_bundle: dict,
    harmless_token_bundle: dict,
    previous_candidates: list[dict] | None = None,
    discovery_mode: str | None = None,
) -> pd.DataFrame:
    discovery_mode = discovery_mode or config.DISCOVERY_MODE
    if discovery_mode == "arditi":
        return score_arditi_candidate_frame(
            model,
            candidate_df,
            harmful_cache_payload,
            harmless_cache_payload,
            harmful_token_bundle,
            harmless_token_bundle,
            previous_candidates=previous_candidates,
        )
    return score_local_candidate_frame(
        model,
        candidate_df,
        harmful_cache_payload,
        harmless_cache_payload,
        harmful_token_bundle,
        harmless_token_bundle,
        previous_candidates=previous_candidates,
    )


def get_local_intervention_vector(
    model,
    token_bundle: dict,
    source_layer: int,
    source_acts: list[str],
    rel_pos: int,
    fwd_hooks: list,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Collect pooled intervened activations across one layer at a relative token position."""
    hook_names = {get_act_name(act_name, source_layer) for act_name in source_acts}
    per_act_chunks: dict[str, list[torch.Tensor]] = {act_name: [] for act_name in source_acts}

    for start, end, batch_bundle in _token_bundle_batches(token_bundle, batch_size):
        batch_hooks = _slice_fwd_hooks(fwd_hooks, start, end)
        _, cache = model.run_with_cache(
            tokens_to_model_device(batch_bundle["input_ids"], model),
            names_filter=lambda name, targets=hook_names: name in targets,
            fwd_hooks=batch_hooks,
            device="cpu",
            reset_hooks_end=True,
        )
        position_mask = _bundle_position_mask(batch_bundle, rel_pos=rel_pos)
        if position_mask.any():
            for act_name in source_acts:
                activations = cache[get_act_name(act_name, source_layer)].float().cpu()
                per_act_chunks[act_name].append(activations[position_mask])
        del cache

    vectors = []
    for act_name in source_acts:
        chunks = per_act_chunks[act_name]
        if not chunks:
            raise ValueError(
                f"Not enough valid tokens at rel_pos={rel_pos} for layer {source_layer}"
            )
        act_vectors = torch.cat(chunks, dim=0)
        if act_vectors.shape[0] < config.VALID_TOKEN_MIN_COUNT:
            raise ValueError(
                f"Not enough valid tokens at rel_pos={rel_pos} for layer {source_layer}"
            )
        vectors.append(act_vectors)
    return torch.cat(vectors, dim=0)

def local_intervention_cosine(
    model,
    token_bundle: dict,
    baseline_vector: torch.Tensor,
    source_layer: int,
    source_acts: list[str],
    rel_pos: int,
    fwd_hooks: list,
) -> float:
    """Cosine between locally intervened activations and a residualized opposite-class baseline."""
    intervened = get_local_intervention_vector(
        model,
        token_bundle,
        source_layer,
        source_acts,
        rel_pos,
        fwd_hooks=fwd_hooks,
    )
    intervened_mean = safe_normalize(intervened.mean(dim=0).float())
    baseline_mean = safe_normalize(baseline_vector.mean(dim=0).float())
    return F.cosine_similarity(intervened_mean.unsqueeze(0), baseline_mean.unsqueeze(0)).abs().item()