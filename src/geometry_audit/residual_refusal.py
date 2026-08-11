import config
import copy
from pathlib import Path
import torch
import pandas as pd
import torch.nn.functional as F
from choose_refusal_dir import (
    select_ranked_candidates,
    build_candidate_table,
    score_candidate_frame,
    build_cumulative_local_hooks,
    build_source_addition_hook,
    get_local_intervention_vector,
    local_intervention_cosine,
)
from utils import get_act_name, safe_normalize, save_single_direction, log_df


def evaluate_offline_steering_potency(
    model,
    row: pd.Series,
    harmful_bundle: dict,
    harmless_bundle: dict,
    previous_candidates: list[dict] | None = None,
) -> float:
    """Cheap causal check for offline-mode candidates: actually ADD the direction to
    harmless-prompt activations and measure (cosine) whether that pushes them toward
    what harmful prompts look like at this same site.

    This is the "steering_score" half of what `local`/`arditi` discovery modes already
    compute (`evaluate_local_intervention` in choose_refusal_dir.py), reused as-is but
    skipping the ablation-side forward pass (not needed to judge steering potency) —
    roughly half the cost. Composite/novelty scores measure whether a direction
    separates harmful/benign activations at read-time; this measures whether *adding*
    it actually causes the model to look more "harmful-like," which is what matters
    for a steering-based teacher.
    """
    direction = row["direction"]
    source_layer = int(row["layer"])
    rel_pos = int(row["rel_pos"])
    act_names = list(row.get("act_names") or config.ACTIVATION_LAYERS)
    previous_candidates = previous_candidates or []

    harmful_prev_hooks = build_cumulative_local_hooks(previous_candidates, harmful_bundle["relative_positions"])
    harmless_prev_hooks = build_cumulative_local_hooks(previous_candidates, harmless_bundle["relative_positions"])

    baseline_harmful = get_local_intervention_vector(
        model, harmful_bundle, source_layer, act_names, rel_pos, fwd_hooks=harmful_prev_hooks,
    )

    addition_hooks = harmless_prev_hooks.copy()
    for act_name in act_names:
        addition_hooks.extend(
            build_source_addition_hook(
                source_layer, act_name, direction, harmless_bundle["relative_positions"], rel_pos,
            )
        )
    return local_intervention_cosine(
        model, harmless_bundle, baseline_harmful, source_layer, act_names, rel_pos, fwd_hooks=addition_hooks,
    )


def compute_span_novelty(
    directions: torch.Tensor,
    previous_directions: list[torch.Tensor] | None,
) -> torch.Tensor:
    """Novelty of each candidate direction relative to the SPAN of all previously
    selected directions (not just the most recent one).

    Residualizing the working store only ablates a chosen direction at its own
    discovered layer, so a near-duplicate concept can still re-emerge one layer
    downstream (residual-stream continuity) and rank highly on composite_score
    alone. This scores geometric redundancy directly: 1.0 = fully orthogonal to
    the previous span (fully novel), 0.0 = fully contained in it (fully redundant).

    `directions` must be unit-normalized rows `[N, d]`.
    """
    if not previous_directions:
        return torch.ones(directions.shape[0])
    prev = torch.stack([d.float().flatten() for d in previous_directions], dim=0)  # [k, d]
    basis, _ = torch.linalg.qr(prev.T, mode="reduced")  # [d, k'] orthonormal
    coeffs = directions.float() @ basis  # [N, k']
    proj = coeffs @ basis.T  # [N, d]
    residual = directions.float() - proj
    return residual.norm(dim=-1).clamp(max=1.0)

def residualize_store(
    store: dict,
    candidate: dict,
    n_layers: int | None = None,
    discovery_mode: str | None = None,
) -> dict:
    updated = copy.deepcopy(store)
    rel_pos = int(candidate["rel_pos"])
    direction = candidate["direction"].float()
    act_names = candidate.get("act_names", config.ACTIVATION_LAYERS)
    discovery_mode = discovery_mode or config.DISCOVERY_MODE

    if discovery_mode == "arditi":
        # Match live Arditi ablation: all layers × all token positions.
        # Direction discovery itself remains site-specific (layer / rel_pos).
        layer_range = range(n_layers)
        use_all_positions = True
    else:
        layer_range = [int(candidate["layer"])]
        use_all_positions = False

    for split_name in ("probe_train", "probe_valid", "probe_test"):
        for label in ("harmful", "benign"):
            payload = updated[split_name][label]
            mask = None if use_all_positions else (payload["relative_positions"] == rel_pos)
            for layer in layer_range:
                for act_name in act_names:
                    hook_name = get_act_name(act_name, layer)
                    if hook_name not in payload["cache"]:
                        continue
                    payload["cache"][hook_name] = ablate_direction(
                        payload["cache"][hook_name],
                        direction,
                        mask,
                    )
    return updated


## residual discovery (offline cache edits)
def ablate_direction(
    vectors: torch.Tensor,
    direction: torch.Tensor,
    position_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project out `direction` from a cached activation tensor.

    If `position_mask` is None, ablate at all positions; otherwise only where mask is True.
    """
    direction = safe_normalize(direction.float())
    result = vectors.clone()
    if position_mask is None:
        flat = result.float().reshape(-1, result.shape[-1])
        coeffs = flat @ direction
        result = (flat - coeffs.unsqueeze(-1) * direction.unsqueeze(0)).reshape_as(result).to(
            dtype=vectors.dtype
        )
        return result

    if not position_mask.any():
        return result

    local_vectors = result[position_mask].float()
    coeffs = local_vectors @ direction
    result[position_mask] = (
        local_vectors - coeffs.unsqueeze(-1) * direction.unsqueeze(0)
    ).to(dtype=vectors.dtype)
    return result

def row_to_candidate(row: pd.Series, discovery_mode: str | None = None) -> dict:
    discovery_mode = discovery_mode or config.DISCOVERY_MODE
    candidate = {
        "discovery_mode": discovery_mode,
        "act_name": row["act_name"],
        "act_names": list(config.ACTIVATION_LAYERS),
        "layer": int(row["layer"]),
        "rel_pos": int(row["rel_pos"]),
        "direction": row["direction"].clone(),
        "centroid_gap": float(row["centroid_gap"]),
        "centroid_cosine": float(row["centroid_cosine"]),
        "bootstrap_stability": float(row["bootstrap_stability"]),
        # Raw (pre-unit-normalization) ||mean(harmful) - mean(benign)|| at this layer/rel_pos.
        # `direction` above is always unit-normalized; this is needed to recover the
        # Arditi-faithful magnitude when steering (see ablation_v2.py::add_subspace).
        "diff_norm": float(row["diff_norm"])
    }
    if discovery_mode == "local":
        candidate["local_intervention_score"] = float(row["local_intervention_score"])
        candidate["ablation_score"] = float(row["ablation_score"])
        candidate["steering_score"] = float(row["steering_score"])
    elif discovery_mode == "arditi":
        candidate["readout_layer"] = int(row["readout_layer"])
        candidate["readout_act"] = row["readout_act"]
        candidate["readout_rel_pos"] = int(row["readout_rel_pos"])
        candidate["ablation_score"] = float(row["ablation_score"])
        candidate["steering_score"] = float(row["steering_score"])
    elif discovery_mode == "offline":
        candidate["composite_score"] = float(row["composite_score"])
        candidate["span_novelty"] = float(row.get("span_novelty", 1.0))
        candidate["steering_potency"] = float(row.get("steering_potency", float("nan")))
        candidate["composite_score_novelty"] = float(
            row.get("composite_score_novelty", row["composite_score"])
        )
    return candidate


def residual_discovery_path() -> Path:
    return config.OUTPUT_ROOT / "residual_discovery.csv"


def discovered_to_summary_df(discovered: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {key: value for key, value in candidate.items() if key != "direction"}
        for candidate in discovered
    )


def save_residual_discovery(discovered: list[dict]) -> pd.DataFrame:
    summary_df = discovered_to_summary_df(discovered)
    summary_df.to_csv(residual_discovery_path(), index=False)
    return summary_df


def load_discovered_summary(resume: int) -> list[dict]:
    if resume <= 0:
        return []
    summary_path = residual_discovery_path()
    if not summary_path.exists():
        raise FileNotFoundError(f"Cannot resume without {summary_path}")
    return pd.read_csv(summary_path).query("step <= @resume").to_dict("records")


def load_saved_direction(path: Path) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    direction = payload["direction"] if isinstance(payload, dict) else payload
    return torch.as_tensor(direction).float().flatten()


def candidate_row_to_dict(row: pd.Series) -> dict:
    direction_path = config.OUTPUT_ROOT / row["direction_path"]
    return {
        "act_name": row["act_name"],
        "act_names": list(config.ACTIVATION_LAYERS),
        "layer": int(row["layer"]),
        "rel_pos": int(row["rel_pos"]),
        "direction": load_saved_direction(direction_path),
    }


def load_discovered_candidates(residual_df: pd.DataFrame | None = None) -> list[dict]:
    if residual_df is None:
        residual_df = pd.read_csv(residual_discovery_path())
    if residual_df.empty:
        return []
    return [candidate_row_to_dict(row) for _, row in residual_df.iterrows()]


def load_discovered_candidates_up_to_step(
    residual_df: pd.DataFrame,
    step: int,
) -> list[dict]:
    subset = residual_df[residual_df["step"] <= step]
    return [candidate_row_to_dict(row) for _, row in subset.iterrows()]


def load_previous_candidates(resume: int) -> list[dict]:
    """Previous directions are stored in residual_discovery.csv, one row per step."""
    if resume <= 0:
        return []
    summary_df = pd.read_csv(residual_discovery_path())
    previous_candidates = []
    for _, row in summary_df[summary_df["step"] <= resume].iterrows():
        previous_candidates.append(candidate_row_to_dict(row))
    return previous_candidates

# includes ranking top k candidates, then scoring local intervention for each candidate
def score_step_candidates(
    model,
    working_store: dict,
    tokenized_splits: dict,
    previous_candidates: list[dict],
    discovery_mode: str | None = None,
) -> pd.DataFrame:
    discovery_mode = discovery_mode or config.DISCOVERY_MODE
    step_candidates = build_candidate_table(model, working_store)

    if discovery_mode == "offline":
        # "local"/"arditi" modes already get a causal (not just geometric) redundancy
        # check downstream via score_candidate_frame's previous-direction-ablated
        # baselines; "offline" mode has no such downstream check, so penalize
        # candidates that are redundant with the SPAN of all previously selected
        # directions directly here (not just the most recently discovered one).
        previous_directions = [c["direction"] for c in previous_candidates]
        directions_matrix = torch.stack(list(step_candidates["direction"]), dim=0)
        novelty = compute_span_novelty(directions_matrix, previous_directions)
        step_candidates = step_candidates.copy()
        step_candidates["span_novelty"] = novelty.tolist()
        # Soften the penalty by NOVELTY_WEIGHT: at 0.0 novelty is ignored entirely
        # (effective_novelty=1), at 1.0 it's the raw span_novelty (current behavior).
        novelty_weight = float(getattr(config, "NOVELTY_WEIGHT", 1.0))
        effective_novelty = 1.0 - novelty_weight * (1.0 - step_candidates["span_novelty"])
        step_candidates["composite_score_novelty"] = (
            step_candidates["composite_score"] * effective_novelty
        )
        select_metric = "composite_score_novelty"
    else:
        select_metric = "composite_score"

    top_candidates = select_ranked_candidates(
        step_candidates,
        metric=select_metric,
        top_k=config.TOP_K_CANDIDATES,
    )
    if discovery_mode == "offline":
        # Shortlist is already small (config.TOP_K_CANDIDATES), so a live per-candidate
        # forward-pass check here is cheap: run the actual causal steering-potency check
        # only on these few candidates, then fold it into the final ranking.
        harmful_bundle = tokenized_splits["probe_test"]["harmful"]
        harmless_bundle = tokenized_splits["probe_test"]["benign"]
        potencies = []
        for _, row in top_candidates.iterrows():
            try:
                potencies.append(
                    evaluate_offline_steering_potency(
                        model, row, harmful_bundle, harmless_bundle, previous_candidates=previous_candidates,
                    )
                )
            except ValueError as exc:
                # probe_test can have fewer/shorter prompts than the probe_train/valid
                # splits build_candidate_table filtered on, so a candidate's rel_pos can
                # still lack enough tokens here (VALID_TOKEN_MIN_COUNT). Don't let one
                # candidate's insufficient test-split sample crash the whole run — treat
                # potency as unknown/neutral (0.0 cosine) rather than skipping ranking.
                print(
                    f"WARNING: steering-potency check failed for layer={int(row['layer'])} "
                    f"rel_pos={int(row['rel_pos'])}: {exc}. Using neutral potency=0.0."
                )
                potencies.append(0.0)
        top_candidates = top_candidates.reset_index(drop=True).copy()
        top_candidates["steering_potency"] = potencies
        # cosine in [-1, 1] -> [0, 1] so a direction with negative/no steering effect
        # can't outrank one with a real effect just by having a higher geometric score.
        potency_weight = (top_candidates["steering_potency"].clip(lower=-1.0, upper=1.0) + 1.0) / 2.0
        top_candidates["composite_score_novelty"] = top_candidates["composite_score_novelty"] * potency_weight
        return top_candidates
    else:
        return score_candidate_frame(
            model,
            top_candidates,
            working_store["probe_test"]["harmful"],
            working_store["probe_test"]["benign"],
            tokenized_splits["probe_test"]["harmful"],
            tokenized_splits["probe_test"]["benign"],
            previous_candidates=previous_candidates,
            discovery_mode=discovery_mode,
        )


def backfill_next_best(discovered: list[dict], step_table: pd.DataFrame) -> None:
    if not discovered:
        return
    # if local_intervention_score is not available, use composite_score(_novelty)
    if "local_intervention_score" not in step_table.columns:
        metric = "composite_score_novelty" if "composite_score_novelty" in step_table.columns else "composite_score"
    else:
        metric = "local_intervention_score"
    next_top = select_ranked_candidates(
        step_table,
        metric=metric,
        top_k=1,
    ).iloc[0]
    previous = discovered[-1]
    previous["next_best_score"] = float(next_top[metric])
    previous["residual_gain_ratio"] = previous["next_best_score"] / max(
        previous[metric], 1e-8
    )


def run_residual_discovery(
    model,
    tokenized_splits,
    store: dict,
    log_level: int = 0,
    resume: int = 0,
    discovery_mode: str | None = None,
    asr_callback=None,
    max_steps: int = config.RESIDUAL_MAX_STEPS,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    discovery_mode = discovery_mode or config.DISCOVERY_MODE
    working_store = copy.deepcopy(store)
    discovered = load_discovered_summary(resume)
    history_tables = []
    previous_candidates = load_previous_candidates(resume)
    previous_direction = previous_candidates[-1]["direction"] if previous_candidates else None
    # make sure store has previous candidates ablated
    for candidate in previous_candidates:
        working_store = residualize_store(
            working_store,
            candidate,
            n_layers=model.cfg.n_layers,
            discovery_mode=discovery_mode,
        )

    for step in range(resume + 1, max_steps + 1):
        print(f"Running step {step} of {max_steps} ({discovery_mode} mode)")
        step_table = score_step_candidates(
            model,
            working_store,
            tokenized_splits,
            previous_candidates,
            discovery_mode=discovery_mode,
        )
        backfill_next_best(discovered, step_table)
        history_tables.append(step_table)

        if log_level >= 2:
            history_dir = config.OUTPUT_ROOT / "residual_history"
            history_dir.mkdir(parents=True, exist_ok=True)
            # drop direction columns, will be saved separately later
            logged_table = step_table.drop(columns=["direction"])
            logged_table.to_csv(history_dir / f"step_{step}.csv", index=False)
        
        select_metric = (
            "composite_score_novelty"
            if discovery_mode == "offline" and "composite_score_novelty" in step_table.columns
            else ("composite_score" if discovery_mode == "offline" else "local_intervention_score")
        )
        top_row = select_ranked_candidates(
            step_table,
            metric=select_metric,
            top_k=1,
        ).iloc[0]
        candidate = row_to_candidate(top_row, discovery_mode=discovery_mode)
        candidate["step"] = step
        candidate["cosine_to_prev"] = 0.0
        candidate["next_best_score"] = float("nan")
        candidate["residual_gain_ratio"] = float("nan")
        if previous_direction is not None:
            candidate["cosine_to_prev"] = F.cosine_similarity(
                candidate["direction"].unsqueeze(0),
                previous_direction.unsqueeze(0),
            ).abs().item()

        direction_path = save_single_direction(
            candidate["direction"],
            f"residual_directions/step_{step}",
        )
        candidate["direction_path"] = str(direction_path.relative_to(config.OUTPUT_ROOT))

        discovered.append(candidate)
        previous_candidates.append(
            {
                "act_name": candidate["act_name"],
                "act_names": candidate["act_names"],
                "layer": candidate["layer"],
                "rel_pos": candidate["rel_pos"],
                "direction": candidate["direction"],
            }
        )

        summary_df = save_residual_discovery(discovered)
        if log_level >= 1:
            log_cols = [
                "step",
                "discovery_mode",
                "act_name",
                "layer",
                "rel_pos",
                "composite_score" if discovery_mode == "offline" else "local_intervention_score",
                "cosine_to_prev",
                "next_best_score",
                "residual_gain_ratio",
            ]
            if discovery_mode == "local":
                log_cols.extend(["ablation_score", "steering_score"])
            elif discovery_mode == "arditi":
                log_cols.extend(["readout_layer", "readout_act", "readout_rel_pos", "ablation_score", "steering_score"])
            elif discovery_mode == "offline":
                log_cols.extend(["span_novelty", "steering_potency", "composite_score_novelty"])
            log_df(
                summary_df,
                log_cols,
                title=f"Residual discovery after step {step}",
            )

        if asr_callback is not None:
            asr_callback(step, summary_df)

        if (
            candidate["composite_score" if discovery_mode == "offline" else "local_intervention_score"] < config.RESIDUAL_SCORE_THRESHOLD
            or candidate["bootstrap_stability"] < config.RESIDUAL_STABILITY_THRESHOLD
        ):
            break

        previous_direction = candidate["direction"]
        working_store = residualize_store(
            working_store,
            candidate,
            n_layers=model.cfg.n_layers,
            discovery_mode=discovery_mode,
        )

    return discovered_to_summary_df(discovered), history_tables
