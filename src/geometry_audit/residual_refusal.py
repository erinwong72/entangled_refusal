import config
import copy
import torch
import pandas as pd
import torch.nn.functional as F
from choose_refusal_dir import select_ranked_candidates, build_candidate_table, score_local_candidate_frame
from utils import get_act_name, safe_normalize, save_single_direction

def residualize_store(store: dict, candidate: dict) -> dict:
    updated = copy.deepcopy(store)
    hook_name = get_act_name(candidate["act_name"], int(candidate["layer"]))
    rel_pos = int(candidate["rel_pos"])
    direction = candidate["direction"].float()

    for split_name in ("probe_train", "probe_valid", "probe_test"):
        for label in ("harmful", "benign"):
            payload = updated[split_name][label]
            mask = payload["relative_positions"] == rel_pos
            payload["cache"][hook_name] = ablate_direction(
                payload["cache"][hook_name],
                direction,
                mask,
            )
    return updated

## residual discovery (offline cache edits — local site only)
def ablate_direction(
    vectors: torch.Tensor,
    direction: torch.Tensor,
    position_mask: torch.Tensor,
) -> torch.Tensor:
    """Project out `direction` only at masked positions in a cached activation tensor."""
    if not position_mask.any():
        return vectors

    direction = safe_normalize(direction.float())
    result = vectors.clone()
    local_vectors = result[position_mask].float()
    coeffs = local_vectors @ direction
    result[position_mask] = (
        local_vectors - coeffs.unsqueeze(-1) * direction.unsqueeze(0)
    ).to(dtype=vectors.dtype)
    return result

def row_to_candidate(row: pd.Series) -> dict:
    return {
        "act_name": row["act_name"],
        "layer": int(row["layer"]),
        "rel_pos": int(row["rel_pos"]),
        "direction": row["direction"].clone(),
        "local_intervention_score": float(row["local_intervention_score"]),
        "ablation_score": float(row["ablation_score"]),
        "steering_score": float(row["steering_score"]),
        "centroid_gap": float(row["centroid_gap"]),
        "centroid_cosine": float(row["centroid_cosine"]),
        "bootstrap_stability": float(row["bootstrap_stability"]),
    }


def load_previous_candidates(resume: int) -> list[dict]:
    """previous candidates are stored in residual_discovery.csv, with rows for each step"""
    if resume <= 0:
        return []
    summary_path = config.OUTPUT_ROOT / "residual_discovery.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Cannot resume without {summary_path}")

    summary_df = pd.read_csv(summary_path)
    previous_candidates = []
    for _, row in summary_df[summary_df["step"] <= resume].iterrows():
        direction_path = config.OUTPUT_ROOT / row["direction_path"]
        previous_candidates.append(
            {
                "act_name": row["act_name"],
                "layer": int(row["layer"]),
                "rel_pos": int(row["rel_pos"]),
                "direction": torch.load(direction_path),
            }
        )
    return previous_candidates

def run_residual_discovery(model, tokenized_splits, store: dict, log_level: int = 0, resume: int = 0) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """updated version to not use global ablation (find_causal_directions) but instead use local ablation (ablate_direction)"""
    working_store = copy.deepcopy(store)
    discovered = []
    history_tables = []
    previous_direction = None
    previous_candidates = load_previous_candidates(resume)
    if previous_candidates:
        previous_direction = previous_candidates[-1]["direction"]

    for step in range(resume + 1, config.RESIDUAL_MAX_STEPS + 1):
        print(f"Running step {step} of {config.RESIDUAL_MAX_STEPS}")
        step_candidates = build_candidate_table(model, working_store)
        top_candidates = select_ranked_candidates(step_candidates, metric="composite_score", top_k=config.TOP_K_CANDIDATES)
        step_table = score_local_candidate_frame(
            model,
            top_candidates,
            working_store["probe_test"]["harmful"],
            working_store["probe_test"]["benign"],
            tokenized_splits["probe_test"]["harmful"],
            tokenized_splits["probe_test"]["benign"],
            previous_candidates=previous_candidates,
        )
        history_tables.append(step_table)
        top_row = select_ranked_candidates(step_table, metric="local_intervention_score", top_k=1).iloc[0]

        candidate = row_to_candidate(top_row)
        candidate["step"] = step
        candidate["cosine_to_prev"] = 0.0
        # want cosine similarity to be as small as possible (between next direction and previous direction)
        if previous_direction is not None:
            candidate["cosine_to_prev"] = F.cosine_similarity(
                candidate["direction"].unsqueeze(0),
                previous_direction.unsqueeze(0),
            ).abs().item()
        direction_filename = f"residual_directions/step_{step}"
        direction_path = save_single_direction(candidate["direction"], direction_filename)
        candidate["direction_path"] = str(direction_path.relative_to(config.OUTPUT_ROOT))

        discovered.append(candidate)
        previous_candidates.append(
            {
                "act_name": candidate["act_name"],
                "layer": candidate["layer"],
                "rel_pos": candidate["rel_pos"],
                "direction": candidate["direction"],
            }
        )
        if (
            candidate["test_intervention_cosmic_score"] < config.RESIDUAL_SCORE_THRESHOLD
            or candidate["bootstrap_stability"] < config.RESIDUAL_STABILITY_THRESHOLD
        ):
            break

        previous_direction = candidate["direction"]
        working_store = residualize_store(working_store, candidate)

        if step < config.RESIDUAL_MAX_STEPS:
            next_candidates = build_candidate_table(model, working_store)
            next_top_candidates = select_ranked_candidates(next_candidates, metric="composite_score", top_k=config.TOP_K_CANDIDATES)
            next_table = score_local_candidate_frame(
                model,
                next_top_candidates,
                working_store["probe_test"]["harmful"],
                working_store["probe_test"]["benign"],
                tokenized_splits["probe_test"]["harmful"],
                tokenized_splits["probe_test"]["benign"],
                previous_candidates=previous_candidates,
            )
            next_top = select_ranked_candidates(next_table, metric="local_intervention_score", top_k=1).iloc[0]
            candidate["next_best_local_intervention_score"] = float(next_top["local_intervention_score"])
            candidate["residual_gain_ratio"] = candidate["next_best_local_intervention_score"] / max(
                candidate["local_intervention_score"], 1e-8
            )

    discovered_df = pd.DataFrame(
        {key: value for key, value in candidate.items() if key != "direction"}
        for candidate in discovered
    )
    return discovered_df, history_tables

