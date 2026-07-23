"""Weight orthogonalization for refusal directions.

IMPORTANT: Never apply these helpers to the residual-discovery model.
Always load a fresh eval/export copy, ablate that copy, then discard or save it.

Scopes:
- weight_global: remove the direction subspace from W_E and every layer's
  attn-out / MLP-down write weights (classic abliteration).
- weight_local: for each discovery layer, remove only the directions found at
  that layer from that layer's write weights (W_E untouched).
"""

from __future__ import annotations

import gc
from collections import defaultdict
from pathlib import Path

import einops
import pandas as pd
import torch

import config
from residual_refusal import load_saved_direction

WEIGHT_EVAL_ABLATIONS = frozenset({"weight_local", "weight_global", "weight"})


def normalize_weight_eval_ablation(eval_ablation: str) -> str:
    """Map legacy `weight` → `weight_global`."""
    if eval_ablation == "weight":
        return "weight_global"
    return eval_ablation


def is_weight_eval_ablation(eval_ablation: str) -> bool:
    return normalize_weight_eval_ablation(eval_ablation) in {"weight_local", "weight_global"}


def orthonormal_basis_from_directions(directions: list[torch.Tensor]) -> torch.Tensor:
    if not directions:
        raise ValueError("No directions provided for weight ablation basis.")
    stacked = []
    for direction in directions:
        vec = torch.as_tensor(direction).float().flatten()
        stacked.append(vec / vec.norm().clamp_min(1e-8))
    direction_matrix = torch.stack(stacked, dim=1)  # [d_model, n_dirs]
    basis, _ = torch.linalg.qr(direction_matrix, mode="reduced")
    return basis


def orthonormal_basis_from_residual_df(residual_df: pd.DataFrame) -> torch.Tensor:
    directions = []
    for _, row in residual_df.iterrows():
        path = config.OUTPUT_ROOT / row["direction_path"]
        directions.append(load_saved_direction(path))
    return orthonormal_basis_from_directions(directions)


def remove_subspace_from_last_dim(matrix: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    coeff = einops.einsum(matrix.float(), basis.float(), "... d_model, d_model k -> ... k")
    proj = einops.einsum(coeff, basis.float(), "... k, d_model k -> ... d_model")
    return (matrix.float() - proj).to(dtype=matrix.dtype, device=matrix.device)


def remove_subspace_from_first_dim(matrix: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    coeff = einops.einsum(basis.float(), matrix.float(), "d_model k, d_model ... -> k ...")
    proj = einops.einsum(basis.float(), coeff, "d_model k, k ... -> d_model ...")
    return (matrix.float() - proj).to(dtype=matrix.dtype, device=matrix.device)


def _ablate_block_write_weights(block, basis: torch.Tensor) -> None:
    if hasattr(block, "linear_attn"):
        w_out = block.linear_attn.out_proj.weight
    elif hasattr(block, "attn"):
        w_out = block.attn.o.weight
    else:
        raise ValueError(f"Block {block} has no linear_attn or attn")

    local_basis = basis.to(w_out.device, dtype=w_out.dtype)
    w_out.data = remove_subspace_from_first_dim(w_out.data, local_basis)

    w_down = block.mlp.down_proj.weight
    local_basis = basis.to(w_down.device, dtype=w_down.dtype)
    w_down.data = remove_subspace_from_first_dim(w_down.data, local_basis)


def apply_weight_ablation_global(model, basis: torch.Tensor) -> None:
    """Ablate `basis` from W_E and all layers' write weights."""
    if basis.device != model.W_E.device:
        basis = basis.to(model.W_E.device, dtype=model.W_E.dtype)

    model.W_E.data = remove_subspace_from_last_dim(model.W_E.data, basis)
    for block in model.blocks:
        _ablate_block_write_weights(block, basis)


def apply_weight_ablation_local(
    model,
    layer_directions: dict[int, list[torch.Tensor]],
) -> None:
    """Ablate each layer's directions only from that layer's write weights."""
    if not layer_directions:
        raise ValueError("No layer-local directions provided for weight ablation.")
    for layer, directions in sorted(layer_directions.items()):
        if layer < 0 or layer >= len(model.blocks):
            raise ValueError(f"Invalid layer {layer} for model with {len(model.blocks)} blocks")
        basis = orthonormal_basis_from_directions(directions)
        _ablate_block_write_weights(model.blocks[layer], basis)


def apply_weight_ablation(
    model,
    basis: torch.Tensor | None = None,
    *,
    scope: str = "global",
    layer_directions: dict[int, list[torch.Tensor]] | None = None,
) -> None:
    """In-place weight orthogonalization. Caller must pass a disposable eval/export model."""
    scope = "global" if scope == "weight_global" else scope
    scope = "local" if scope == "weight_local" else scope
    if scope == "global":
        if basis is None:
            raise ValueError("basis is required for global weight ablation")
        apply_weight_ablation_global(model, basis)
    elif scope == "local":
        if not layer_directions:
            raise ValueError("layer_directions is required for local weight ablation")
        apply_weight_ablation_local(model, layer_directions)
    else:
        raise ValueError(f"Unknown weight ablation scope: {scope!r}")


def layer_directions_from_residual_df(residual_df: pd.DataFrame) -> dict[int, list[torch.Tensor]]:
    grouped: dict[int, list[torch.Tensor]] = defaultdict(list)
    for _, row in residual_df.iterrows():
        layer = int(row["layer"])
        path = config.OUTPUT_ROOT / row["direction_path"]
        grouped[layer].append(load_saved_direction(path))
    return dict(grouped)


def layer_directions_from_candidates(candidates: list[dict]) -> dict[int, list[torch.Tensor]]:
    grouped: dict[int, list[torch.Tensor]] = defaultdict(list)
    for candidate in candidates:
        grouped[int(candidate["layer"])].append(candidate["direction"])
    return dict(grouped)


def load_fresh_bridge_model(model_path: Path | None = None):
    """Boot a new TransformerBridge copy for weight ablation / ASR (not discovery)."""
    from transformer_lens.model_bridge import TransformerBridge
    from transformers import AutoTokenizer
    from utils import sync_model_cfg_device

    model_path = Path(model_path or config.MODEL_PATH)
    boot_kwargs = {"dtype": torch.bfloat16}
    if torch.cuda.is_available():
        boot_kwargs["device"] = "cuda"
    else:
        boot_kwargs["device"] = "cpu"
    model = TransformerBridge.boot_transformers(model_path, **boot_kwargs)
    model.enable_compatibility_mode(no_processing=True)
    sync_model_cfg_device(model)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def release_model(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ablate_fresh_model(
    *,
    eval_ablation: str,
    residual_df: pd.DataFrame | None = None,
    candidates: list[dict] | None = None,
    directions: list[torch.Tensor] | None = None,
    model_path: Path | None = None,
):
    """Load a fresh model and apply weight_local or weight_global ablation."""
    mode = normalize_weight_eval_ablation(eval_ablation)
    if mode not in {"weight_local", "weight_global"}:
        raise ValueError(f"Expected weight_local/weight_global, got {eval_ablation!r}")

    model, tokenizer = load_fresh_bridge_model(model_path)

    if mode == "weight_global":
        if directions is not None:
            basis = orthonormal_basis_from_directions(directions)
        elif residual_df is not None:
            basis = orthonormal_basis_from_residual_df(residual_df)
        elif candidates is not None:
            basis = orthonormal_basis_from_directions([c["direction"] for c in candidates])
        else:
            raise ValueError("Provide residual_df, candidates, or directions for weight_global")
        apply_weight_ablation_global(model, basis)
    else:
        if residual_df is not None:
            layer_dirs = layer_directions_from_residual_df(residual_df)
        elif candidates is not None:
            layer_dirs = layer_directions_from_candidates(candidates)
        else:
            raise ValueError("Provide residual_df or candidates for weight_local")
        apply_weight_ablation_local(model, layer_dirs)

    return model, tokenizer


def ablate_fresh_model_with_directions(
    directions: list[torch.Tensor],
    model_path: Path | None = None,
    *,
    eval_ablation: str = "weight_global",
    residual_df: pd.DataFrame | None = None,
    candidates: list[dict] | None = None,
):
    """Backward-compatible helper; prefer `ablate_fresh_model`."""
    mode = normalize_weight_eval_ablation(eval_ablation)
    if mode == "weight_local":
        return ablate_fresh_model(
            eval_ablation=mode,
            residual_df=residual_df,
            candidates=candidates,
            model_path=model_path,
        )
    return ablate_fresh_model(
        eval_ablation="weight_global",
        directions=directions,
        model_path=model_path,
    )


def ablate_fresh_model_from_residual_df(
    residual_df: pd.DataFrame,
    model_path: Path | None = None,
    *,
    eval_ablation: str = "weight_global",
):
    return ablate_fresh_model(
        eval_ablation=eval_ablation,
        residual_df=residual_df,
        model_path=model_path,
    )
