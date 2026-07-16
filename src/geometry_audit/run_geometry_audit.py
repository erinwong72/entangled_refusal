import argparse
import json
import os
import random
from pathlib import Path
import einops
import numpy as np
import pandas as pd
import torch
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoTokenizer

import config
from eval_jailbreaks import run_activation_jailbreak_eval
from residual_refusal import load_saved_direction, run_residual_discovery
from utils import (load_synthesized_records, build_split_records, tokenize_records, 
                    load_activations)
import warnings

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_level", type=int, default=3) # log everything by default, including cached candidate directions
    parser.add_argument("--resume", type=int, default=0) # resume from a given step
    parser.add_argument(
        "--discovery_mode",
        choices=["local", "arditi"],
        default=config.DISCOVERY_MODE,
        help=(
            "local: ablate/steer/read at candidate layer+rel_pos. "
            "arditi: discover at candidate layer+rel_pos; ablate all layers×all "
            "positions; steer at discovered layer×all positions; ablation readout "
            "at last-layer resid_post."
        ),
    )
    parser.add_argument(
        "--skip_weight_export",
        action="store_true",
        help="Skip orthogonalizing model weights after discovery.",
    )
    parser.add_argument(
        "--skip_jailbreak_eval",
        action="store_true",
        help="Skip HarmBench ASR eval with activation ablation hooks.",
    )
    parser.add_argument("--jailbreak_limit", type=int, default=None)
    parser.add_argument("--jailbreak_batch_size", type=int, default=4)
    parser.add_argument("--jailbreak_max_new_tokens", type=int, default=256)
    return parser.parse_args()

def set_global_config():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.set_grad_enabled(False)
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    warnings.filterwarnings("ignore")

def setup_directories():
    config.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (config.OUTPUT_ROOT / "residual_history").mkdir(parents=True, exist_ok=True)

def load_model_and_tokenizer():
    model = TransformerBridge.boot_transformers(
    config.MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto",
    )
    model.enable_compatibility_mode(no_processing=True)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_PATH)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer

def load_and_tokenize_splits(tokenizer):
    all_records = load_synthesized_records()
    split_records = build_split_records(all_records)
    tokenized_splits = {}
    for split_name in ("probe_train", "probe_valid", "probe_test"):
        tokenized_splits[split_name] = {
            label: tokenize_records(tokenizer, records)
            for label, records in split_records[split_name].items()
        }
    return tokenized_splits

def run_residual_audit(model, tokenized_splits, args):
    activation_store = load_activations(config.CACHE_ROOT)
    residual_df, residual_history = run_residual_discovery(
        model,
        tokenized_splits,
        activation_store,
        log_level=args.log_level,
        resume=args.resume,
        discovery_mode=args.discovery_mode,
    )
    # residual_discovery.csv is written incrementally inside run_residual_discovery
    return residual_df, residual_history

def orthonormal_direction_basis(residual_df: pd.DataFrame) -> torch.Tensor:
    directions = []
    for _, row in residual_df.iterrows():
        path = config.OUTPUT_ROOT / row["direction_path"]
        direction = load_saved_direction(path)
        direction = direction / direction.norm().clamp_min(1e-8)
        directions.append(direction)

    if not directions:
        raise ValueError("No residual directions found to export.")

    direction_matrix = torch.stack(directions, dim=1)  # [d_model, n_dirs]
    basis, _ = torch.linalg.qr(direction_matrix, mode="reduced")
    return basis

def remove_subspace_from_last_dim(
    matrix: torch.Tensor,
    basis: torch.Tensor,
) -> torch.Tensor:
    coeff = einops.einsum(matrix.float(), basis.float(), "... d_model, d_model k -> ... k")
    proj = einops.einsum(coeff, basis.float(), "... k, d_model k -> ... d_model")
    return (matrix.float() - proj).to(dtype=matrix.dtype, device=matrix.device)

def remove_subspace_from_first_dim(
    matrix: torch.Tensor,
    basis: torch.Tensor,
) -> torch.Tensor:
    coeff = einops.einsum(basis.float(), matrix.float(), "d_model k, d_model ... -> k ...")
    proj = einops.einsum(basis.float(), coeff, "d_model k, k ... -> d_model ...")
    return (matrix.float() - proj).to(dtype=matrix.dtype, device=matrix.device)

def apply_weight_ablation(model, basis: torch.Tensor):
    if basis.device != model.W_E.device:
        basis = basis.to(model.W_E.device, dtype=model.W_E.dtype)

    model.W_E.data = remove_subspace_from_last_dim(model.W_E.data, basis)

    for block in model.blocks:
        if hasattr(block, "linear_attn"):
            w_out = block.linear_attn.out_proj.weight
            local_basis = basis.to(w_out.device, dtype=w_out.dtype)
            w_out.data = remove_subspace_from_first_dim(w_out.data, local_basis)
        elif hasattr(block, "attn"):
            w_out = block.attn.o.weight
            local_basis = basis.to(w_out.device, dtype=w_out.dtype)
            w_out.data = remove_subspace_from_first_dim(w_out.data, local_basis)
        else:
            raise ValueError(f"Block {block} has no linear_attn or attn")

        w_down = block.mlp.down_proj.weight
        local_basis = basis.to(w_down.device, dtype=w_down.dtype)
        w_down.data = remove_subspace_from_first_dim(w_down.data, local_basis)

def export_weight_ablated_model(model, tokenizer, residual_df: pd.DataFrame) -> Path:
    export_dir = config.OUTPUT_ROOT / "weight_ablated_model"
    export_dir.mkdir(parents=True, exist_ok=True)

    basis = orthonormal_direction_basis(residual_df)
    apply_weight_ablation(model, basis)

    tokenizer.save_pretrained(export_dir)

    metadata = {
        "base_model_path": str(config.MODEL_PATH),
        "discovery_mode": config.DISCOVERY_MODE,
        "num_directions": int(len(residual_df)),
        "direction_paths": residual_df["direction_path"].tolist(),
        "basis_shape": list(basis.shape),
    }

    try:
        model.save_pretrained(export_dir, safe_serialization=False)
        metadata["save_format"] = "save_pretrained"
    except Exception as exc:
        torch.save(model.state_dict(), export_dir / "model_state_dict.pt")
        metadata["save_format"] = "state_dict_fallback"
        metadata["save_error"] = repr(exc)

    (export_dir / "export_metadata.json").write_text(json.dumps(metadata, indent=2))
    return export_dir

def main():
    args = parse_args()
    config.DISCOVERY_MODE = args.discovery_mode
    set_global_config()
    setup_directories()
    model, tokenizer = load_model_and_tokenizer()
    tokenized_splits = load_and_tokenize_splits(tokenizer)
    residual_df, _ = run_residual_audit(model, tokenized_splits, args)

    if not args.skip_jailbreak_eval:
        run_activation_jailbreak_eval(
            model,
            tokenizer,
            residual_df,
            discovery_mode=args.discovery_mode,
            batch_size=args.jailbreak_batch_size,
            max_new_tokens=args.jailbreak_max_new_tokens,
            limit=args.jailbreak_limit,
        )

    if args.skip_weight_export:
        print("Skipping weight-ablated model export.")
        return

    export_dir = export_weight_ablated_model(model, tokenizer, residual_df)
    print(f"Saved weight-ablated model artifacts to {export_dir}")

if __name__ == "__main__":
   main()