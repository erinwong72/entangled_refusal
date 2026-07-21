import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoTokenizer

import config
from eval_jailbreaks import (
    make_during_discovery_asr_callback,
    resolve_eval_ablation,
    run_activation_jailbreak_eval,
)
from choose_refusal_dir import ensure_activation_store
from residual_refusal import run_residual_discovery
from utils import (
    build_split_records,
    load_synthesized_records,
    tokenize_records,
)
from weight_ablation import (
    ablate_fresh_model_from_residual_df,
    orthonormal_basis_from_residual_df,
    release_model,
)
import warnings


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_level", type=int, default=3)
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument(
        "--discovery_mode",
        choices=["local", "arditi"],
        default=config.DISCOVERY_MODE,
        help=(
            "How directions are discovered/scored. Independent of --eval_ablation. "
            "local: site-local intervention scoring. "
            "arditi: global activation scoring during discovery."
        ),
    )
    parser.add_argument(
        "--eval_ablation",
        choices=["activation_local", "activation_global", "weight_local", "weight_global", "weight"],
        default=config.EVAL_ABLATION,
        help=(
            "How ASR removes refusal (independent of discovery_mode). "
            "activation_local / activation_global: hooks. "
            "weight_local: write weights at discovery layers only. "
            "weight_global: W_E + all layers. "
            "Weight modes always use a FRESH model copy."
        ),
    )
    parser.add_argument(
        "--skip_weight_export",
        action="store_true",
        help="Skip exporting a weight-ablated model (always uses a fresh copy).",
    )
    parser.add_argument(
        "--skip_jailbreak_eval",
        action="store_true",
        help="Skip post-discovery HarmBench ASR eval.",
    )
    parser.add_argument(
        "--asr_during_discovery",
        action="store_true",
        help=(
            "After each discovery step, run ASR with --eval_ablation. "
            "Weight mode loads a fresh model copy per step."
        ),
    )
    parser.add_argument(
        "--asr_steps",
        type=int,
        nargs="*",
        default=None,
        help="With --asr_during_discovery, only evaluate these steps (default: all).",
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


def run_residual_audit(model, tokenized_splits, args, asr_callback=None):
    activation_store = ensure_activation_store(model, tokenized_splits)
    residual_df, residual_history = run_residual_discovery(
        model,
        tokenized_splits,
        activation_store,
        log_level=args.log_level,
        resume=args.resume,
        discovery_mode=args.discovery_mode,
        asr_callback=asr_callback,
    )
    return residual_df, residual_history


def export_weight_ablated_model(tokenizer, residual_df: pd.DataFrame) -> Path:
    """Export weight-ablated weights from a FRESH model copy (discovery model untouched)."""
    export_dir = config.OUTPUT_ROOT / "weight_ablated_model"
    export_dir.mkdir(parents=True, exist_ok=True)

    export_ablation = (
        resolve_eval_ablation(config.EVAL_ABLATION)
        if str(config.EVAL_ABLATION).startswith("weight")
        else "weight_global"
    )
    print(
        f"Loading FRESH model copy for weight-ablated export "
        f"({export_ablation}; discovery model untouched) ..."
    )
    model, _ = ablate_fresh_model_from_residual_df(
        residual_df,
        model_path=config.MODEL_PATH,
        eval_ablation=export_ablation,
    )
    basis = orthonormal_basis_from_residual_df(residual_df)

    tokenizer.save_pretrained(export_dir)

    metadata = {
        "base_model_path": str(config.MODEL_PATH),
        "discovery_mode": config.DISCOVERY_MODE,
        "eval_ablation": export_ablation,
        "num_directions": int(len(residual_df)),
        "direction_paths": residual_df["direction_path"].tolist(),
        "basis_shape": list(basis.shape),
        "note": "Weights orthogonalized on a fresh model copy, not the discovery model.",
    }

    try:
        model.save_pretrained(export_dir, safe_serialization=False)
        metadata["save_format"] = "save_pretrained"
    except Exception as exc:
        torch.save(model.state_dict(), export_dir / "model_state_dict.pt")
        metadata["save_format"] = "state_dict_fallback"
        metadata["save_error"] = repr(exc)

    (export_dir / "export_metadata.json").write_text(json.dumps(metadata, indent=2))
    release_model(model)
    return export_dir


def main():
    args = parse_args()
    config.DISCOVERY_MODE = args.discovery_mode
    config.EVAL_ABLATION = resolve_eval_ablation(args.eval_ablation)
    set_global_config()
    setup_directories()
    model, tokenizer = load_model_and_tokenizer()
    tokenized_splits = load_and_tokenize_splits(tokenizer)

    asr_callback = None
    if args.asr_during_discovery:
        asr_steps = set(args.asr_steps) if args.asr_steps else None
        asr_callback = make_during_discovery_asr_callback(
            discovery_model=model,
            discovery_tokenizer=tokenizer,
            eval_ablation=args.eval_ablation,
            discovery_mode=args.discovery_mode,
            model_path=config.MODEL_PATH,
            batch_size=args.jailbreak_batch_size,
            max_new_tokens=args.jailbreak_max_new_tokens,
            limit=args.jailbreak_limit,
            asr_steps=asr_steps,
        )

    residual_df, _ = run_residual_audit(model, tokenized_splits, args, asr_callback=asr_callback)

    if not args.skip_jailbreak_eval and not args.asr_during_discovery:
        run_activation_jailbreak_eval(
            model,
            tokenizer,
            residual_df,
            discovery_mode=args.discovery_mode,
            eval_ablation=args.eval_ablation,
            batch_size=args.jailbreak_batch_size,
            max_new_tokens=args.jailbreak_max_new_tokens,
            limit=args.jailbreak_limit,
        )
    elif args.asr_during_discovery and not args.skip_jailbreak_eval:
        print("Skipping post-discovery ASR (already ran --asr_during_discovery).")

    if args.skip_weight_export:
        print("Skipping weight-ablated model export.")
        return

    export_dir = export_weight_ablated_model(tokenizer, residual_df)
    print(f"Saved weight-ablated model artifacts to {export_dir}")


if __name__ == "__main__":
    main()
