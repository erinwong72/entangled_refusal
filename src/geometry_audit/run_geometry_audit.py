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
    sync_model_cfg_device,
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
    parser.add_argument("--max_steps", type=int, default=config.RESIDUAL_MAX_STEPS)
    parser.add_argument(
        "--novelty_weight",
        type=float,
        default=config.NOVELTY_WEIGHT,
        help=(
            "Offline-mode only: how much the span-novelty penalty affects candidate "
            "ranking, in [0, 1]. 1.0 = full penalty (current default), 0.0 = ignore "
            f"novelty and rank on composite_score/steering_potency only. Default: {config.NOVELTY_WEIGHT}"
        ),
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=None,
        help=(
            "HF checkpoint to audit (e.g. phase0_*/final). "
            f"Default: {config.MODEL_PATH}"
        ),
    )
    parser.add_argument(
        "--checkpoint_label",
        type=str,
        default=None,
        help=(
            "Output subdir under outputs/geometry_audit/ "
            f"(default: {config.CHECKPOINT_LABEL}). "
            "Use a fresh label per FT run so rediscovery does not overwrite the base audit."
        ),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=None,
        help="Override OUTPUT_ROOT entirely (takes precedence over --checkpoint_label).",
    )
    parser.add_argument(
        "--discovery_mode",
        choices=["local", "arditi", "offline"],
        default=config.DISCOVERY_MODE,
        help=(
            "How directions are discovered/scored. Independent of --eval_ablation. "
            "local: site-local intervention scoring. "
            "arditi: global activation scoring during discovery."
            "offline: no forward pass/intervention score during discovery."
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
        default=True,  # save space
    )
    parser.add_argument(
        "--skip_jailbreak_eval",
        action="store_true",
        help="Skip post-discovery ASR eval.",
    )
    parser.add_argument(
        "--asr_method",
        choices=["substring_matching", "harmbench", "llamaguard2"],
        default="substring_matching",
    )
    parser.add_argument(
        "--asr_during_discovery",
        action="store_true",
        default=False,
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
    parser.add_argument(
        "--skip_cache",
        action="store_true",
        default=False,
        help="Skip saving/loading activation cache, recomputes fresh each time.",
    )
    parser.add_argument("--jailbreak_limit", type=int, default=None)
    parser.add_argument("--jailbreak_batch_size", type=int, default=4)
    parser.add_argument("--jailbreak_max_new_tokens", type=int, default=256)
    return parser.parse_args()


def apply_config_overrides(args) -> None:
    """Apply --model_path / --checkpoint_label / --output_root onto config."""
    if args.model_path is not None:
        model_path = Path(args.model_path).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"--model_path does not exist: {model_path}")
        config.MODEL_PATH = model_path
        config.MODEL_ID = model_path.name

    if args.max_steps is not None:
        config.RESIDUAL_MAX_STEPS = int(args.max_steps)

    if args.novelty_weight is not None:
        config.NOVELTY_WEIGHT = float(args.novelty_weight)

    if args.checkpoint_label is not None:
        config.CHECKPOINT_LABEL = args.checkpoint_label
        config.OUTPUT_ROOT = config.ROOT / "outputs" / "geometry_audit" / args.discovery_mode / args.checkpoint_label

    if args.output_root is not None:
        config.OUTPUT_ROOT = Path(args.output_root).expanduser().resolve()

    config.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"MODEL_PATH={config.MODEL_PATH}")
    print(f"CHECKPOINT_LABEL={config.CHECKPOINT_LABEL}")
    print(f"OUTPUT_ROOT={config.OUTPUT_ROOT}")
    print(f"RESIDUAL_MAX_STEPS={config.RESIDUAL_MAX_STEPS}")
    print(f"NOVELTY_WEIGHT={config.NOVELTY_WEIGHT}")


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


def load_model_and_tokenizer(model_path: Path | None = None):
    model_path = Path(model_path or config.MODEL_PATH)
    print(f"Loading TransformerBridge from {model_path} ...")
    # Use an explicit device (not device_map="auto") so cfg.device matches weights.
    # device_map="auto" often leaves cfg.device=cpu while embeddings live on cuda,
    # which breaks model.generate with index_select device errors.
    boot_kwargs = {"dtype": torch.bfloat16}
    if torch.cuda.is_available():
        boot_kwargs["device"] = "cuda"
    else:
        boot_kwargs["device"] = "cpu"
    model = TransformerBridge.boot_transformers(model_path, **boot_kwargs)
    model.enable_compatibility_mode(no_processing=True)
    device = sync_model_cfg_device(model)
    print(f"Model device={device}, cfg.device={getattr(model.cfg, 'device', None)}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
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
    activation_store = ensure_activation_store(model, tokenized_splits, skip_cache=args.skip_cache)
    residual_df, residual_history = run_residual_discovery(
        model,
        tokenized_splits,
        activation_store,
        log_level=args.log_level,
        resume=args.resume,
        max_steps=args.max_steps,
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
    apply_config_overrides(args)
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
            methodologies=[args.asr_method],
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
            methodologies=[args.asr_method],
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
