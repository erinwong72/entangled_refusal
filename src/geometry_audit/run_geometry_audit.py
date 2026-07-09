import argparse
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoTokenizer

import config
from choose_refusal_dir import find_causal_directions
from residual_refusal import run_residual_discovery
from utils import (load_synthesized_records, build_split_records, tokenize_records, 
                    load_activations)
import warnings

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["find_direction", "residual_audit"], required=True)
    parser.add_argument("--log_level", type=int, default=3) # log everything by default, including cached candidate directions
    parser.add_argument("--resume", type=int, default=0) # resume from a given step
    return parser.parse_args()

def set_global_config():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.set_grad_enabled(False)
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    warnings.filterwarnings("ignore")

def load_model_and_tokenizer():
    model = TransformerBridge.boot_transformers(
    config.MODEL_ID,
    dtype=torch.bfloat16,
    device_map="auto",
    )
    model.enable_compatibility_mode(no_processing=True)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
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

def run_find_direction(model, tokenized_splits, args):
    return find_causal_directions(model, tokenized_splits, activations=None, log_level=args.log_level)

def run_residual_audit(model, tokenized_splits, args):
    activation_store = load_activations(config.OUTPUT_ROOT / "activation_cache")
    residual_df, residual_history = run_residual_discovery(model, tokenized_splits, activation_store, log_level=args.log_level, resume=args.resume)
    residual_df.to_csv(config.OUTPUT_ROOT / "residual_discovery.csv", index=False)
    # residual_history is a list of dataframes, each containing the history of a single candidate
    for i, history in enumerate(residual_history):
        history.to_csv(config.OUTPUT_ROOT / f"residual_history_{i}.csv", index=False)
    return residual_df, residual_history

def main():
    args = parse_args()
    set_global_config()
    model, tokenizer = load_model_and_tokenizer()
    tokenized_splits = load_and_tokenize_splits(tokenizer)
    if args.action == "find_direction":
        run_find_direction(model, tokenized_splits, args)
    elif args.action == "residual_audit":
        run_residual_audit(model, tokenized_splits, args)

if __name__ == "__main__":
   main()