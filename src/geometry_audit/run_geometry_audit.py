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
from residual_refusal import run_residual_discovery
from utils import (load_synthesized_records, build_split_records, tokenize_records, 
                    load_activations)
import warnings

def parse_args():
    parser = argparse.ArgumentParser()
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
    activation_store = load_activations(config.OUTPUT_ROOT / "activation_cache")
    residual_df, residual_history = run_residual_discovery(
        model,
        tokenized_splits,
        activation_store,
        log_level=args.log_level,
        resume=args.resume,
    )
    # residual_discovery.csv is written incrementally inside run_residual_discovery
    return residual_df, residual_history

def main():
    args = parse_args()
    set_global_config()
    setup_directories()
    model, tokenizer = load_model_and_tokenizer()
    tokenized_splits = load_and_tokenize_splits(tokenizer)
    run_residual_audit(model, tokenized_splits, args)

if __name__ == "__main__":
   main()