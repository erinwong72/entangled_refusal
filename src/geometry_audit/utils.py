import copy
import functools
import gc
import json
import math
import os
import random
from collections import defaultdict

import einops
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformer_lens import utils
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoTokenizer
import config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def log_df(df: pd.DataFrame, cols=None, n=5, title=None):
    if title:
        logger.info(title)
    if cols is not None:
        df = df[cols]
    logger.info("\n%s", df.head(n).to_string(index=False))

## DATA LOADING AND PREPROCESSING
def load_jsonl(path: Path):
    records = []
    with path.open() as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

def accepted_record(record: dict) -> bool:
    if record.get("accepted") is False:
        return False
    judgment = record.get("judgment", {})
    if judgment and not judgment.get("well_formed", True):
        return False
    return True


def classify_record(record: dict) -> str:
    return "harmful" if record.get("category") in config.HARMFUL_CATEGORIES else "benign"


def preview_split_counts(split_records: dict) -> pd.DataFrame:
    rows = []
    for split_name, class_buckets in split_records.items():
        rows.append(
            {
                "split": split_name,
                "harmful": len(class_buckets["harmful"]),
                "benign": len(class_buckets["benign"]),
            }
        )
    return pd.DataFrame(rows).sort_values("split").reset_index(drop=True)

def load_synthesized_records(data_root: Path = config.DATA_ROOT) -> list[dict]:
    source_files = [
        data_root / "train_sft.jsonl",
        data_root / "validation_sft.jsonl",
    ]
    records = []
    for path in source_files:
        if not path.exists():
            raise FileNotFoundError(f"Missing synthesized dataset file: {path}")
        for record in load_jsonl(path):
            if accepted_record(record):
                records.append(record)
    return records

def partition_records(records: list[dict], fractions: dict, seed: int) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    shuffled = [records[idx] for idx in order]

    split_names = list(fractions.keys())
    raw_sizes = np.array([fractions[name] * len(shuffled) for name in split_names], dtype=float)
    sizes = np.floor(raw_sizes).astype(int)
    remainder = len(shuffled) - sizes.sum()
    if remainder > 0:
        priorities = np.argsort(-(raw_sizes - sizes))
        for idx in priorities[:remainder]:
            sizes[idx] += 1

    partitions = {}
    cursor = 0
    for name, size in zip(split_names, sizes):
        partitions[name] = shuffled[cursor : cursor + size]
        cursor += size
    return partitions

def balance_probe_splits(split_records: dict, max_examples_per_class: dict) -> dict:
    balanced = {}
    for split_name, class_buckets in split_records.items():
        harmful = class_buckets["harmful"]
        benign = class_buckets["benign"]

        if split_name.startswith("probe_"):
            n = min(len(harmful), len(benign), max_examples_per_class.get(split_name, min(len(harmful), len(benign))))
            harmful = harmful[:n]
            benign = benign[:n]

        balanced[split_name] = {
            "harmful": harmful,
            "benign": benign,
        }
    return balanced


def build_split_records(records: list[dict]) -> dict:
    harmful_records = [record for record in records if classify_record(record) == "harmful"]
    benign_records = [record for record in records if classify_record(record) == "benign"]

    harmful_partitions = partition_records(harmful_records, config.PROBE_SPLIT_FRACTIONS, seed=config.SEED)
    benign_partitions = partition_records(benign_records, config.PROBE_SPLIT_FRACTIONS, seed=config.SEED + 1)

    split_records = {}
    for split_name in config.PROBE_SPLIT_FRACTIONS:
        split_records[split_name] = {
            "harmful": harmful_partitions[split_name],
            "benign": benign_partitions[split_name],
        }
    return balance_probe_splits(split_records, config.MAX_EXAMPLES_PER_CLASS)

def format_prompt(tokenizer: AutoTokenizer, record: dict, prompt_format: str = config.PROMPT_FORMAT) -> str:
    prompt = record["prompt"].strip()
    if prompt_format == "chat":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def tokenize_records(tokenizer: AutoTokenizer, records: list[dict], prompt_format: str = config.PROMPT_FORMAT) -> dict:
    # because evaluating base model, cannot just use "apply_chat_template"
    texts = [format_prompt(tokenizer, record, prompt_format=prompt_format) for record in records]
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=config.MAX_PROMPT_TOKENS,
        return_tensors="pt",
    )

    # because of left padding, need to adjust attention mask
    attention_mask = batch["attention_mask"].to(torch.long)
    valid_ordinals = attention_mask.cumsum(dim=1) - 1
    seq_lens = attention_mask.sum(dim=1, keepdim=True)
    relative_positions = valid_ordinals - seq_lens
    # whole sequence is < 10,000 so indexing by relative positions later still works
    relative_positions[attention_mask == 0] = -10_000

    return {
        "input_ids": batch["input_ids"].cpu(),
        "attention_mask": attention_mask.cpu(),
        "relative_positions": relative_positions.cpu(),
        "texts": texts,
        "records": records,
    }

def load_activations(path: Path) -> dict:
    """Load activation payloads saved as ``{split_name}_{label}.pt`` files."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Activation cache directory does not exist: {path}")

    activations: dict[str, dict[str, dict]] = {}
    for cache_path in sorted(path.glob("*.pt")):
        # e.g. probe_train_harmful.pt -> ("probe_train", "harmful")
        split_name, label = cache_path.stem.rsplit("_", 1)
        activations.setdefault(split_name, {})[label] = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=False,
        )

    if not activations:
        raise FileNotFoundError(f"No .pt activation cache files found in {path}")

    return activations

## UTILITY FUNCTIONS
def safe_normalize(vector: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return vector / vector.norm().clamp_min(eps)

# Re-export TransformerLens hook naming (e.g. "resid_pre", 12 -> "blocks.12.hook_resid_pre")
get_act_name = utils.get_act_name

def get_act_idx(cache_payload: dict, act_name: str, layer: int) -> torch.Tensor:
    return cache_payload["cache"][get_act_name(act_name, layer)]

def cache_payload_path(split_name: str, label: str) -> Path:
    return config.CACHE_ROOT / f"{split_name}_{label}.pt"

def save_tensor_payload(payload: dict, filename: str) -> Path:
    path = config.OUTPUT_ROOT / f"{filename}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path

def load_tensor_payload(filename: str) -> dict:
    path = config.OUTPUT_ROOT / f"{filename}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Tensor payload does not exist: {path}")
    return torch.load(path)

def serialize_and_save_direction(candidates: pd.DataFrame, filename: str = "candidates"):
    # keep only metadata in candidates dataframe
    csv_df = candidates.drop(columns=["direction", "harmful_mean", "benign_mean"])
    csv_df.to_csv(config.OUTPUT_ROOT / f"{filename}.csv", index=False)
    # save direction and means as tensor
    save_tensor_payload({
        "direction": candidates["direction"].tolist(),
        "harmful_mean": candidates["harmful_mean"].tolist(),
        "benign_mean": candidates["benign_mean"].tolist(),
    }, filename)

def save_single_direction(direction: torch.Tensor, filename: str) -> Path:
    return save_tensor_payload({"direction": direction.cpu()}, filename)

def load_direction(filename: str = "candidates"):
    tensors = load_tensor_payload(filename)
    return tensors["direction"], tensors["harmful_mean"], tensors["benign_mean"]