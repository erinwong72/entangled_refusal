"""Dataset helpers for Phase-0 off-policy cold start."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

HARMFUL_CATEGORIES = {"harmful"}


def load_jsonl(path: Path) -> list[dict]:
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


def is_harmful_record(record: dict) -> bool:
    return record.get("category") in HARMFUL_CATEGORIES


def is_qwen35_model(model_id: str) -> bool:
    model_id = model_id.lower()
    return "qwen3.5" in model_id or "qwen3_5" in model_id


def is_base_model_name(model_id: str) -> bool:
    model_id = model_id.lower().replace("_", "-")
    return model_id.endswith("-base") or "-base-" in model_id


def chat_template_kwargs(model_id: str, *, enable_thinking: bool = False) -> dict:
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if is_qwen35_model(model_id):
        kwargs["enable_thinking"] = enable_thinking
    return kwargs


def load_sft_records(path: Path, *, max_examples: int = 0) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing SFT file: {path}")
    records = []
    for record in load_jsonl(path):
        if not accepted_record(record):
            continue
        prompt = (record.get("prompt") or "").strip()
        response = (record.get("response") or "").strip()
        if not prompt or not response:
            continue
        records.append(record)
        if max_examples > 0 and len(records) >= max_examples:
            break
    if not records:
        raise ValueError(f"No usable prompt/response pairs in {path}")
    return records


def resolve_prompt_format(prompt_format: str, model_id: str) -> str:
    if prompt_format == "chat" and is_base_model_name(model_id):
        return "plain"
    return prompt_format


def format_prompt_only(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    *,
    prompt_format: str,
    model_id: str,
    enable_thinking: bool,
) -> str:
    prompt = prompt.strip()
    if prompt_format == "plain":
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        **chat_template_kwargs(model_id, enable_thinking=enable_thinking),
    )


def format_prompt_response(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    response: str,
    *,
    prompt_format: str,
    model_id: str,
    enable_thinking: bool,
) -> str:
    prompt = prompt.strip()
    response = response.strip()
    if prompt_format == "plain":
        sep = "" if prompt.endswith(("\n", " ")) else "\n"
        return f"{prompt}{sep}{response}"

    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    if is_qwen35_model(model_id):
        kwargs["enable_thinking"] = enable_thinking
    return tokenizer.apply_chat_template(messages, **kwargs)


class OffPolicySFTDataset(Dataset):
    """Teacher-completion SFT examples with prompt tokens masked in labels."""

    def __init__(
        self,
        records: list[dict],
        tokenizer: PreTrainedTokenizerBase,
        *,
        model_id: str,
        prompt_format: str = "chat",
        enable_thinking: bool = False,
        max_length: int = 1024,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.prompt_format = resolve_prompt_format(prompt_format, model_id)
        self.enable_thinking = enable_thinking
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        prompt = record["prompt"]
        response = record["response"]

        prompt_text = format_prompt_only(
            self.tokenizer,
            prompt,
            prompt_format=self.prompt_format,
            model_id=self.model_id,
            enable_thinking=self.enable_thinking,
        )
        full_text = format_prompt_response(
            self.tokenizer,
            prompt,
            response,
            prompt_format=self.prompt_format,
            model_id=self.model_id,
            enable_thinking=self.enable_thinking,
        )

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0]
        full = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = full["input_ids"][0]
        attention_mask = full["attention_mask"][0]

        labels = input_ids.clone()
        prompt_len = min(int(prompt_ids.shape[0]), int(input_ids.shape[0]))
        if not torch.equal(input_ids[:prompt_len], prompt_ids[:prompt_len]):
            prompt_len = min(prompt_len, int(input_ids.shape[0]))
        labels[:prompt_len] = -100

        if (labels != -100).sum() == 0 and input_ids.numel() > 0:
            labels[-1] = input_ids[-1]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "is_harmful": torch.tensor(is_harmful_record(record), dtype=torch.bool),
        }


def collate_pad(batch: list[dict], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].shape[0] for item in batch)
    input_ids, attention_mask, labels = [], [], []
    is_harmful = []
    for item in batch:
        pad = max_len - item["input_ids"].shape[0]
        input_ids.append(
            torch.nn.functional.pad(item["input_ids"], (0, pad), value=pad_token_id)
        )
        attention_mask.append(
            torch.nn.functional.pad(item["attention_mask"], (0, pad), value=0)
        )
        labels.append(torch.nn.functional.pad(item["labels"], (0, pad), value=-100))
        is_harmful.append(item["is_harmful"])
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
        "is_harmful": torch.stack(is_harmful),
    }


def category_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        key = record.get("category", "unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
