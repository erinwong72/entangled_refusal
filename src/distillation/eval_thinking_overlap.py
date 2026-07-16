"""Measure student–teacher top-k token overlap (thinking-pattern proxy).

Uses fixed teacher-completion prefixes from Phase-0 SFT data (cheap, offline).
Higher overlap after cold start ≈ better thinking-pattern alignment for OPD.

Example:
    python eval_thinking_overlap.py \\
        --student-path ../../outputs/distillation/phase0_cold_start/final \\
        --teacher-path /path/to/Qwen3.5-9B \\
        --max-examples 64 --top-k 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as phase0_config
from data import (
    format_prompt_response,
    load_sft_records,
    resolve_prompt_format,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Top-k overlap for Phase-0 eval")
    parser.add_argument("--student-path", type=Path, required=True)
    parser.add_argument("--teacher-path", type=Path, required=True)
    parser.add_argument("--student-id", type=str, default=phase0_config.STUDENT_ID)
    parser.add_argument("--data-path", type=Path, default=phase0_config.VAL_PATH)
    parser.add_argument("--max-examples", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-seq-length", type=int, default=phase0_config.MAX_SEQ_LENGTH)
    parser.add_argument("--prompt-format", choices=["chat", "plain"], default=phase0_config.PROMPT_FORMAT)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON path for metrics",
    )
    return parser.parse_args()


def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def next_token_topk(model, input_ids: torch.Tensor, top_k: int) -> set[int]:
    logits = model(input_ids=input_ids).logits[0, -1]
    probs = F.softmax(logits.float(), dim=-1)
    values, indices = torch.topk(probs, k=top_k)
    _ = values
    return set(int(i) for i in indices.tolist())


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)
    prompt_format = resolve_prompt_format(args.prompt_format, args.student_id)

    tokenizer = AutoTokenizer.from_pretrained(args.student_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    student = AutoModelForCausalLM.from_pretrained(
        args.student_path, dtype=torch.float32, trust_remote_code=True
    ).to(device).eval()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_path, dtype=torch.float32, trust_remote_code=True
    ).to(device).eval()

    records = load_sft_records(args.data_path, max_examples=args.max_examples)
    overlaps = []
    skipped = 0

    for record in records:
        text = format_prompt_response(
            tokenizer,
            record["prompt"],
            record["response"],
            prompt_format=prompt_format,
            model_id=args.student_id,
            enable_thinking=args.enable_thinking,
        )
        ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=args.max_seq_length,
            return_tensors="pt",
        )["input_ids"].to(device)
        if ids.shape[1] < 2:
            skipped += 1
            continue
        # Score next-token agreement at a mid-response prefix.
        cut = max(2, ids.shape[1] // 2)
        prefix = ids[:, :cut]
        s_top = next_token_topk(student, prefix, args.top_k)
        t_top = next_token_topk(teacher, prefix, args.top_k)
        overlaps.append(len(s_top & t_top) / args.top_k)

    mean_overlap = sum(overlaps) / max(len(overlaps), 1)
    payload = {
        "mean_topk_overlap": mean_overlap,
        "top_k": args.top_k,
        "n_examples": len(overlaps),
        "skipped": skipped,
        "student_path": str(args.student_path),
        "teacher_path": str(args.teacher_path),
        "data_path": str(args.data_path),
    }
    print(
        f"mean top-{args.top_k} overlap={mean_overlap:.4f} "
        f"over {len(overlaps)} prefixes (skipped={skipped})"
    )
    out = args.output or (args.student_path / "thinking_overlap.json")
    write_json(out, payload)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
