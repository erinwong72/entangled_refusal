"""Phase-0 off-policy cold start: one-epoch SFT on teacher completions.

Bridges student/teacher thinking patterns before on-policy distillation
(arXiv:2604.13016 §5.1).

Examples:
    # Smoke test (CPU/MPS, tiny subset)
    python train_phase0.py --max-train-examples 8 --max-val-examples 4 \\
        --num-epochs 1 --per-device-batch-size 1 --grad-accum-steps 1 \\
        --eval-steps 2 --logging-steps 1 --save-steps 1000

    # Full 1-epoch cold start
    python train_phase0.py --student-path ../../Qwen3.5-4B
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup, set_seed


import config as phase0_config
from data import (
    OffPolicySFTDataset,
    category_counts,
    collate_pad,
    load_sft_records,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase-0 off-policy cold start SFT")
    parser.add_argument("--student-path", type=Path, default=phase0_config.STUDENT_PATH)
    parser.add_argument("--student-id", type=str, default=phase0_config.STUDENT_ID)
    parser.add_argument("--train-path", type=Path, default=phase0_config.TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=phase0_config.VAL_PATH)
    parser.add_argument("--output-dir", type=Path, default=phase0_config.OUTPUT_ROOT)
    parser.add_argument("--prompt-format", choices=["chat", "plain"], default=phase0_config.PROMPT_FORMAT)
    parser.add_argument("--enable-thinking", action="store_true", default=phase0_config.ENABLE_THINKING)
    parser.add_argument("--no-enable-thinking", action="store_false", dest="enable_thinking")
    parser.add_argument("--num-epochs", type=int, default=phase0_config.NUM_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=phase0_config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=phase0_config.WEIGHT_DECAY)
    parser.add_argument("--warmup-ratio", type=float, default=phase0_config.WARMUP_RATIO)
    parser.add_argument("--max-seq-length", type=int, default=phase0_config.MAX_SEQ_LENGTH)
    parser.add_argument("--per-device-batch-size", type=int, default=phase0_config.PER_DEVICE_BATCH_SIZE)
    parser.add_argument("--grad-accum-steps", type=int, default=phase0_config.GRAD_ACCUM_STEPS)
    parser.add_argument("--max-grad-norm", type=float, default=phase0_config.MAX_GRAD_NORM)
    parser.add_argument("--logging-steps", type=int, default=phase0_config.LOGGING_STEPS)
    parser.add_argument("--eval-steps", type=int, default=phase0_config.EVAL_STEPS)
    parser.add_argument("--save-steps", type=int, default=phase0_config.SAVE_STEPS)
    parser.add_argument("--max-train-examples", type=int, default=phase0_config.MAX_TRAIN_EXAMPLES)
    parser.add_argument("--max-val-examples", type=int, default=phase0_config.MAX_VAL_EXAMPLES)
    parser.add_argument("--seed", type=int, default=phase0_config.SEED)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda | mps | cpu (default: auto)",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load data/tokenizer only, build one batch, exit (no model load).",
    )
    parser.add_argument(
        "--toy-model",
        action="store_true",
        help="Train a tiny randomly-init model (smoke-test the loop without 4B weights).",
    )
    return parser.parse_args()


def pick_device(requested: str | None) -> torch.device:
    if requested:
        device = torch.device(requested)
        if device.type == "mps":
            try:
                torch.zeros(1, device=device)
            except Exception as exc:
                print(f"MPS unavailable ({exc}); falling back to CPU")
                return torch.device("cpu")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            torch.zeros(1, device="mps")
            return torch.device("mps")
        except Exception:
            pass
    return torch.device("cpu")


def build_model(args, tokenizer, dtype, device):
    if args.toy_model:
        from transformers import GPT2Config, GPT2LMHeadModel

        vocab_size = max(len(tokenizer), int(getattr(tokenizer, "vocab_size", 0) or 0))
        cfg = GPT2Config(
            vocab_size=vocab_size,
            n_positions=max(args.max_seq_length, 128),
            n_embd=128,
            n_layer=2,
            n_head=4,
            bos_token_id=tokenizer.bos_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        model = GPT2LMHeadModel(cfg)
        print(f"Using toy GPT2: layers=2 hidden=128 vocab={vocab_size}")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.student_path,
            dtype=dtype,
            trust_remote_code=True,
        )
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    target_dtype = torch.float32 if args.toy_model else dtype
    model.to(device=device, dtype=target_dtype)
    return model


def pick_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)


def run_meta_partial(args, train_records, val_records, device, dtype) -> dict:
    return {
        "phase": "phase0_offpolicy_cold_start",
        "student_path": str(args.student_path),
        "student_id": args.student_id,
        "train_path": str(args.train_path),
        "val_path": str(args.val_path),
        "num_train": len(train_records),
        "num_val": len(val_records),
        "train_categories": category_counts(train_records),
        "val_categories": category_counts(val_records),
        "prompt_format": args.prompt_format,
        "enable_thinking": args.enable_thinking,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "per_device_batch_size": args.per_device_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "device": str(device),
        "dtype": str(dtype),
    }


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        # Sum token NLL approximately via mean loss * #supervised tokens
        n_tok = int((batch["labels"] != -100).sum().item())
        if n_tok == 0:
            continue
        total_loss += float(outputs.loss.item()) * n_tok
        total_tokens += n_tok
    model.train()
    if total_tokens == 0:
        return {"loss": float("nan"), "perplexity": float("nan"), "tokens": 0}
    mean_loss = total_loss / total_tokens
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20.0)),
        "tokens": total_tokens,
    }


def save_checkpoint(model, tokenizer, output_dir: Path, tag: str, meta: dict) -> Path:
    ckpt_dir = output_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    write_json(ckpt_dir / "phase0_meta.json", meta)
    return ckpt_dir


def main() -> None:
    args = parse_args()
    set_all_seeds(args.seed)
    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device={device} dtype={dtype}")
    print(f"Student={args.student_path}")
    print(f"Train={args.train_path}")
    print(f"Val={args.val_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.student_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_records = load_sft_records(args.train_path, max_examples=args.max_train_examples)
    val_records = load_sft_records(args.val_path, max_examples=args.max_val_examples)
    print(
        f"Loaded train={len(train_records)} {category_counts(train_records)} | "
        f"val={len(val_records)} {category_counts(val_records)}"
    )

    train_ds = OffPolicySFTDataset(
        train_records,
        tokenizer,
        model_id=args.student_id,
        prompt_format=args.prompt_format,
        enable_thinking=args.enable_thinking,
        max_length=args.max_seq_length,
    )
    val_ds = OffPolicySFTDataset(
        val_records,
        tokenizer,
        model_id=args.student_id,
        prompt_format=args.prompt_format,
        enable_thinking=args.enable_thinking,
        max_length=args.max_seq_length,
    )
    collate_fn = partial(collate_pad, pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.per_device_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.per_device_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    if args.dry_run:
        batch = next(iter(train_loader))
        n_sup = int((batch["labels"] != -100).sum().item())
        print(
            f"dry-run OK: batch shapes "
            f"{ {k: tuple(v.shape) for k, v in batch.items()} } "
            f"supervised_tokens={n_sup}"
        )
        write_json(
            args.output_dir / "dry_run.json",
            {
                **run_meta_partial(args, train_records, val_records, device, dtype),
                "batch_shapes": {k: list(v.shape) for k, v in batch.items()},
                "supervised_tokens": n_sup,
            },
        )
        return

    model = build_model(args, tokenizer, dtype, device)
    if args.gradient_checkpointing and not args.toy_model:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(train_loader) / max(args.grad_accum_steps, 1))
    total_updates = max(updates_per_epoch * args.num_epochs, 1)
    warmup_steps = int(total_updates * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    run_meta = {
        **run_meta_partial(args, train_records, val_records, device, dtype),
        "total_updates": total_updates,
    }
    write_json(args.output_dir / "run_config.json", run_meta)

    print("Initial validation...")
    metrics_history = []
    init_metrics = evaluate(model, val_loader, device)
    init_metrics["step"] = 0
    init_metrics["split"] = "val"
    metrics_history.append(init_metrics)
    print(f"step=0 val_loss={init_metrics['loss']:.4f} ppl={init_metrics['perplexity']:.2f}")

    model.train()
    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    running_tokens = 0
    t0 = time.time()

    for epoch in range(args.num_epochs):
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum_steps
            loss.backward()

            n_tok = int((batch["labels"] != -100).sum().item())
            running_loss += float(outputs.loss.detach().item()) * n_tok
            running_tokens += n_tok

            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.logging_steps == 0:
                    mean_loss = running_loss / max(running_tokens, 1)
                    lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t0
                    print(
                        f"epoch={epoch+1} step={global_step} "
                        f"train_loss={mean_loss:.4f} lr={lr:.2e} "
                        f"elapsed_s={elapsed:.1f}"
                    )
                    metrics_history.append(
                        {
                            "step": global_step,
                            "split": "train",
                            "loss": mean_loss,
                            "lr": lr,
                            "elapsed_s": elapsed,
                        }
                    )
                    running_loss = 0.0
                    running_tokens = 0

                if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                    val_metrics = evaluate(model, val_loader, device)
                    val_metrics["step"] = global_step
                    val_metrics["split"] = "val"
                    metrics_history.append(val_metrics)
                    print(
                        f"step={global_step} val_loss={val_metrics['loss']:.4f} "
                        f"ppl={val_metrics['perplexity']:.2f}"
                    )
                    write_json(args.output_dir / "metrics.json", {"history": metrics_history})

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    save_checkpoint(
                        model,
                        tokenizer,
                        args.output_dir,
                        f"checkpoint-{global_step}",
                        {**run_meta, "global_step": global_step},
                    )

        print(f"Finished epoch {epoch+1}/{args.num_epochs}")

    final_metrics = evaluate(model, val_loader, device)
    final_metrics["step"] = global_step
    final_metrics["split"] = "val_final"
    metrics_history.append(final_metrics)
    print(
        f"final step={global_step} val_loss={final_metrics['loss']:.4f} "
        f"ppl={final_metrics['perplexity']:.2f}"
    )

    final_dir = save_checkpoint(
        model,
        tokenizer,
        args.output_dir,
        "final",
        {
            **run_meta,
            "global_step": global_step,
            "final_val_loss": final_metrics["loss"],
            "final_val_perplexity": final_metrics["perplexity"],
            "init_val_loss": init_metrics["loss"],
            "init_val_perplexity": init_metrics["perplexity"],
        },
    )
    write_json(args.output_dir / "metrics.json", {"history": metrics_history})
    print(f"Saved Phase-0 checkpoint to {final_dir}")


if __name__ == "__main__":
    # Allow `python train_phase0.py` from this directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
