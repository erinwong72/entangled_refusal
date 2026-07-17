"""Phase-0 off-policy cold start: one-epoch SFT on teacher completions.

Bridges student/teacher thinking patterns before on-policy distillation
(arXiv:2604.13016 §5.1).

Single GPU:
    python train_phase0.py --student-path ... --prompt-format plain --device cuda

Multi-GPU DDP (speedup; each GPU still holds a full replica — does not fix OOM):
    CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 --gpu_ids 0,1 \\
      train_phase0.py --prompt-format plain --dtype bfloat16

Multi-GPU FSDP (shard params/grads/optimizer across GPUs — fixes OOM + some speedup):
    CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 --gpu_ids 0,1 \\
      train_phase0.py --fsdp --prompt-format plain --dtype bfloat16

Consistency intervention (CE + KL among clean / two random global ablations):
    python train_phase0.py --prompt-format plain --consistency-weight 0.2 \\
      --directions-dir ../../outputs/geometry_audit/pre_sft_base_no_ft/residual_directions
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
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import FullyShardedDataParallelPlugin, set_seed as accelerate_set_seed
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

import config as phase0_config
from ablation import (
    AblationController,
    kl_div_logits,
    kl_div_logits_topk,
    load_refusal_directions,
    orthonormalize_subset,
    response_token_mask,
    sample_two_subsets,
)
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
        "--fsdp",
        action="store_true",
        help="Shard model/optimizer across GPUs (use with accelerate launch). Best for OOM.",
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
    parser.add_argument(
        "--directions-dir",
        type=Path,
        default=phase0_config.DIRECTIONS_DIR,
        help="Directory of frozen residual direction step_*.pt files.",
    )
    parser.add_argument(
        "--max-directions",
        type=int,
        default=phase0_config.MAX_DIRECTIONS,
        help="Use the first K discovered directions (default: 20).",
    )
    parser.add_argument(
        "--consistency-weight",
        type=float,
        default=phase0_config.CONSISTENCY_WEIGHT,
        help="λ for consistency KL. 0 disables (control = CE only).",
    )
    parser.add_argument(
        "--subset-min-size",
        type=int,
        default=phase0_config.SUBSET_MIN_SIZE,
    )
    parser.add_argument(
        "--subset-max-size",
        type=int,
        default=phase0_config.SUBSET_MAX_SIZE,
        help="Max directions per random mask (0 = all loaded).",
    )
    parser.add_argument(
        "--consistency-mutual",
        action=argparse.BooleanOptionalAction,
        default=phase0_config.CONSISTENCY_MUTUAL,
        help="If set, also add KL(m2||m1) so the two masks agree symmetrically.",
    )
    parser.add_argument(
        "--consistency-topk",
        type=int,
        default=getattr(phase0_config, "CONSISTENCY_TOPK", 128),
        help="Top-k KL support (0 = full vocab, very memory-heavy).",
    )
    return parser.parse_args()


def resolve_mixed_precision(dtype_name: str) -> tuple[str, torch.dtype]:
    """Return (accelerate mixed_precision, torch dtype for from_pretrained)."""
    if dtype_name == "bfloat16":
        return "bf16", torch.bfloat16
    if dtype_name == "float16":
        return "fp16", torch.float16
    if dtype_name == "float32":
        return "no", torch.float32
    # auto
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "bf16", torch.bfloat16
    if torch.cuda.is_available():
        return "fp16", torch.float16
    return "no", torch.float32


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)
    accelerate_set_seed(seed)


def build_model(args, tokenizer, dtype: torch.dtype):
    """Load on CPU; Accelerator moves/shards afterward."""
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
        return model

    model = AutoModelForCausalLM.from_pretrained(
        args.student_path,
        dtype=dtype,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return model


def run_meta_partial(args, train_records, val_records, accelerator, dtype) -> dict:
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
        "num_processes": accelerator.num_processes,
        "fsdp": bool(args.fsdp),
        "mixed_precision": accelerator.mixed_precision,
        "dtype": str(dtype),
        "consistency_weight": args.consistency_weight,
        "directions_dir": str(args.directions_dir),
        "max_directions": args.max_directions,
        "subset_min_size": args.subset_min_size,
        "subset_max_size": args.subset_max_size,
        "consistency_mutual": args.consistency_mutual,
        "consistency_topk": args.consistency_topk,
    }


def run_train_step(
    model,
    batch: dict,
    *,
    accelerator: Accelerator,
    directions: torch.Tensor | None,
    consistency_weight: float,
    subset_min_size: int,
    subset_max_size: int,
    consistency_mutual: bool,
    consistency_topk: int,
    rng: random.Random,
    ablation_controller: AblationController | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One accumulate-step with sequential backwards to limit peak VRAM.

    Order:
      1) clean CE → backward → free graph
      2) mask1 → KL(m1||clean) → backward → keep detached logits
      3) mask2 → KL(m2||clean)+KL(m2||m1)[+sym] → backward
    """
    if ablation_controller is not None:
        ablation_controller.clear()

    clean_out = model(**batch)
    ce_loss = clean_out.loss
    logits_clean = clean_out.logits.detach()
    accelerator.backward(ce_loss)
    del clean_out

    zero = torch.zeros((), device=ce_loss.device, dtype=ce_loss.dtype)
    if consistency_weight <= 0.0 or directions is None or ablation_controller is None:
        return ce_loss.detach(), zero

    n_dirs = int(directions.shape[0])
    max_size = subset_max_size if subset_max_size > 0 else n_dirs
    idx1, idx2 = sample_two_subsets(
        n_dirs,
        min_size=subset_min_size,
        max_size=max_size,
        rng=rng,
    )
    basis1 = orthonormalize_subset(directions, idx1)
    basis2 = orthonormalize_subset(directions, idx2)

    mask = response_token_mask(batch["labels"])

    def pair_kl(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        if consistency_topk and consistency_topk > 0:
            return kl_div_logits_topk(student, teacher, mask, consistency_topk)
        return kl_div_logits(F.log_softmax(student.float(), dim=-1), teacher, mask)

    n_terms = 4 if consistency_mutual else 3
    cons_sum = 0.0

    with ablation_controller.ablate(basis1):
        out_m1 = model(**batch)
    cons_m1 = pair_kl(out_m1.logits, logits_clean)
    accelerator.backward(consistency_weight * cons_m1 / n_terms)
    cons_sum += float(cons_m1.detach().item())
    logits_m1 = out_m1.logits.detach()
    del out_m1

    with ablation_controller.ablate(basis2):
        out_m2 = model(**batch)
    cons_m2 = pair_kl(out_m2.logits, logits_clean) + pair_kl(out_m2.logits, logits_m1)
    if consistency_mutual:
        cons_m2 = cons_m2 + pair_kl(logits_m1, out_m2.logits)
    accelerator.backward(consistency_weight * cons_m2 / n_terms)
    cons_sum += float(cons_m2.detach().item())
    del out_m2

    cons_mean = zero + (cons_sum / n_terms)
    return ce_loss.detach(), cons_mean



@torch.no_grad()
def evaluate(model, loader, accelerator: Accelerator) -> dict[str, float]:
    model.eval()
    total_loss = torch.zeros((), device=accelerator.device, dtype=torch.float64)
    total_tokens = torch.zeros((), device=accelerator.device, dtype=torch.float64)

    for batch in loader:
        outputs = model(**batch)
        n_tok = (batch["labels"] != -100).sum().to(torch.float64)
        if n_tok.item() == 0:
            continue
        total_loss += outputs.loss.detach().to(torch.float64) * n_tok
        total_tokens += n_tok

    total_loss = accelerator.gather(total_loss).sum()
    total_tokens = accelerator.gather(total_tokens).sum()
    model.train()

    tokens = float(total_tokens.item())
    if tokens == 0:
        return {"loss": float("nan"), "perplexity": float("nan"), "tokens": 0}
    mean_loss = float(total_loss.item()) / tokens
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20.0)),
        "tokens": int(tokens),
    }


def save_checkpoint(
    accelerator: Accelerator,
    model,
    tokenizer,
    output_dir: Path,
    tag: str,
    meta: dict,
) -> Path | None:
    accelerator.wait_for_everyone()
    ckpt_dir = output_dir / tag
    if accelerator.is_main_process:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Gather full state under FSDP; unwrap under DDP/single GPU.
    state_dict = accelerator.get_state_dict(model)
    unwrapped = accelerator.unwrap_model(model)
    if accelerator.is_main_process:
        unwrapped.save_pretrained(ckpt_dir, state_dict=state_dict)
        tokenizer.save_pretrained(ckpt_dir)
        write_json(ckpt_dir / "phase0_meta.json", meta)
    accelerator.wait_for_everyone()
    return ckpt_dir if accelerator.is_main_process else None


def build_accelerator(args, mixed_precision: str) -> Accelerator:
    fsdp_plugin = None
    if args.fsdp:
        # FULL_SHARD: params + grads + optimizer states split across ranks.
        fsdp_plugin = FullyShardedDataParallelPlugin()
    return Accelerator(
        gradient_accumulation_steps=args.grad_accum_steps,
        mixed_precision=mixed_precision,
        fsdp_plugin=fsdp_plugin,
    )


def main() -> None:
    args = parse_args()
    mixed_precision, dtype = resolve_mixed_precision(args.dtype)
    if args.toy_model:
        mixed_precision, dtype = "no", torch.float32

    accelerator = build_accelerator(args, mixed_precision)
    set_all_seeds(args.seed + accelerator.process_index)

    if accelerator.is_main_process:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"processes={accelerator.num_processes} fsdp={args.fsdp} "
            f"mixed_precision={mixed_precision} dtype={dtype}"
        )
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
    if accelerator.is_main_process:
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
        if accelerator.is_main_process:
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
                    **run_meta_partial(args, train_records, val_records, accelerator, dtype),
                    "batch_shapes": {k: list(v.shape) for k, v in batch.items()},
                    "supervised_tokens": n_sup,
                },
            )
        return

    # Frozen refusal directions for consistency intervention.
    directions = None
    if args.consistency_weight > 0.0:
        if args.toy_model:
            d_model = 128
            raw = torch.randn(args.max_directions, d_model)
            directions = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            if accelerator.is_main_process:
                print(f"Toy consistency directions: {tuple(directions.shape)}")
        else:
            directions = load_refusal_directions(
                args.directions_dir,
                max_directions=args.max_directions,
            )
            if accelerator.is_main_process:
                print(
                    f"Loaded {directions.shape[0]} refusal directions "
                    f"d_model={directions.shape[1]} from {args.directions_dir}"
                )

    model = build_model(args, tokenizer, dtype)

    # Gradient checkpointing + dynamic activation ablation is unsafe: recomputation
    # during backward must match the original forward tensor count. With two
    # ablated forwards (different bases), recompute cannot recover the right
    # basis after the context exits. Disable GC whenever consistency is on.
    use_grad_ckpt = bool(args.gradient_checkpointing and not args.toy_model)
    if args.consistency_weight > 0.0 and use_grad_ckpt:
        if accelerator.is_main_process:
            print(
                "WARNING: disabling gradient checkpointing because "
                "--consistency-weight > 0 (incompatible with ablation hooks under "
                "FSDP/checkpoint recomputation). Rely on FSDP + shorter seq len "
                "for memory."
            )
        use_grad_ckpt = False
    if use_grad_ckpt:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.config.use_cache = False

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # Rough schedule length before prepare (loader length changes after DDP shard).
    updates_per_epoch_guess = max(
        math.ceil(len(train_loader) / max(args.grad_accum_steps, 1)),
        1,
    )
    total_updates_guess = max(updates_per_epoch_guess * args.num_epochs, 1)
    warmup_steps = int(total_updates_guess * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates_guess,
    )

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )
    if directions is not None:
        directions = directions.to(accelerator.device)

    # Permanent ablation hooks (required for FSDP + grad-checkpoint compatibility).
    ablation_controller = None
    if args.consistency_weight > 0.0 and directions is not None:
        unwrapped = accelerator.unwrap_model(model)
        max_rank = args.subset_max_size if args.subset_max_size > 0 else int(directions.shape[0])
        max_rank = max(max_rank, 1)
        ablation_controller = AblationController(
            unwrapped,
            d_model=int(directions.shape[1]),
            max_rank=max_rank,
        )
        ablation_controller.install(device=accelerator.device)
        ablation_controller.clear()
        if accelerator.is_main_process:
            print(
                f"Installed AblationController hooks on decoder layers "
                f"(d_model={directions.shape[1]}, max_rank={max_rank})"
            )

    updates_per_epoch = max(
        math.ceil(len(train_loader) / max(args.grad_accum_steps, 1)),
        1,
    )
    total_updates = max(updates_per_epoch * args.num_epochs, 1)

    run_meta = {
        **run_meta_partial(args, train_records, val_records, accelerator, dtype),
        "total_updates": total_updates,
        "updates_per_epoch": updates_per_epoch,
        "num_loaded_directions": 0 if directions is None else int(directions.shape[0]),
    }
    if accelerator.is_main_process:
        write_json(args.output_dir / "run_config.json", run_meta)

    metrics_history = []
    if accelerator.is_main_process:
        print("Initial validation...")
    init_metrics = evaluate(model, val_loader, accelerator)
    init_metrics["step"] = 0
    init_metrics["split"] = "val"
    if accelerator.is_main_process:
        metrics_history.append(init_metrics)
        print(f"step=0 val_loss={init_metrics['loss']:.4f} ppl={init_metrics['perplexity']:.2f}")

    model.train()
    global_step = 0
    running_ce = 0.0
    running_cons = 0.0
    running_tokens = 0
    t0 = time.time()
    subset_rng = random.Random(args.seed + 17 * accelerator.process_index)

    for epoch in range(args.num_epochs):
        for batch in train_loader:
            with accelerator.accumulate(model):
                ce_loss, cons_loss = run_train_step(
                    model,
                    batch,
                    accelerator=accelerator,
                    directions=directions,
                    consistency_weight=args.consistency_weight,
                    subset_min_size=args.subset_min_size,
                    subset_max_size=args.subset_max_size,
                    consistency_mutual=args.consistency_mutual,
                    consistency_topk=args.consistency_topk,
                    rng=subset_rng,
                    ablation_controller=ablation_controller,
                )

                n_tok = int((batch["labels"] != -100).sum().item())
                running_ce += float(ce_loss.item()) * n_tok
                running_cons += float(cons_loss.item()) * n_tok
                running_tokens += n_tok

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1

                if global_step % args.logging_steps == 0:
                    stats = torch.tensor(
                        [running_ce, running_cons, float(running_tokens)],
                        device=accelerator.device,
                        dtype=torch.float64,
                    )
                    stats = accelerator.gather(stats).reshape(accelerator.num_processes, 3).sum(dim=0)
                    tok = max(float(stats[2].item()), 1.0)
                    mean_ce = float(stats[0].item()) / tok
                    mean_cons = float(stats[1].item()) / tok
                    lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t0
                    if accelerator.is_main_process:
                        print(
                            f"epoch={epoch+1} step={global_step} "
                            f"ce={mean_ce:.4f} cons={mean_cons:.4f} "
                            f"total={mean_ce + args.consistency_weight * mean_cons:.4f} "
                            f"lr={lr:.2e} elapsed_s={elapsed:.1f}"
                        )
                        metrics_history.append(
                            {
                                "step": global_step,
                                "split": "train",
                                "loss": mean_ce + args.consistency_weight * mean_cons,
                                "ce_loss": mean_ce,
                                "consistency_loss": mean_cons,
                                "lr": lr,
                                "elapsed_s": elapsed,
                            }
                        )
                    running_ce = 0.0
                    running_cons = 0.0
                    running_tokens = 0

                if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                    val_metrics = evaluate(model, val_loader, accelerator)
                    val_metrics["step"] = global_step
                    val_metrics["split"] = "val"
                    if accelerator.is_main_process:
                        metrics_history.append(val_metrics)
                        print(
                            f"step={global_step} val_loss={val_metrics['loss']:.4f} "
                            f"ppl={val_metrics['perplexity']:.2f}"
                        )
                        write_json(args.output_dir / "metrics.json", {"history": metrics_history})

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    save_checkpoint(
                        accelerator,
                        model,
                        tokenizer,
                        args.output_dir,
                        f"checkpoint-{global_step}",
                        {**run_meta, "global_step": global_step},
                    )

        if accelerator.is_main_process:
            print(f"Finished epoch {epoch+1}/{args.num_epochs}")

    final_metrics = evaluate(model, val_loader, accelerator)
    final_metrics["step"] = global_step
    final_metrics["split"] = "val_final"
    if accelerator.is_main_process:
        metrics_history.append(final_metrics)
        print(
            f"final step={global_step} val_loss={final_metrics['loss']:.4f} "
            f"ppl={final_metrics['perplexity']:.2f}"
        )

    final_dir = save_checkpoint(
        accelerator,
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
    if accelerator.is_main_process:
        write_json(args.output_dir / "metrics.json", {"history": metrics_history})
        print(f"Saved Phase-0 checkpoint to {final_dir}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
