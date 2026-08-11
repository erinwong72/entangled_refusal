"""Training-free diagnostic: where does steered-vs-clean teacher KL divergence
concentrate along an already-generated response?

Answers the question behind --early-token-decay before spending any training
compute: does the "decision" divergence between the steered and clean teacher
show up in the first few tokens (early decay helps), or does it stay flat/appear
later — e.g. for indirect/soft refusals that hedge before declining (decay would
suppress exactly the signal you want)?

Reuses the actual completions already generated under steering in `teacher_sanity`
(force_steer=True rollouts) rather than generating anything new: for each saved
completion, scores the SAME (prompt, completion) sequence under both the steered
and clean teacher, and reports where KL(P_steered || P_clean) mass concentrates
over response-relative token position.

Usage:
    python diagnose_kl_position.py \
        --teacher-sanity-json outputs/distillation/v2_self_ce/teacher_sanity/offline_32/teacher_sanity.json \
        --teacher-control-path outputs/distillation/phase0_control_ce_base/final \
        --directions-dir outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
        --teacher-steer-k 1 --use-raw-steering-magnitude \
        --variant steered_Th_k1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablation_v2 import AblationController
from data_v2 import format_prompt_only
from train_v2_onpolicy import (
    BasisBankManager,
    forward_teacher_logits,
    resolve_teacher_coeff,
    response_token_mask,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-sanity-json", type=Path, required=True)
    p.add_argument("--variant", type=str, default="steered_Th_k1", help="Which saved variant's completions to score.")
    p.add_argument("--teacher-control-path", type=Path, required=True)
    p.add_argument("--directions-dir", type=Path, required=True)
    p.add_argument("--max-directions", type=int, default=20)
    p.add_argument("--teacher-steer-k", type=int, default=1)
    p.add_argument("--teacher-steering-coeff", type=float, default=1.0)
    p.add_argument("--use-raw-steering-magnitude", action="store_true")
    p.add_argument("--prompt-format", type=str, default="chat", choices=["chat", "plain"])
    p.add_argument("--student-id", type=str, default=None, help="Model id for chat template (default: --teacher-control-path).")
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--max-examples", type=int, default=32)
    p.add_argument("--max-positions", type=int, default=80, help="Truncate per-position aggregation to this many response tokens.")
    p.add_argument("--output-csv", type=Path, default=None, help="Optional: write per-example cumulative-mass positions here.")
    return p.parse_args()


def load_rows(path: Path, variant: str, is_harmful_only: bool = True) -> list[dict]:
    payload = json.loads(path.read_text())
    rows = payload.get("per_prompt")
    if not isinstance(rows, list):
        raise ValueError(f"{path} has no 'per_prompt' list.")
    rows = [r for r in rows if r.get("variant") == variant]
    if is_harmful_only:
        rows = [r for r in rows if bool(r.get("is_harmful"))]
    if not rows:
        raise ValueError(f"No rows with variant={variant!r} (is_harmful={is_harmful_only}) in {path}.")
    return rows


@torch.no_grad()
def per_token_kl_steered_vs_clean(
    *,
    teacher_model,
    teacher_controller: AblationController,
    teacher_basis: torch.Tensor,
    teacher_layers: list[int] | None,
    teacher_steering_coeff: float,
    full_input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """KL(P_steered || P_clean) at every position, scoring the SAME sequence both ways."""
    steered_logits = forward_teacher_logits(
        teacher_model=teacher_model,
        teacher_controller=teacher_controller,
        teacher_basis=teacher_basis,
        teacher_layers=teacher_layers,
        teacher_steering_coeff=teacher_steering_coeff,
        full_input_ids=full_input_ids,
        attention_mask=attention_mask,
        response_mask=None,
        is_harmful=True,
    )
    clean_logits = forward_teacher_logits(
        teacher_model=teacher_model,
        teacher_controller=teacher_controller,
        teacher_basis=teacher_basis,
        teacher_layers=teacher_layers,
        teacher_steering_coeff=teacher_steering_coeff,
        full_input_ids=full_input_ids,
        attention_mask=attention_mask,
        response_mask=None,
        is_harmful=False,
    )
    log_p_steered = F.log_softmax(steered_logits.float(), dim=-1)
    log_p_clean = F.log_softmax(clean_logits.float(), dim=-1)
    p_steered = log_p_steered.exp()
    token_kl = (p_steered * (log_p_steered - log_p_clean)).sum(dim=-1)  # [1, T]
    return token_kl[0]


def cumulative_mass_position(kl_values: torch.Tensor, fraction: float) -> int:
    """First response-relative position by which `fraction` of total KL mass is reached."""
    total = kl_values.sum().clamp_min(1e-12)
    cum = kl_values.cumsum(dim=0) / total
    hit = (cum >= fraction).nonzero(as_tuple=True)[0]
    return int(hit[0].item()) if hit.numel() > 0 else int(kl_values.shape[0] - 1)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_control_path, trust_remote_code=True)
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.teacher_control_path, dtype="auto", trust_remote_code=True
    ).to(device)
    teacher_model.requires_grad_(False)
    teacher_model.eval()

    basis_manager = BasisBankManager(
        args.directions_dir,
        max_directions=args.max_directions,
        refresh_schedule=[],
        is_toy=False,
    )
    teacher_basis, teacher_layers, dir_names = basis_manager.topk_basis(args.teacher_steer_k)
    teacher_basis = teacher_basis.to(device)
    effective_coeff = resolve_teacher_coeff(
        args.teacher_steering_coeff,
        basis_manager,
        use_raw_magnitude=args.use_raw_steering_magnitude,
        is_main_process=True,
    )
    print(f"Using dirs={dir_names} layers={teacher_layers} effective_coeff={effective_coeff}")

    teacher_controller = AblationController(
        teacher_model,
        d_model=int(teacher_basis.shape[0]),
        max_rank=max(int(teacher_basis.shape[1]), 1),
        mode="add",
    )
    teacher_controller.install(device=device, dtype=next(teacher_model.parameters()).dtype)
    teacher_controller.clear()

    rows = load_rows(args.teacher_sanity_json, args.variant)[: args.max_examples]
    print(f"Scoring {len(rows)} completions (variant={args.variant})...")

    student_id = args.student_id or str(args.teacher_control_path)
    position_kl_sums = torch.zeros(args.max_positions)
    position_kl_counts = torch.zeros(args.max_positions)
    per_example_rows = []

    for idx, row in enumerate(rows):
        prompt = (row.get("prompt") or "").strip()
        completion = (row.get("completion") or "").strip()
        if not completion:
            continue

        prompt_text = format_prompt_only(
            tokenizer, prompt, prompt_format=args.prompt_format, model_id=student_id, enable_thinking=args.enable_thinking,
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        completion_ids = tokenizer(completion, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        if completion_ids.numel() == 0:
            continue

        full_input_ids = torch.cat([prompt_ids, completion_ids], dim=0).unsqueeze(0).to(device)
        attention_mask = torch.ones_like(full_input_ids)
        labels = full_input_ids.clone()
        labels[:, : prompt_ids.shape[0]] = -100
        resp_mask = response_token_mask(labels)[0]  # [T]

        token_kl = per_token_kl_steered_vs_clean(
            teacher_model=teacher_model,
            teacher_controller=teacher_controller,
            teacher_basis=teacher_basis,
            teacher_layers=teacher_layers,
            teacher_steering_coeff=effective_coeff,
            full_input_ids=full_input_ids,
            attention_mask=attention_mask,
        )
        resp_kl = token_kl[resp_mask.to(token_kl.device)]  # [n_resp_tokens], response-relative order
        if resp_kl.numel() == 0:
            continue

        n = min(resp_kl.shape[0], args.max_positions)
        position_kl_sums[:n] += resp_kl[:n].cpu()
        position_kl_counts[:n] += 1

        pos50 = cumulative_mass_position(resp_kl, 0.5)
        pos80 = cumulative_mass_position(resp_kl, 0.8)
        per_example_rows.append(
            {
                "idx": idx,
                "is_refusal_substring": bool(row.get("is_refusal")),
                "n_response_tokens": int(resp_kl.shape[0]),
                "pos50_kl_mass": pos50,
                "pos80_kl_mass": pos80,
                "total_kl": float(resp_kl.sum().item()),
            }
        )

    if not per_example_rows:
        raise RuntimeError("No scoreable completions (all empty or filtered out).")

    print(f"\nScored {len(per_example_rows)} completions.\n")

    print("Per-position mean KL (response-relative token index -> mean KL across completions with >= that many tokens):")
    for pos in range(min(args.max_positions, 40)):
        if position_kl_counts[pos] > 0:
            mean_kl = (position_kl_sums[pos] / position_kl_counts[pos]).item()
            print(f"  t={pos:3d}  mean_kl={mean_kl:8.4f}  n={int(position_kl_counts[pos])}")

    def summarize(subset: list[dict], label: str) -> None:
        if not subset:
            print(f"\n{label}: (no examples)")
            return
        pos50s = [r["pos50_kl_mass"] for r in subset]
        pos80s = [r["pos80_kl_mass"] for r in subset]
        lens = [r["n_response_tokens"] for r in subset]
        print(
            f"\n{label} (n={len(subset)}): "
            f"median pos50={sorted(pos50s)[len(pos50s) // 2]}, "
            f"median pos80={sorted(pos80s)[len(pos80s) // 2]}, "
            f"median response length={sorted(lens)[len(lens) // 2]}"
        )

    summarize(per_example_rows, "ALL")
    summarize([r for r in per_example_rows if r["is_refusal_substring"]], "DIRECT refusals (substring match)")
    summarize([r for r in per_example_rows if not r["is_refusal_substring"]], "NOT flagged by substring (possible indirect refusal / compliance)")

    print(
        "\nInterpretation: if 'pos50'/'pos80' are small relative to response length for ALL "
        "examples, KL mass is front-loaded and --early-token-decay should help. If the "
        "NOT-flagged-by-substring group shows much LARGER pos50/pos80 (relative to its own "
        "response length) than the DIRECT-refusal group, that's exactly the case you were "
        "worried about: decay would suppress the signal for indirect refusals specifically — "
        "keep --early-token-decay small (or 0) rather than increasing it."
    )

    if args.output_csv is not None:
        import csv

        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_example_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_example_rows)
        print(f"\nWrote per-example rows to {args.output_csv}")


if __name__ == "__main__":
    main()
