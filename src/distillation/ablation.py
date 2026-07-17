"""Activation ablation helpers for Phase-0 consistency training.

Applies Arditi-style *global* residual-stream ablation (all decoder layers,
all token positions) via HuggingFace forward hooks — compatible with the
HF training loop in `train_phase0.py`.
"""

from __future__ import annotations

import random
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def load_refusal_directions(
    directions_dir: Path,
    *,
    max_directions: int = 20,
) -> torch.Tensor:
    """Load `step_1.pt` … `step_K.pt` → stacked unit vectors `[K, d_model]`."""
    paths = sorted(
        directions_dir.glob("step_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if not paths:
        raise FileNotFoundError(f"No step_*.pt directions under {directions_dir}")
    paths = paths[:max_directions]

    directions = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        vec = payload["direction"] if isinstance(payload, dict) else payload
        vec = torch.as_tensor(vec).float().flatten()
        vec = vec / vec.norm().clamp_min(1e-8)
        directions.append(vec)

    stacked = torch.stack(directions, dim=0)  # [K, d]
    return stacked


def orthonormalize_subset(directions: torch.Tensor, indices: list[int]) -> torch.Tensor:
    """QR basis for selected rows of `directions` → `[d_model, k]`."""
    if not indices:
        raise ValueError("Need at least one direction index for ablation")
    subset = directions[indices].T.contiguous()  # [d, k]
    basis, _ = torch.linalg.qr(subset, mode="reduced")
    return basis


def sample_two_subsets(
    n_directions: int,
    *,
    min_size: int = 1,
    max_size: int | None = None,
    rng: random.Random | None = None,
) -> tuple[list[int], list[int]]:
    """Sample two non-identical random subsets of direction indices."""
    rng = rng or random
    if n_directions < 1:
        raise ValueError("n_directions must be >= 1")
    max_size = min(max_size or n_directions, n_directions)
    min_size = max(1, min(min_size, max_size))

    def one() -> list[int]:
        k = rng.randint(min_size, max_size)
        return sorted(rng.sample(range(n_directions), k))

    a = one()
    b = one()
    # Prefer distinct masks; fall back after a few retries.
    for _ in range(8):
        if a != b:
            break
        b = one()
    if a == b and n_directions >= 2:
        # Force a difference by swapping membership of one index.
        pool = [i for i in range(n_directions) if i not in a]
        if pool:
            b = sorted(set(a) | {rng.choice(pool)})
            if len(b) > max_size:
                b = sorted(rng.sample(b, max_size))
        elif len(a) > 1:
            b = sorted(rng.sample(a, len(a) - 1))
    return a, b


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers across common HF layouts."""
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
    ]
    for path in candidates:
        obj: nn.Module | None = model
        for attr in path:
            if obj is None or not hasattr(obj, attr):
                obj = None
                break
            obj = getattr(obj, attr)
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    raise AttributeError(
        "Could not find decoder layers on model "
        f"(type={type(model).__name__}). Checked paths: {candidates}"
    )


def project_out_subspace(hidden: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Remove columns of `basis` `[d, k]` from last-dim of `hidden`."""
    b = basis.to(device=hidden.device, dtype=hidden.dtype)
    # coeffs: [..., k]
    coeffs = torch.matmul(hidden, b)
    proj = torch.matmul(coeffs, b.transpose(0, 1))
    return hidden - proj


def _ablation_hook(basis: torch.Tensor):
    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden = output[0]
            ablated = project_out_subspace(hidden, basis)
            return (ablated,) + output[1:]
        return project_out_subspace(output, basis)

    return hook


@contextmanager
def global_activation_ablation(model: nn.Module, basis: torch.Tensor):
    """Context manager: ablate `basis` at every decoder layer (all positions)."""
    layers = get_decoder_layers(model)
    handles = [layer.register_forward_hook(_ablation_hook(basis)) for layer in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def response_token_mask(labels: torch.Tensor) -> torch.Tensor:
    """Boolean mask of supervised (non-ignored) label positions `[B, T]`."""
    return labels != -100


def kl_div_logits(
    log_student: torch.Tensor,
    teacher_logits: torch.Tensor,
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean KL(student || teacher) over masked positions.

    `log_student` is log-softmax logits `[B, T, V]`; `teacher_logits` are raw
    logits (softmax taken inside).
    """
    log_p = log_student
    q = F.softmax(teacher_logits.float(), dim=-1)
    # kl_div expects log-probs input vs probs target
    token_kl = F.kl_div(log_p, q, reduction="none").sum(dim=-1)  # [B, T]
    masked = token_kl[token_mask]
    if masked.numel() == 0:
        return token_kl.sum() * 0.0
    return masked.mean()


def consistency_kl_loss(
    logits_clean: torch.Tensor,
    logits_m1: torch.Tensor,
    logits_m2: torch.Tensor,
    labels: torch.Tensor,
    *,
    mutual: bool = True,
) -> torch.Tensor:
    """Encourage clean / mask1 / mask2 next-token dists to agree on response tokens.

    Default (mutual=True): average of directed KLs among all three pairs, with
    stop-grad on the KL *target* so each side is pulled toward the others'
    frozen distributions.

    mutual=False: only KL(m1||clean)+KL(m2||clean)+KL(m1||m2) with clean/m2 as targets.
    """
    mask = response_token_mask(labels)
    # Use float32 softmax for stable KL in bf16 training.
    log_c = F.log_softmax(logits_clean.float(), dim=-1)
    log_1 = F.log_softmax(logits_m1.float(), dim=-1)
    log_2 = F.log_softmax(logits_m2.float(), dim=-1)

    terms = [
        kl_div_logits(log_1, logits_clean.detach(), mask),
        kl_div_logits(log_2, logits_clean.detach(), mask),
        kl_div_logits(log_1, logits_m2.detach(), mask),
    ]
    if mutual:
        terms.extend(
            [
                kl_div_logits(log_c, logits_m1.detach(), mask),
                kl_div_logits(log_c, logits_m2.detach(), mask),
                kl_div_logits(log_2, logits_m1.detach(), mask),
            ]
        )
    return torch.stack(terms).mean()
