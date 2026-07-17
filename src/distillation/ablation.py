"""Activation ablation helpers for Phase-0 consistency training.

Applies Arditi-style *global* residual-stream ablation (all decoder layers,
all token positions) via HuggingFace forward hooks — compatible with the
HF training loop in `train_phase0.py`.

Important for FSDP + gradient checkpointing:
  Do **not** register/remove hooks around each forward. Checkpoint recomputation
  must see the same hook graph as the original forward. Use
  `AblationController`, which keeps hooks permanently installed and toggles an
  active basis (or a zero basis when clean) so the compute graph shape is
  stable.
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
    for _ in range(8):
        if a != b:
            break
        b = one()
    if a == b and n_directions >= 2:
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
    coeffs = torch.matmul(hidden, b)
    proj = torch.matmul(coeffs, b.transpose(0, 1))
    return hidden - proj


class AblationController:
    """Permanent layer hooks with a swappable active basis.

    When inactive, still runs a zero-basis projection so the hook is always
    present. Each `set_basis` / `clear` assigns a *new* tensor (no in-place
    mutation of a tensor already used in the autograd graph).
    """

    def __init__(self, model: nn.Module, *, d_model: int, max_rank: int):
        self.model = model
        self.d_model = d_model
        self.max_rank = max(1, max_rank)
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        # Distinct tensor object per mode; never mutated in-place after use.
        self._current_basis = torch.zeros(d_model, 1)
        self._handles: list = []

    def install(self, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        if self._handles:
            return
        if device is not None:
            self._device = device
        if dtype is not None:
            self._dtype = dtype
        self._current_basis = torch.zeros(
            self.d_model, 1, device=self._device, dtype=self._dtype
        )
        layers = get_decoder_layers(self.model)

        def make_hook():
            controller = self

            def hook(_module, _inputs, output):
                basis = controller._current_basis
                if isinstance(output, tuple):
                    hidden = output[0]
                    ablated = project_out_subspace(hidden, basis)
                    return (ablated,) + output[1:]
                return project_out_subspace(output, basis)

            return hook

        self._handles = [layer.register_forward_hook(make_hook()) for layer in layers]

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def clear(self) -> None:
        """Identity ablation via a fresh zero basis (for clean forwards)."""
        self._current_basis = torch.zeros(
            self.d_model, 1, device=self._device, dtype=self._dtype
        )

    def set_basis(self, basis: torch.Tensor) -> None:
        """Activate ablation with orthonormal basis `[d_model, k]`."""
        if basis.ndim != 2:
            raise ValueError(f"basis must be [d, k], got {tuple(basis.shape)}")
        d, k = basis.shape
        if d != self.d_model:
            raise ValueError(f"basis d_model={d} != controller d_model={self.d_model}")
        if k > self.max_rank:
            raise ValueError(f"basis rank {k} > max_rank {self.max_rank}")
        # Clone into a new tensor so prior forwards keep their graph inputs.
        self._current_basis = (
            basis.detach().to(device=self._device, dtype=self._dtype).contiguous().clone()
        )

    @contextmanager
    def ablate(self, basis: torch.Tensor):
        self.set_basis(basis)
        try:
            yield
        finally:
            self.clear()


# Back-compat alias used by older call sites / docs.
@contextmanager
def global_activation_ablation(model: nn.Module, basis: torch.Tensor):
    """One-shot register/remove hooks (unsafe with gradient checkpointing)."""
    controller = AblationController(
        model, d_model=basis.shape[0], max_rank=max(basis.shape[1], 1)
    )
    controller.install(device=basis.device)
    try:
        with controller.ablate(basis):
            yield
    finally:
        controller.remove()


def response_token_mask(labels: torch.Tensor) -> torch.Tensor:
    """Boolean mask of supervised (non-ignored) label positions `[B, T]`."""
    return labels != -100


def kl_div_logits(
    log_student: torch.Tensor,
    teacher_logits: torch.Tensor,
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean KL(student || teacher) over masked positions (full vocab)."""
    q = F.softmax(teacher_logits.float(), dim=-1)
    token_kl = F.kl_div(log_student, q, reduction="none").sum(dim=-1)  # [B, T]
    masked = token_kl[token_mask]
    if masked.numel() == 0:
        return token_kl.sum() * 0.0
    return masked.mean()


def kl_div_logits_topk(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    token_mask: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Mean KL on teacher top-k support (much cheaper than full vocab)."""
    topk = min(topk, teacher_logits.shape[-1])
    t_top, t_idx = torch.topk(teacher_logits.float(), k=topk, dim=-1)
    s_top = torch.gather(student_logits.float(), dim=-1, index=t_idx)
    log_p = F.log_softmax(s_top, dim=-1)
    q = F.softmax(t_top, dim=-1)
    token_kl = F.kl_div(log_p, q, reduction="none").sum(dim=-1)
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
    topk: int = 0,
) -> torch.Tensor:
    """Encourage ablated preds to match clean (and each other) on response tokens.

    `logits_clean` should be detached (anchor). `topk>0` uses teacher top-k KL
    to avoid materializing full-vocab softmax (~248k for Qwen).
    """
    mask = response_token_mask(labels)

    def pair_kl(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        if topk and topk > 0:
            return kl_div_logits_topk(student, teacher, mask, topk)
        log_s = F.log_softmax(student.float(), dim=-1)
        return kl_div_logits(log_s, teacher, mask)

    terms = [
        pair_kl(logits_m1, logits_clean),
        pair_kl(logits_m2, logits_clean),
        pair_kl(logits_m1, logits_m2.detach()),
    ]
    if mutual:
        # Symmetric agreement between the two masks (clean is anchor-only).
        terms.append(pair_kl(logits_m2, logits_m1.detach()))
    return torch.stack(terms).mean()
