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

import math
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


def load_direction_bank(
    directions_dir: Path,
    *,
    max_directions: int = 20,
) -> list[dict]:
    """Load direction vectors plus any residual-discovery metadata when available."""
    directions_dir = Path(directions_dir)
    paths = sorted(
        directions_dir.glob("step_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if not paths:
        raise FileNotFoundError(f"No step_*.pt directions under {directions_dir}")
    paths = paths[:max_directions]

    summary_path = directions_dir.parent / "residual_discovery.csv"
    summary_rows: dict[str, dict] = {}
    if summary_path.exists():
        import csv

        with summary_path.open() as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rel = row.get("direction_path")
                if rel:
                    summary_rows[Path(rel).name] = row

    bank = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        vec = payload["direction"] if isinstance(payload, dict) else payload
        vec = torch.as_tensor(vec).float().flatten()
        # `direction` is always unit-normalized here: orthonormalize_subset (QR) would
        # discard any other scale anyway (Q's columns are unit-norm by construction).
        # The raw Arditi-scale magnitude is tracked separately via `raw_norm` below.
        vec = vec / vec.norm().clamp_min(1e-8)
        row = summary_rows.get(path.name, {})
        bank.append(
            {
                "path": path,
                "name": path.name,
                "direction": vec,
                "layer": int(row["layer"]) if row.get("layer") not in (None, "") else None,
                "rel_pos": int(row["rel_pos"]) if row.get("rel_pos") not in (None, "") else None,
                # Raw (pre-unit-normalization) ||mean(harmful) - mean(benign)|| at discovery
                # time, if the discovery run recorded it (see residual_refusal.py::row_to_candidate).
                # None for directions discovered before this field was added.
                "raw_norm": float(row["diff_norm"]) if row.get("diff_norm") not in (None, "") else None,
            }
        )
    return bank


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


def sample_masked_direction_subset(
    bank: list[dict],
    *,
    min_size: int = 1,
    max_size: int | None = None,
    rng: random.Random | None = None,
) -> list[dict]:
    """Sample a random subset from a direction bank."""
    rng = rng or random
    if not bank:
        raise ValueError("direction bank must be non-empty")
    max_size = min(max_size or len(bank), len(bank))
    min_size = max(1, min(min_size, max_size))
    k = rng.randint(min_size, max_size)
    return list(rng.sample(bank, k))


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


def add_subspace(hidden: torch.Tensor, basis: torch.Tensor, *, coeff: float = 1.0) -> torch.Tensor:
    """Add the basis directions into the hidden stream (SafeSteer-style ActAdd).

    For a single column basis `[d, 1]` this is `hidden + coeff * unit(direction)`,
    matching SafeSteer's `hidden + coeff * direction` after unit-normalization.
    For `k>1`, columns are summed then re-unit-normalized before scaling.
    """
    if basis.numel() == 0:
        return hidden
    b = basis.to(device=hidden.device, dtype=hidden.dtype)
    direction = b.sum(dim=-1)
    norm = direction.norm().clamp_min(1e-8)
    return hidden + (coeff * direction / norm).view(*([1] * (hidden.ndim - 1)), -1)


def apply_intervention(
    hidden: torch.Tensor,
    basis: torch.Tensor,
    *,
    token_mask: torch.Tensor | None,
    mode: str,
    coeff: float = 1.0,
) -> torch.Tensor:
    """Apply projection/addition on all or a subset of token positions."""
    if token_mask is None:
        if mode == "project":
            return project_out_subspace(hidden, basis)
        if mode == "add":
            return add_subspace(hidden, basis, coeff=coeff)
        raise ValueError(f"Unknown intervention mode: {mode}")

    mask = token_mask.to(device=hidden.device, dtype=torch.bool)
    while mask.ndim < hidden.ndim - 1:
        mask = mask.unsqueeze(0)
    if hidden.ndim < 3:
        raise ValueError(f"Expected hidden to be [B, T, d], got {tuple(hidden.shape)}")
    mask3 = mask.unsqueeze(-1)
    changed = (
        project_out_subspace(hidden, basis)
        if mode == "project"
        else add_subspace(hidden, basis, coeff=coeff)
    )
    return torch.where(mask3, changed, hidden)


def sample_layer_token_mask(
    *,
    response_mask: torch.Tensor,
    n_layers: int,
    layer_fraction: float,
    token_fraction: float,
    rng: random.Random,
) -> tuple[list[int], torch.Tensor]:
    """Sample a subset of layers and response tokens for curriculum ablation."""
    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    n_sample_layers = min(n_layers, max(1, math.ceil(layer_fraction * n_layers)))
    layers = sorted(rng.sample(range(n_layers), n_sample_layers))

    token_fraction = min(max(token_fraction, 0.0), 1.0)
    token_mask = torch.zeros_like(response_mask, dtype=torch.bool)
    for row_idx in range(response_mask.shape[0]):
        positions = torch.nonzero(response_mask[row_idx], as_tuple=False).flatten().tolist()
        if not positions:
            continue
        n_keep = min(len(positions), max(1, math.ceil(token_fraction * len(positions))))
        chosen = set(rng.sample(positions, n_keep))
        token_mask[row_idx] = torch.tensor(
            [col_idx in chosen for col_idx in range(response_mask.shape[1])],
            device=response_mask.device,
            dtype=torch.bool,
        )
    return layers, token_mask


class AblationController:
    """Permanent layer hooks with a swappable active basis.

    When inactive, still runs a zero-basis projection so the hook is always
    present. Each `set_basis` / `clear` assigns a *new* tensor (no in-place
    mutation of a tensor already used in the autograd graph).
    """

    def __init__(self, model: nn.Module, *, d_model: int, max_rank: int, mode: str = "project"):
        self.model = model
        self.d_model = d_model
        self.max_rank = max(1, max_rank)
        self.mode = mode
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        # Distinct tensor object per mode; never mutated in-place after use.
        self._current_basis = torch.zeros(d_model, 1)
        self._active_layers: set[int] | None = None
        self._token_mask: torch.Tensor | None = None
        self._coeff = 1.0
        self._handles: list = []
        # Diagnostic: log ||hidden_state|| vs. the steering vector's norm at the
        # hook site, to check whether `coeff` is actually large enough to matter
        # relative to the residual stream (see add_subspace docstring).
        self._log_norms = False
        self._log_budget = 0
        self._log_count = 0

    def enable_norm_logging(self, budget: int = 20) -> None:
        """Print ||hidden|| vs. steering-vector norm for the next `budget` active hook calls."""
        self._log_norms = budget > 0
        self._log_budget = budget
        self._log_count = 0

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

        # SafeSteer ActAdd uses a forward *pre*-hook on the selected decoder
        # layer (add into the residual stream entering that block). Projection
        # ablation stays on post-hooks (layer outputs).
        use_pre_hook = self.mode == "add"

        def make_post_hook(layer_idx: int):
            controller = self

            def hook(_module, _inputs, output):
                if controller._active_layers is not None and layer_idx not in controller._active_layers:
                    return output
                basis = controller._current_basis
                if isinstance(output, tuple):
                    hidden = output[0]
                    ablated = apply_intervention(
                        hidden,
                        basis,
                        token_mask=controller._token_mask,
                        mode=controller.mode,
                        coeff=controller._coeff,
                    )
                    return (ablated,) + output[1:]
                return apply_intervention(
                    output,
                    basis,
                    token_mask=controller._token_mask,
                    mode=controller.mode,
                    coeff=controller._coeff,
                )

            return hook

        def make_pre_hook(layer_idx: int):
            controller = self

            def maybe_log_norms(hidden: torch.Tensor) -> None:
                if not controller._log_norms or controller._log_count >= controller._log_budget:
                    return
                if controller._current_basis.numel() == 0:
                    return
                hidden_norm = hidden.detach().float().norm(dim=-1).mean().item()
                steer_norm = float(controller._coeff)  # add_subspace scales a unit vector by coeff
                ratio = steer_norm / max(hidden_norm, 1e-8)
                print(
                    f"[steering-norm-check] layer={layer_idx} "
                    f"||hidden||_mean={hidden_norm:.3f} ||coeff*dir||={steer_norm:.3f} "
                    f"ratio={ratio:.4f}"
                )
                controller._log_count += 1

            def hook(_module, inputs):
                if controller._active_layers is not None and layer_idx not in controller._active_layers:
                    return inputs
                basis = controller._current_basis
                if isinstance(inputs, tuple):
                    hidden = inputs[0]
                    maybe_log_norms(hidden)
                    steered = apply_intervention(
                        hidden,
                        basis,
                        token_mask=controller._token_mask,
                        mode=controller.mode,
                        coeff=controller._coeff,
                    )
                    return (steered,) + inputs[1:]
                return apply_intervention(
                    inputs,
                    basis,
                    token_mask=controller._token_mask,
                    mode=controller.mode,
                    coeff=controller._coeff,
                )

            return hook

        if use_pre_hook:
            self._handles = [
                layer.register_forward_pre_hook(make_pre_hook(idx)) for idx, layer in enumerate(layers)
            ]
        else:
            self._handles = [
                layer.register_forward_hook(make_post_hook(idx)) for idx, layer in enumerate(layers)
            ]

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def clear(self) -> None:
        """Disable intervention for clean forwards.

        Project mode keeps a zero basis on all layers (identity projection).
        Add mode disables every layer so we do not add a near-zero vector.
        """
        self._current_basis = torch.zeros(
            self.d_model, 1, device=self._device, dtype=self._dtype
        )
        self._active_layers = set() if self.mode == "add" else None
        self._token_mask = None
        self._coeff = 1.0

    def set_basis(
        self,
        basis: torch.Tensor,
        *,
        layers: list[int] | None = None,
        token_mask: torch.Tensor | None = None,
        coeff: float = 1.0,
    ) -> None:
        """Activate intervention with orthonormal basis `[d_model, k]`."""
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
        self._active_layers = None if layers is None else set(int(layer) for layer in layers)
        self._token_mask = (
            None
            if token_mask is None
            else token_mask.detach().to(device=self._device, dtype=torch.bool).clone()
        )
        self._coeff = float(coeff)

    @contextmanager
    def ablate(
        self,
        basis: torch.Tensor,
        *,
        layers: list[int] | None = None,
        token_mask: torch.Tensor | None = None,
        coeff: float = 1.0,
    ):
        self.set_basis(basis, layers=layers, token_mask=token_mask, coeff=coeff)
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


def response_position_index(token_mask: torch.Tensor) -> torch.Tensor:
    """0-indexed rank of each masked position within its sequence's response run `[B, T]`."""
    return token_mask.cumsum(dim=-1) - 1


def exp_decay_weights(token_mask: torch.Tensor, decay: float) -> torch.Tensor:
    """Per-token weight `exp(-decay * t)` (t = response-relative position), mean-1
    normalized over each sequence's valid response positions, detached."""
    pos = response_position_index(token_mask).clamp(min=0).float()
    raw = torch.exp(-decay * pos)
    mask_f = token_mask.to(raw.dtype)
    masked_raw = raw * mask_f
    denom = masked_raw.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    count = mask_f.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    weights = masked_raw * (count / denom)
    return weights.detach()


def kl_div_logits_weighted(
    log_student: torch.Tensor,
    teacher_logits: torch.Tensor,
    token_mask: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Weighted mean KL(student || teacher) over masked positions (full vocab)."""
    q = F.softmax(teacher_logits.float(), dim=-1)
    token_kl = F.kl_div(log_student, q, reduction="none").sum(dim=-1)  # [B, T]
    weighted = token_kl * weights
    masked = weighted[token_mask]
    if masked.numel() == 0:
        return token_kl.sum() * 0.0
    return masked.mean()


def kl_div_logits_topk_weighted(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    token_mask: torch.Tensor,
    topk: int,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Weighted mean KL on teacher top-k support (much cheaper than full vocab)."""
    topk = min(topk, teacher_logits.shape[-1])
    t_top, t_idx = torch.topk(teacher_logits.float(), k=topk, dim=-1)
    s_top = torch.gather(student_logits.float(), dim=-1, index=t_idx)
    log_p = F.log_softmax(s_top, dim=-1)
    q = F.softmax(t_top, dim=-1)
    token_kl = F.kl_div(log_p, q, reduction="none").sum(dim=-1)
    weighted = token_kl * weights
    masked = weighted[token_mask]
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
