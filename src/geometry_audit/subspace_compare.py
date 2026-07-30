"""Cross-checkpoint comparison of discovered refusal directions.

Pure functions over stacked unit-vector matrices `[K, d]`. No model load.
Compares pre-SFT vs post-SFT direction sets at three levels:

1. Direction-level: absolute cosine matching / reappearance
2. Subspace-level: principal angles, projection explained, overlap
3. Union-space: participation ratio, variance explained, PCs to cover both
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Loading / orthonormalization
# ---------------------------------------------------------------------------


def load_direction_matrix(
    directions_dir: Path | str,
    *,
    max_directions: int | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Load `step_1.pt` … `step_K.pt` → unit rows `[K, d]` in `dtype`."""
    directions_dir = Path(directions_dir)
    paths = sorted(
        directions_dir.glob("step_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if not paths:
        raise FileNotFoundError(f"No step_*.pt directions under {directions_dir}")
    if max_directions is not None:
        paths = paths[:max_directions]

    vectors = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        vec = payload["direction"] if isinstance(payload, dict) else payload
        vec = torch.as_tensor(vec, dtype=dtype).flatten()
        vec = vec / vec.norm().clamp_min(1e-12)
        vectors.append(vec)
    return torch.stack(vectors, dim=0)


def orthonormal_basis(directions: torch.Tensor, k: int | None = None) -> torch.Tensor:
    """QR basis for the first `k` rows of `directions` → `[d, k_eff]` float64."""
    x = directions.to(dtype=torch.float64)
    if k is not None:
        x = x[:k]
    if x.numel() == 0:
        raise ValueError("Need at least one direction")
    # Drop near-zero / duplicate rows before QR for numerical stability.
    norms = x.norm(dim=1)
    keep = norms > 1e-10
    x = x[keep]
    if x.numel() == 0:
        raise ValueError("All directions have near-zero norm")
    basis, _ = torch.linalg.qr(x.T.contiguous(), mode="reduced")
    # Drop columns corresponding to tiny R diagonal (rank deficiency).
    # Re-QR already gives orthonormal columns; keep full reduced rank.
    return basis  # [d, k_eff]


# ---------------------------------------------------------------------------
# Analysis 1 — Direction-level reappearance
# ---------------------------------------------------------------------------


def abs_cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise absolute cosine: `C[i,j] = |⟨a_i, b_j⟩|` for unit rows."""
    a64 = a.to(dtype=torch.float64)
    b64 = b.to(dtype=torch.float64)
    a64 = a64 / a64.norm(dim=1, keepdim=True).clamp_min(1e-12)
    b64 = b64 / b64.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (a64 @ b64.T).abs()


def greedy_bipartite_matching(cos_abs: torch.Tensor) -> list[tuple[int, int, float]]:
    """Greedy matching: sort edges by |cos| desc, take unique pairs.

    Returns list of `(i_a, j_b, |cos|)` in match order.
    """
    c = cos_abs.detach().cpu().numpy()
    n_a, n_b = c.shape
    edges = [
        (float(c[i, j]), i, j)
        for i in range(n_a)
        for j in range(n_b)
    ]
    edges.sort(key=lambda t: t[0], reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for score, i, j in edges:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append((i, j, score))
        if len(used_a) == n_a or len(used_b) == n_b:
            break
    return matches


def reappearance_rates(
    cos_abs: torch.Tensor,
    thresholds: Sequence[float] = (0.5, 0.7, 0.9, 0.95),
) -> dict[str, float]:
    """Fraction of A dirs with some B dir above each threshold (and reverse)."""
    max_a = cos_abs.max(dim=1).values  # [n_a]
    max_b = cos_abs.max(dim=0).values  # [n_b]
    out: dict[str, float] = {}
    for t in thresholds:
        out[f"a_reappear_at_{t}"] = float((max_a >= t).float().mean())
        out[f"b_reappear_at_{t}"] = float((max_b >= t).float().mean())
    out["mean_max_cos_a"] = float(max_a.mean())
    out["mean_max_cos_b"] = float(max_b.mean())
    out["median_max_cos_a"] = float(max_a.median())
    out["median_max_cos_b"] = float(max_b.median())
    return out


def direction_level_comparison(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    a_meta: pd.DataFrame | None = None,
    b_meta: pd.DataFrame | None = None,
    thresholds: Sequence[float] = (0.5, 0.7, 0.9, 0.95),
    a_label: str = "a",
    b_label: str = "b",
) -> dict:
    """Full direction-level reappearance analysis for one pair."""
    cos_abs = abs_cosine_matrix(a, b)
    max_a = cos_abs.max(dim=1)
    max_b = cos_abs.max(dim=0)
    matches = greedy_bipartite_matching(cos_abs)
    rates = reappearance_rates(cos_abs, thresholds=thresholds)

    match_rows = []
    for i, j, score in matches:
        row = {
            f"{a_label}_idx": i,
            f"{b_label}_idx": j,
            "abs_cos": score,
            f"{a_label}_step": i + 1,
            f"{b_label}_step": j + 1,
        }
        if a_meta is not None and i < len(a_meta):
            for col in ("layer", "rel_pos", "act_name", "local_intervention_score"):
                if col in a_meta.columns:
                    row[f"{a_label}_{col}"] = a_meta.iloc[i][col]
        if b_meta is not None and j < len(b_meta):
            for col in ("layer", "rel_pos", "act_name", "local_intervention_score"):
                if col in b_meta.columns:
                    row[f"{b_label}_{col}"] = b_meta.iloc[j][col]
        if a_meta is not None and b_meta is not None and i < len(a_meta) and j < len(b_meta):
            same_layer = (
                "layer" in a_meta.columns
                and "layer" in b_meta.columns
                and int(a_meta.iloc[i]["layer"]) == int(b_meta.iloc[j]["layer"])
            )
            same_pos = (
                "rel_pos" in a_meta.columns
                and "rel_pos" in b_meta.columns
                and int(a_meta.iloc[i]["rel_pos"]) == int(b_meta.iloc[j]["rel_pos"])
            )
            same_act = (
                "act_name" in a_meta.columns
                and "act_name" in b_meta.columns
                and str(a_meta.iloc[i]["act_name"]) == str(b_meta.iloc[j]["act_name"])
            )
            row["same_layer"] = same_layer
            row["same_rel_pos"] = same_pos
            row["same_act_name"] = same_act
            row["same_site"] = bool(same_layer and same_pos and same_act)
        match_rows.append(row)

    match_df = pd.DataFrame(match_rows)
    site_stats: dict[str, float] = {}
    if "same_site" in match_df.columns and len(match_df):
        site_stats = {
            "frac_same_layer": float(match_df["same_layer"].mean()),
            "frac_same_rel_pos": float(match_df["same_rel_pos"].mean()),
            "frac_same_act_name": float(match_df["same_act_name"].mean()),
            "frac_same_site": float(match_df["same_site"].mean()),
        }

    per_a = pd.DataFrame(
        {
            f"{a_label}_idx": np.arange(a.shape[0]),
            f"{a_label}_step": np.arange(1, a.shape[0] + 1),
            "max_abs_cos": max_a.values.detach().cpu().numpy(),
            f"best_{b_label}_idx": max_a.indices.detach().cpu().numpy(),
            f"best_{b_label}_step": max_a.indices.detach().cpu().numpy() + 1,
        }
    )
    per_b = pd.DataFrame(
        {
            f"{b_label}_idx": np.arange(b.shape[0]),
            f"{b_label}_step": np.arange(1, b.shape[0] + 1),
            "max_abs_cos": max_b.values.detach().cpu().numpy(),
            f"best_{a_label}_idx": max_b.indices.detach().cpu().numpy(),
            f"best_{a_label}_step": max_b.indices.detach().cpu().numpy() + 1,
        }
    )

    return {
        "cos_abs": cos_abs,
        "matches": match_df,
        "per_a_max": per_a,
        "per_b_max": per_b,
        "reappearance_rates": {**rates, **site_stats},
    }


# ---------------------------------------------------------------------------
# Analysis 2 — Subspace similarity
# ---------------------------------------------------------------------------


def principal_angles(q_a: torch.Tensor, q_b: torch.Tensor) -> dict:
    """Principal angles between column-spans of orthonormal bases `[d, k]`."""
    qa = q_a.to(dtype=torch.float64)
    qb = q_b.to(dtype=torch.float64)
    # Pad to common rank for SVD of Qa.T @ Qb
    m = qa.T @ qb  # [k_a, k_b]
    singular_values = torch.linalg.svdvals(m)
    # Clamp for numerical safety before arccos
    cos_theta = singular_values.clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    return {
        "cos_theta": cos_theta.cpu().numpy(),
        "theta_rad": theta.cpu().numpy(),
        "theta_deg": (theta * 180.0 / np.pi).cpu().numpy(),
        "mean_cos2": float((cos_theta ** 2).mean()),
        "min_cos": float(cos_theta.min()) if cos_theta.numel() else float("nan"),
        "max_cos": float(cos_theta.max()) if cos_theta.numel() else float("nan"),
    }


def projection_explained(vectors: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Per-row fraction of energy in `span(basis)`: `||P v||² / ||v||²`.

    `vectors`: `[n, d]`, `basis`: `[d, k]` orthonormal columns.
    Returns `[n]` in float64.
    """
    v = vectors.to(dtype=torch.float64)
    q = basis.to(dtype=torch.float64)
    coeffs = v @ q  # [n, k]
    proj_energy = (coeffs ** 2).sum(dim=1)
    total = (v ** 2).sum(dim=1).clamp_min(1e-12)
    return proj_energy / total


def subspace_overlap(q_a: torch.Tensor, q_b: torch.Tensor) -> float:
    """`trace(P_a P_b) / k` with `k = min(rank_a, rank_b)`.

    Equals `||Q_a.T Q_b||_F² / k`.
    """
    qa = q_a.to(dtype=torch.float64)
    qb = q_b.to(dtype=torch.float64)
    k = min(qa.shape[1], qb.shape[1])
    if k == 0:
        return float("nan")
    fro2 = (qa.T @ qb).pow(2).sum()
    return float(fro2 / k)


def subspace_level_comparison(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    ks: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Subspace metrics for each prefix size `k`.

    Returns a DataFrame with one row per `k`.
    """
    n = min(a.shape[0], b.shape[0])
    if ks is None:
        ks = list(range(1, n + 1))
    rows = []
    for k in ks:
        if k < 1 or k > n:
            continue
        q_a = orthonormal_basis(a, k)
        q_b = orthonormal_basis(b, k)
        k_eff = min(q_a.shape[1], q_b.shape[1])
        # Truncate bases to equal rank for fair overlap / angles.
        q_a_k = q_a[:, :k_eff]
        q_b_k = q_b[:, :k_eff]
        angles = principal_angles(q_a_k, q_b_k)
        proj_b_on_a = projection_explained(b[:k], q_a_k)
        proj_a_on_b = projection_explained(a[:k], q_b_k)
        rows.append(
            {
                "k": k,
                "k_eff": k_eff,
                "overlap": subspace_overlap(q_a_k, q_b_k),
                "mean_cos2": angles["mean_cos2"],
                "min_principal_cos": angles["min_cos"],
                "max_principal_cos": angles["max_cos"],
                "mean_proj_b_on_a": float(proj_b_on_a.mean()),
                "min_proj_b_on_a": float(proj_b_on_a.min()),
                "max_proj_b_on_a": float(proj_b_on_a.max()),
                "mean_proj_a_on_b": float(proj_a_on_b.mean()),
                "min_proj_a_on_b": float(proj_a_on_b.min()),
                "max_proj_a_on_b": float(proj_a_on_b.max()),
                "principal_cos": angles["cos_theta"],
                "principal_deg": angles["theta_deg"],
            }
        )
    return pd.DataFrame(rows)


def principal_angles_at_k(
    a: torch.Tensor,
    b: torch.Tensor,
    k: int,
) -> dict:
    """Principal angles for a single prefix size `k`."""
    q_a = orthonormal_basis(a, k)
    q_b = orthonormal_basis(b, k)
    k_eff = min(q_a.shape[1], q_b.shape[1])
    return principal_angles(q_a[:, :k_eff], q_b[:, :k_eff])


# ---------------------------------------------------------------------------
# Analysis 3 — Union space
# ---------------------------------------------------------------------------


def direction_subspace_stats(vectors: torch.Tensor) -> dict:
    """SVD-based summary of how many independent directions span the set."""
    x = vectors.to(dtype=torch.float64)
    _, singular_values, _ = torch.linalg.svd(x, full_matrices=False)
    s = singular_values.cpu().numpy()
    s2 = s ** 2
    total = s2.sum()
    if total <= 0:
        variance_fraction = np.zeros_like(s2)
    else:
        variance_fraction = s2 / total
    cumulative_variance = np.cumsum(variance_fraction)
    participation_ratio = float((s2.sum() ** 2) / (s2 ** 2).sum()) if s2.sum() > 0 else 0.0
    n_for_90pct = int(np.searchsorted(cumulative_variance, 0.90) + 1) if len(cumulative_variance) else 0
    n_for_95pct = int(np.searchsorted(cumulative_variance, 0.95) + 1) if len(cumulative_variance) else 0
    n_above_1pct = int((s >= 0.01 * s[0]).sum()) if len(s) and s[0] > 0 else 0
    return {
        "singular_values": s,
        "variance_fraction": variance_fraction,
        "cumulative_variance": cumulative_variance,
        "participation_ratio": participation_ratio,
        "n_for_90pct_variance": n_for_90pct,
        "n_for_95pct_variance": n_for_95pct,
        "n_above_1pct_max": n_above_1pct,
        "n_directions": int(x.shape[0]),
        "frobenius_energy": float(total),
    }


def frobenius_energy_in_subspace(vectors: torch.Tensor, basis: torch.Tensor) -> float:
    """Fraction of `||vectors||_F²` captured by `span(basis)`."""
    v = vectors.to(dtype=torch.float64)
    q = basis.to(dtype=torch.float64)
    total = float(v.pow(2).sum())
    if total <= 0:
        return float("nan")
    coeffs = v @ q
    captured = float(coeffs.pow(2).sum())
    return captured / total


def pcs_to_cover_both(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    thresholds: Sequence[float] = (0.9, 0.95),
) -> pd.DataFrame:
    """How many leading union right-singular vectors cover both sets.

    Builds `U = [A; B]`, takes SVD `U = Σ σ_i u_i v_i^T`, and for each
    prefix of right singular vectors `V_r = [v_1 … v_r]` checks whether
    Frobenius energy of A and of B in `span(V_r)` both exceed τ.
    """
    a64 = a.to(dtype=torch.float64)
    b64 = b.to(dtype=torch.float64)
    u = torch.cat([a64, b64], dim=0)
    _, singular_values, vh = torch.linalg.svd(u, full_matrices=False)
    # vh: [r, d] — rows are right singular vectors
    max_r = vh.shape[0]
    energy_a = []
    energy_b = []
    for r in range(1, max_r + 1):
        basis = vh[:r].T.contiguous()  # [d, r]
        energy_a.append(frobenius_energy_in_subspace(a64, basis))
        energy_b.append(frobenius_energy_in_subspace(b64, basis))

    rows = []
    for tau in thresholds:
        n_needed = None
        for r in range(1, max_r + 1):
            if energy_a[r - 1] >= tau and energy_b[r - 1] >= tau:
                n_needed = r
                break
        rows.append(
            {
                "threshold": tau,
                "n_pcs_to_cover_both": n_needed if n_needed is not None else max_r,
                "covers_both": n_needed is not None,
                "energy_a_at_cover": energy_a[n_needed - 1] if n_needed else energy_a[-1],
                "energy_b_at_cover": energy_b[n_needed - 1] if n_needed else energy_b[-1],
            }
        )
    return pd.DataFrame(rows), {
        "energy_a_vs_r": np.asarray(energy_a),
        "energy_b_vs_r": np.asarray(energy_b),
        "singular_values": singular_values.cpu().numpy(),
    }


def union_space_comparison(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    a_label: str = "a",
    b_label: str = "b",
    cover_thresholds: Sequence[float] = (0.9, 0.95),
) -> dict:
    """Union-space analysis for one pair of direction sets."""
    a64 = a.to(dtype=torch.float64)
    b64 = b.to(dtype=torch.float64)
    union = torch.cat([a64, b64], dim=0)

    stats_a = direction_subspace_stats(a64)
    stats_b = direction_subspace_stats(b64)
    stats_u = direction_subspace_stats(union)

    q_a = orthonormal_basis(a64)
    q_b = orthonormal_basis(b64)

    var_a_explains_union = frobenius_energy_in_subspace(union, q_a)
    var_b_explains_union = frobenius_energy_in_subspace(union, q_b)
    var_a_explains_b = frobenius_energy_in_subspace(b64, q_a)
    var_b_explains_a = frobenius_energy_in_subspace(a64, q_b)

    cover_df, cover_curves = pcs_to_cover_both(a64, b64, thresholds=cover_thresholds)

    summary = {
        f"pr_{a_label}": stats_a["participation_ratio"],
        f"pr_{b_label}": stats_b["participation_ratio"],
        "pr_union": stats_u["participation_ratio"],
        f"n90_{a_label}": stats_a["n_for_90pct_variance"],
        f"n90_{b_label}": stats_b["n_for_90pct_variance"],
        "n90_union": stats_u["n_for_90pct_variance"],
        f"n95_{a_label}": stats_a["n_for_95pct_variance"],
        f"n95_{b_label}": stats_b["n_for_95pct_variance"],
        "n95_union": stats_u["n_for_95pct_variance"],
        f"var_explained_by_{a_label}_on_union": var_a_explains_union,
        f"var_explained_by_{b_label}_on_union": var_b_explains_union,
        f"var_explained_by_{a_label}_on_{b_label}": var_a_explains_b,
        f"var_explained_by_{b_label}_on_{a_label}": var_b_explains_a,
        f"n_{a_label}": stats_a["n_directions"],
        f"n_{b_label}": stats_b["n_directions"],
        "n_union": stats_u["n_directions"],
    }

    return {
        "summary": summary,
        f"stats_{a_label}": stats_a,
        f"stats_{b_label}": stats_b,
        "stats_union": stats_u,
        "cover_df": cover_df,
        "cover_curves": cover_curves,
    }


# ---------------------------------------------------------------------------
# Orchestration / CSV export
# ---------------------------------------------------------------------------


def compare_direction_sets(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    a_label: str = "base",
    b_label: str = "post",
    a_meta: pd.DataFrame | None = None,
    b_meta: pd.DataFrame | None = None,
    ks: Sequence[int] | None = None,
    thresholds: Sequence[float] = (0.5, 0.7, 0.9, 0.95),
) -> dict:
    """Run all three analysis levels for one pair."""
    direction = direction_level_comparison(
        a,
        b,
        a_meta=a_meta,
        b_meta=b_meta,
        thresholds=thresholds,
        a_label=a_label,
        b_label=b_label,
    )
    subspace = subspace_level_comparison(a, b, ks=ks)
    union = union_space_comparison(a, b, a_label=a_label, b_label=b_label)
    return {
        "a_label": a_label,
        "b_label": b_label,
        "direction": direction,
        "subspace": subspace,
        "union": union,
    }


def save_comparison_csvs(result: dict, out_dir: Path | str) -> dict[str, Path]:
    """Write summary CSVs for one pairwise comparison result."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    a_label = result["a_label"]
    b_label = result["b_label"]
    pair = f"{a_label}_vs_{b_label}"
    written: dict[str, Path] = {}

    direction = result["direction"]
    path = out_dir / f"{pair}_matches.csv"
    direction["matches"].to_csv(path, index=False)
    written["matches"] = path

    path = out_dir / f"{pair}_per_{a_label}_max_cos.csv"
    direction["per_a_max"].to_csv(path, index=False)
    written["per_a_max"] = path

    path = out_dir / f"{pair}_per_{b_label}_max_cos.csv"
    direction["per_b_max"].to_csv(path, index=False)
    written["per_b_max"] = path

    rates_df = pd.DataFrame([direction["reappearance_rates"]])
    path = out_dir / f"{pair}_reappearance_rates.csv"
    rates_df.to_csv(path, index=False)
    written["reappearance_rates"] = path

    # Subspace: drop array columns for CSV
    sub = result["subspace"].copy()
    for col in ("principal_cos", "principal_deg"):
        if col in sub.columns:
            sub = sub.drop(columns=[col])
    path = out_dir / f"{pair}_subspace_vs_k.csv"
    sub.to_csv(path, index=False)
    written["subspace_vs_k"] = path

    union = result["union"]
    path = out_dir / f"{pair}_union_summary.csv"
    pd.DataFrame([union["summary"]]).to_csv(path, index=False)
    written["union_summary"] = path

    path = out_dir / f"{pair}_pcs_to_cover_both.csv"
    union["cover_df"].to_csv(path, index=False)
    written["pcs_to_cover_both"] = path

    # Cross cosine matrix
    cos = direction["cos_abs"].detach().cpu().numpy()
    cos_df = pd.DataFrame(
        cos,
        index=[f"{a_label}_step_{i+1}" for i in range(cos.shape[0])],
        columns=[f"{b_label}_step_{j+1}" for j in range(cos.shape[1])],
    )
    path = out_dir / f"{pair}_cross_abs_cosine.csv"
    cos_df.to_csv(path)
    written["cross_abs_cosine"] = path

    return written
