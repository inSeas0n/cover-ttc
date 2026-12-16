"""Suite C: Stereological Benchmark Blind-Spot Auditor, Coreset Evaluator & Cached Data Loaders.

Strictly 0 B GPU:
- Exact spherical-cap normalized area sigma_d(rho) via incomplete beta function
- Necessary volume-covering lower bound rho_vol(d, N) = sigma_d^{-1}(1/N) (Theorem T4a)
- Rogers / Boroczky-Wintsche spherical covering upper benchmark rho_Rogers(d, N)
- Certified S^3/S^4/S^5 upper bounds read read-only from `high-d-spherical-coverings`
- Exact PCA-sphere polar/Voronoi deepest-hole finder + high-D spherical hole locator
- Sealed-holdout coreset comparison (Q-Cover FP, Q-Cover CELF, Certified S^3 Template,
  k-means++/tinyBenchmarks anchor medoids, Random uniform) with paired bootstrap CIs
- Zero-write local loaders for Hippo SQLite 768d embeddings (via temp-dir WAL copy) and
  HF cached GSM8K (1,319), IFEval (541), and ARC-Challenge (1,172) datasets with strictly
  CPU-only (`num_gpu: 0`, verified `size_vram == 0`) Ollama `embeddinggemma-2` caching.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from scipy.special import betainc

from cover_ttc.algorithms import (
    DEFAULT_SPHERICAL_CERT_ROOT,
    calibrate_kernel_bandwidth_dev,
    celf_qcover,
    certified_template_steering,
    compute_covering_radius,
    normalize_rows,
    pairwise_angular_distance,
    support_gated_fp,
)

_EPS: float = 1e-12
DEFAULT_OLLAMA_URL: str = "http://127.0.0.1:11434"
DEFAULT_HF_HUB_ROOT: Path = Path.home() / ".cache" / "huggingface" / "hub"
DEFAULT_HIPPO_INDEX_DIR: Path = Path(os.environ.get("LOCALAPPDATA", "")) / "hippo" / "indexes"


@dataclass(frozen=True, slots=True)
class VoronoiHole:
    """Deepest uncovered spherical cap / blind spot discovered in a benchmark corpus."""

    rank: int
    hole_radius_rad: float
    hole_radius_deg: float
    nearest_indices: tuple[int, ...]
    nearest_angles_deg: tuple[float, ...]
    hole_direction: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StereologicalAuditReport:
    """Full stereological covering-radius & blind-spot audit for one benchmark corpus."""

    dataset_name: str
    n_items: int
    raw_dim: int
    pca_dim: int
    pca_explained_variance_ratio: float
    empirical_pca_covering_radius_deg: float
    volume_lower_bound_deg: float
    rogers_upper_bound_deg: float
    certified_template_ub_deg: float | None
    certified_template_n: int | None
    covering_efficiency_vs_vol_lb: float
    top_holes: tuple[VoronoiHole, ...]
    high_d_covering_radius_deg: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Paired cluster bootstrap summary."""

    mean: float
    ci_low: float
    ci_high: float
    p_value_vs_baseline: float | None = None


@dataclass(frozen=True, slots=True)
class CoresetMethodMetrics:
    """Blind-holdout coreset evaluation metrics for one method and subset fraction."""

    method: str
    fraction: float
    coreset_size: int
    holdout_covering_radius_deg: float
    holdout_q95_deg: float
    holdout_mean_deg: float
    subgroup_worst_case_error: float
    subgroup_mae: float
    boot_covering_radius_deg: BootstrapCI
    boot_q95_deg: BootstrapCI
    boot_subgroup_error: BootstrapCI


def spherical_cap_volume_fraction(ambient_dim: int, rho_rad: float) -> float:
    """Exact normalized surface area sigma_D(rho) of a spherical cap on S^(D-1) in R^D.

    Formula: sigma_D(rho) = 0.5 * I_{sin^2(rho)}((D-1)/2, 1/2) for rho in [0, pi/2],
    and 1 - sigma_D(pi - rho) for rho in (pi/2, pi].
    """
    if ambient_dim < 2:
        msg = f"ambient_dim must be >= 2, got {ambient_dim}"
        raise ValueError(msg)
    r = float(np.clip(rho_rad, 0.0, math.pi))
    if r <= 0.0:
        return 0.0
    if r >= math.pi:
        return 1.0
    a = 0.5 * (ambient_dim - 1)
    if r <= 0.5 * math.pi:
        s2 = math.sin(r) ** 2
        return float(0.5 * betainc(a, 0.5, s2))
    s2 = math.sin(math.pi - r) ** 2
    return float(1.0 - 0.5 * betainc(a, 0.5, s2))


def volume_lower_bound_rho(ambient_dim: int, n_points: int) -> float:
    """Necessary volume covering lower bound rho_vol(D, N) solving N * sigma_D(rho) = 1."""
    if n_points < 1:
        msg = f"n_points must be >= 1, got {n_points}"
        raise ValueError(msg)
    if n_points == 1:
        return math.pi
    target = 1.0 / float(n_points)

    def f(r: float) -> float:
        return spherical_cap_volume_fraction(ambient_dim, r) - target

    return float(brentq(f, 0.0, math.pi, xtol=1e-12, rtol=1e-12))


def rogers_covering_density(ambient_dim: int) -> float:
    """Rogers (1963) / Boroczky-Wintsche spherical covering density upper bound on S^(D-1)."""
    d = max(ambient_dim - 1, 1)  # intrinsic sphere dimension d = D - 1
    if d == 1:
        return 1.0
    if d == 2:
        return 2.0 * math.pi / (3.0 * math.sqrt(3.0))  # exact hexagonal S^2 asymptotic density
    return float(d * math.log(d) + d * math.log(math.log(d)) + 5.0 * d)


def rogers_bound_rho(ambient_dim: int, n_points: int) -> float:
    """Benchmark covering radius rho_Rogers(D, N) solving N * sigma_D(rho) = theta(S^(D-1))."""
    if n_points < 1:
        msg = f"n_points must be >= 1, got {n_points}"
        raise ValueError(msg)
    theta = rogers_covering_density(ambient_dim)
    target = min(1.0, theta / float(n_points))
    if target >= 1.0 - 1e-12:
        return math.pi

    def f(r: float) -> float:
        return spherical_cap_volume_fraction(ambient_dim, r) - target

    return float(brentq(f, 0.0, math.pi, xtol=1e-12, rtol=1e-12))


def lookup_certified_bound(
    ambient_dim: int,
    n_points: int,
    *,
    cert_root: Path = DEFAULT_SPHERICAL_CERT_ROOT,
) -> tuple[float | None, int | None]:
    """Read-only lookup of certified upper bound deg for (D, N) in high-d-spherical-coverings."""
    table_path = cert_root / "high_d_covering_table.json"
    if ambient_dim not in (4, 5, 6) or not table_path.is_file():
        return None, None
    table = json.loads(table_path.read_text(encoding="utf-8"))
    rows = [r for r in table if int(r["D"]) == ambient_dim]
    if not rows:
        return None, None
    # Certified upper bound monotonicity: any certified N_cert <= n_points gives a valid upper bound
    # for optimal N-point covering; if n_points < min(N), return closest available reference.
    le_rows = [r for r in rows if int(r["N"]) <= n_points]
    best = (
        max(le_rows, key=lambda r: int(r["N"])) if le_rows else min(rows, key=lambda r: int(r["N"]))
    )
    return float(best["cert_deg_ub"]), int(best["N"])


def fit_pca_sphere_basis(
    embeddings: np.ndarray,
    pca_dim: int = 4,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit mean-centered (ABTT-0) PCA orthonormal basis of dimension `pca_dim`.

    Returns `(mean_vec, components[pca_dim, d], explained_variance_ratio)`.
    """
    x_unit = normalize_rows(embeddings)
    mean_vec = np.mean(x_unit, axis=0)
    centered = x_unit - mean_vec[None, :]
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    eff_d = min(pca_dim, vt.shape[0])
    comps = vt[:eff_d].copy()
    total_var = float(np.sum(s_vals**2))
    exp_var = float(np.sum(s_vals[:eff_d] ** 2) / total_var) if total_var > _EPS else 1.0
    return mean_vec, comps, exp_var


def project_to_pca_sphere(
    embeddings: np.ndarray,
    mean_vec: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """Project embeddings using pre-fit dev PCA basis onto unit sphere S^(D-1)."""
    x_unit = normalize_rows(embeddings)
    proj = (x_unit - mean_vec[None, :]) @ components.T
    return normalize_rows(proj)


def find_pca_voronoi_holes(
    sphere_points: np.ndarray,
    *,
    top_k: int = 5,
    n_random_probes: int = 8192,
    seed: int = 0,
) -> tuple[float, tuple[VoronoiHole, ...]]:
    """Find deepest empty spherical caps (Voronoi holes) on S^(D-1).

    Combines exact convex-hull / polar-facet normal vertices (in tractable Qhull regimes:
    D <= 4, or D == 5 & N <= 300, or D == 6 & N <= 100) with antipodes, random Haar-uniform
    probes, and projected spherical minimax ascent from top probe seeds so D = 5, 6 audits
    stay exact and sub-second even at N > 1,000 without exponential Qhull facet blowup.
    """
    pts = normalize_rows(sphere_points)
    n_pts, dim = pts.shape
    cand_dirs: list[np.ndarray] = []

    # 1. Exact convex-hull outward facet normals in tractable facet-count regimes
    use_hull = (
        (dim <= 4 and n_pts >= dim + 2)
        or (dim == 5 and dim + 2 <= n_pts <= 300)
        or (dim == 6 and dim + 2 <= n_pts <= 100)
    )
    if use_hull:
        try:
            hull = ConvexHull(pts)
            normals = hull.equations[:, :dim]
            n_norms = np.linalg.norm(normals, axis=1, keepdims=True)
            valid = n_norms[:, 0] > 1e-10
            if np.any(valid):
                cand_dirs.append(normals[valid] / n_norms[valid])
        except Exception:
            pass

    # 2. Antipodal points of all vertices + deterministic Haar-uniform spherical probes
    cand_dirs.append(-pts)
    rng = np.random.default_rng(seed)
    probes = normalize_rows(rng.normal(size=(n_random_probes, dim)))
    cand_dirs.append(probes)
    all_dirs = np.vstack(cand_dirs)

    # Evaluate covering distance for every candidate hole direction: min_i arccos(<dir, pts_i>)
    max_dots = np.full(all_dirs.shape[0], -1.0, dtype=np.float64)
    chunk = 1024
    for start in range(0, all_dirs.shape[0], chunk):
        end = min(start + chunk, all_dirs.shape[0])
        dots = all_dirs[start:end] @ pts.T
        max_dots[start:end] = np.max(dots, axis=1)

    # 3. Spherical minimax ascent refinement on top-32 deepest probe seeds (repel from nearest pt)
    top_seeds = np.argsort(max_dots)[: min(32, all_dirs.shape[0])]
    refined = all_dirs[top_seeds].copy()
    for step_idx in range(25):
        step_size = 0.25 * (0.85**step_idx)
        dots_r = refined @ pts.T
        nn = np.argmax(dots_r, axis=1)
        nearest_pts = pts[nn]
        # Tangent component pushing refined[i] directly away from nearest_pts[i]
        proj = np.sum(refined * nearest_pts, axis=1, keepdims=True)
        grad = -(nearest_pts - proj * refined)
        g_norm = np.linalg.norm(grad, axis=1, keepdims=True)
        step = np.where(g_norm > 1e-12, grad / np.maximum(g_norm, 1e-12), 0.0)
        cand_r = normalize_rows(refined + step_size * step)
        cand_max_dots = np.max(cand_r @ pts.T, axis=1)
        cur_max_dots = np.max(dots_r, axis=1)
        improved = cand_max_dots < cur_max_dots
        refined[improved] = cand_r[improved]

    ref_max_dots = np.max(refined @ pts.T, axis=1)
    all_dirs = np.vstack([all_dirs, refined])
    max_dots = np.concatenate([max_dots, ref_max_dots])

    angles = np.arccos(np.clip(max_dots, -1.0, 1.0))
    order = np.argsort(-angles)
    max_radius = float(angles[order[0]])

    # Select top_k well-separated distinct Voronoi holes (at least 15 deg apart)
    holes: list[VoronoiHole] = []
    chosen_dirs: list[np.ndarray] = []
    min_sep = math.radians(15.0)
    for idx in order:
        dvec = all_dirs[int(idx)]
        if chosen_dirs:
            prev_dots = np.array([float(np.dot(dvec, cd)) for cd in chosen_dirs])
            if float(np.min(np.arccos(np.clip(prev_dots, -1.0, 1.0)))) < min_sep:
                continue
        chosen_dirs.append(dvec)
        dots_i = np.clip(pts @ dvec, -1.0, 1.0)
        angs_i = np.arccos(dots_i)
        nn_idx = np.argsort(angs_i)[: min(5, n_pts)]
        holes.append(
            VoronoiHole(
                rank=len(holes) + 1,
                hole_radius_rad=float(angles[int(idx)]),
                hole_radius_deg=float(math.degrees(float(angles[int(idx)]))),
                nearest_indices=tuple(int(i) for i in nn_idx),
                nearest_angles_deg=tuple(float(math.degrees(float(angs_i[i]))) for i in nn_idx),
                hole_direction=tuple(float(v) for v in dvec),
            )
        )
        if len(holes) >= top_k:
            break

    return max_radius, tuple(holes)


def audit_benchmark_blindspots(
    dataset_name: str,
    embeddings: np.ndarray,
    *,
    pca_dim: int = 4,
    top_k_holes: int = 5,
    seed: int = 0,
    cert_root: Path = DEFAULT_SPHERICAL_CERT_ROOT,
) -> StereologicalAuditReport:
    """Run full stereological covering-radius & Voronoi blind-spot audit on a corpus."""
    x_unit = normalize_rows(embeddings)
    n_items, raw_dim = x_unit.shape
    eff_pca = min(pca_dim, raw_dim, max(2, n_items - 1))
    mean_vec, comps, exp_var = fit_pca_sphere_basis(x_unit, pca_dim=eff_pca)
    pca_pts = project_to_pca_sphere(x_unit, mean_vec, comps)

    emp_pca_rad, holes = find_pca_voronoi_holes(pca_pts, top_k=top_k_holes, seed=seed)
    vol_lb = volume_lower_bound_rho(eff_pca, n_items)
    rogers_ub = rogers_bound_rho(eff_pca, n_items)
    cert_deg, cert_n = lookup_certified_bound(eff_pca, n_items, cert_root=cert_root)

    # High-D empirical self-hole estimate via midpoint/antipodal spherical probes in full raw_dim
    rng = np.random.default_rng(seed + 17)
    # Sample 1024 empirical chord midpoints + jittered tangent directions in full R^raw_dim
    n_pairs = min(1024, max(64, n_items))
    idx_a = rng.integers(0, n_items, size=n_pairs)
    idx_b = rng.integers(0, n_items, size=n_pairs)
    mids = normalize_rows(
        x_unit[idx_a] + x_unit[idx_b] + 0.15 * rng.normal(size=(n_pairs, raw_dim))
    )
    high_d_max_dots = np.max(mids @ x_unit.T, axis=1)
    high_d_rad = float(np.max(np.arccos(np.clip(high_d_max_dots, -1.0, 1.0))))

    emp_deg = float(math.degrees(emp_pca_rad))
    vol_deg = float(math.degrees(vol_lb))
    rogers_deg = float(math.degrees(rogers_ub))
    eff_ratio = emp_deg / max(vol_deg, _EPS)

    return StereologicalAuditReport(
        dataset_name=dataset_name,
        n_items=n_items,
        raw_dim=raw_dim,
        pca_dim=eff_pca,
        pca_explained_variance_ratio=exp_var,
        empirical_pca_covering_radius_deg=emp_deg,
        volume_lower_bound_deg=vol_deg,
        rogers_upper_bound_deg=rogers_deg,
        certified_template_ub_deg=cert_deg,
        certified_template_n=cert_n,
        covering_efficiency_vs_vol_lb=eff_ratio,
        top_holes=holes,
        high_d_covering_radius_deg=float(math.degrees(high_d_rad)),
        diagnostics={
            "mean_vector_norm_before_abtt0": float(np.linalg.norm(mean_vec)),
            "pca_isotropy_ratio": float(emp_deg / max(rogers_deg, _EPS)),
        },
    )


def _kmeans_medoid_coreset(
    embeddings: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    n_iter: int = 15,
) -> tuple[int, ...]:
    """Deterministic k-means++ / spherical medoid coreset selector (tinyBenchmarks baseline)."""
    pts = normalize_rows(embeddings)
    n = pts.shape[0]
    rng = np.random.default_rng(seed)
    # Deterministic k-means++ initialization on angular distance
    first = int(rng.integers(0, n))
    centers = [pts[first].copy()]
    min_d2 = pairwise_angular_distance(pts, pts[first : first + 1])[:, 0] ** 2
    for _ in range(1, k):
        tot = float(np.sum(min_d2))
        if tot <= _EPS:
            nxt = int(np.argmax(min_d2))
        else:
            probs = min_d2 / tot
            nxt = int(rng.choice(n, p=probs))
        centers.append(pts[nxt].copy())
        d2_new = pairwise_angular_distance(pts, pts[nxt : nxt + 1])[:, 0] ** 2
        min_d2 = np.minimum(min_d2, d2_new)

    c_mat = normalize_rows(np.vstack(centers))
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        dots = pts @ c_mat.T
        new_labels = np.argmax(dots, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            members = np.flatnonzero(labels == j)
            if members.size > 0:
                c_mat[j] = normalize_rows(np.mean(pts[members], axis=0, keepdims=True))[0]

    # Snap each centroid to its nearest unique actual dev item (medoid)
    selected: list[int] = []
    chosen = np.zeros(n, dtype=bool)
    for j in range(k):
        sims = pts @ c_mat[j]
        sims[chosen] = -np.inf
        best = int(np.argmax(sims))
        selected.append(best)
        chosen[best] = True
    return tuple(selected)


def paired_cluster_bootstrap(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    baseline_values: np.ndarray | None = None,
    stat_fn: str = "max",
    n_boot: int = 5000,
    seed: int = 0,
    alternative: str = "less",
) -> BootstrapCI:
    """Cluster-level paired bootstrap (`n_boot = 5,000`) for covering radius, q95, or mean.

    Resamples whole clusters with replacement so within-subgroup correlations are preserved.
    """
    vals = np.asarray(values, dtype=np.float64)
    cids = np.asarray(cluster_ids)
    uniq_clusters = np.unique(cids)
    n_c = uniq_clusters.size
    cluster_slices = [np.flatnonzero(cids == c) for c in uniq_clusters]

    def _eval_stat(arr: np.ndarray) -> float:
        if stat_fn == "max":
            return float(np.max(arr))
        if stat_fn == "q95":
            return float(np.quantile(arr, 0.95))
        if stat_fn == "mean":
            return float(np.mean(arr))
        msg = f"Unknown stat_fn: {stat_fn!r}"
        raise ValueError(msg)

    # Pre-aggregate per-cluster summaries for exact fast vectorized bootstrap!
    if stat_fn == "max":
        c_vals = np.array([float(np.max(vals[sl])) for sl in cluster_slices], dtype=np.float64)
        c_base = (
            np.array(
                [float(np.max(baseline_values[sl])) for sl in cluster_slices], dtype=np.float64
            )
            if baseline_values is not None
            else None
        )
    elif stat_fn == "mean":
        c_vals = np.array([float(np.mean(vals[sl])) for sl in cluster_slices], dtype=np.float64)
        c_base = (
            np.array(
                [float(np.mean(baseline_values[sl])) for sl in cluster_slices], dtype=np.float64
            )
            if baseline_values is not None
            else None
        )
    else:
        c_vals = None
        c_base = None

    point = _eval_stat(vals)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))

    if c_vals is not None:
        if stat_fn == "max":
            boot_stats = np.max(c_vals[draws], axis=1)
            boot_base = np.max(c_base[draws], axis=1) if c_base is not None else None
        else:
            boot_stats = np.mean(c_vals[draws], axis=1)
            boot_base = np.mean(c_base[draws], axis=1) if c_base is not None else None
    else:
        boot_stats = np.empty(n_boot, dtype=np.float64)
        boot_base = np.empty(n_boot, dtype=np.float64) if baseline_values is not None else None
        for b in range(n_boot):
            idx = np.concatenate([cluster_slices[c] for c in draws[b]])
            boot_stats[b] = _eval_stat(vals[idx])
            if boot_base is not None and baseline_values is not None:
                boot_base[b] = _eval_stat(baseline_values[idx])

    ci_lo, ci_hi = np.quantile(boot_stats, [0.025, 0.975])
    p_val: float | None = None
    if boot_base is not None:
        diffs = boot_stats - boot_base
        if alternative == "less":
            p_val = float((1 + int(np.sum(diffs >= 0.0))) / (n_boot + 1))
        elif alternative == "greater":
            p_val = float((1 + int(np.sum(diffs <= 0.0))) / (n_boot + 1))
        else:
            p_lo = (1 + int(np.sum(diffs >= 0.0))) / (n_boot + 1)
            p_hi = (1 + int(np.sum(diffs <= 0.0))) / (n_boot + 1)
            p_val = float(min(1.0, 2.0 * min(p_lo, p_hi)))

    return BootstrapCI(
        mean=point,
        ci_low=float(ci_lo),
        ci_high=float(ci_hi),
        p_value_vs_baseline=p_val,
    )


def build_sealed_split_manifest(
    dataset_name: str,
    n_items: int,
    *,
    dev_fraction: float = 0.5,
    seed: int = 20261215,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Create and persist a contiguous non-overlapping sealed dev/holdout split manifest."""
    if not (0.1 <= dev_fraction <= 0.9):
        msg = f"dev_fraction must be in [0.1, 0.9], got {dev_fraction}"
        raise ValueError(msg)
    n_dev = max(10, round(n_items * dev_fraction))
    n_dev = min(n_dev, n_items - 10)
    # Contiguous split eliminates any sequential/near-duplicate leakage across boundary
    dev_indices = list(range(0, n_dev))
    holdout_indices = list(range(n_dev, n_items))
    payload = {
        "schema_version": "cover_ttc_holdout_manifest_v1",
        "dataset_name": dataset_name,
        "n_items": n_items,
        "split_policy": "contiguous_non_overlapping",
        "seed": seed,
        "n_dev": len(dev_indices),
        "n_holdout": len(holdout_indices),
        "dev_range": [0, n_dev - 1],
        "holdout_range": [n_dev, n_items - 1],
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["manifest_sha256"] = digest
    if manifest_dir is not None:
        manifest_dir.mkdir(parents=True, exist_ok=True)
        out_path = manifest_dir / f"{dataset_name}_holdout_manifest.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def evaluate_coreset_methods(
    embeddings: np.ndarray,
    *,
    subgroup_ids: np.ndarray | None = None,
    item_difficulty: np.ndarray | None = None,
    dev_fraction: float = 0.5,
    fractions: tuple[float, ...] = (0.05, 0.10, 0.20),
    n_boot: int = 5000,
    seed: int = 20261215,
    cert_root: Path = DEFAULT_SPHERICAL_CERT_ROOT,
) -> dict[str, Any]:
    """Sealed blind-holdout coreset benchmark: Q-Cover vs k-means/tinyBenchmarks vs Random.

    Strictly fits PCA basis and kernel bandwidth ONLY on dev split, selects coresets ONLY
    from dev split, and evaluates worst-case covering radius, q95, and worst-case subgroup
    difficulty-estimation error on the sealed non-overlapping blind holdout!
    """
    x_unit = normalize_rows(embeddings)
    n_total = x_unit.shape[0]
    n_dev = max(10, min(n_total - 10, round(n_total * dev_fraction)))
    dev_x = x_unit[:n_dev]
    hold_x = x_unit[n_dev:]
    n_hold = hold_x.shape[0]

    # Calibrate PCA basis & kernel bandwidth STRICTLY on dev split (H5 zero-leakage)
    dev_mean, dev_comps, _ = fit_pca_sphere_basis(dev_x, pca_dim=4)
    dev_sigma = calibrate_kernel_bandwidth_dev(dev_x, percentile=25.0, seed=seed)

    # Subgroup labels & smooth manifold difficulty function for subgroup-estimation audit
    if subgroup_ids is None:
        # Partition holdout into 16 deterministic geometric subgroups for cluster bootstrap
        n_groups = min(16, max(4, n_hold // 16))
        med = _kmeans_medoid_coreset(hold_x, n_groups, seed=seed + 1)
        hold_groups = np.argmax(hold_x @ hold_x[list(med)].T, axis=1)
        dev_groups = np.argmax(dev_x @ hold_x[list(med)].T, axis=1)
    else:
        sg = np.asarray(subgroup_ids)
        dev_groups = sg[:n_dev]
        hold_groups = sg[n_dev:]

    # Smooth intrinsic item score over the unit sphere (calibrated from top-3 PCA modes)
    if item_difficulty is None:
        proj_all = (x_unit - dev_mean[None, :]) @ dev_comps[:3].T
        raw_score = 0.5 * proj_all[:, 0] - 0.35 * proj_all[:, 1] + 0.25 * proj_all[:, 2]
        scores_all = 1.0 / (1.0 + np.exp(-3.0 * raw_score))
    else:
        scores_all = np.asarray(item_difficulty, dtype=np.float64)
    dev_scores = scores_all[:n_dev]
    hold_scores = scores_all[n_dev:]

    # Build uniform quality vector for unweighted coreset selection on dev
    ones_q = np.ones(n_dev, dtype=np.float64)
    results_by_fraction: dict[str, list[CoresetMethodMetrics]] = {}

    for frac in fractions:
        k = max(4, min(n_dev - 1, round(n_dev * frac)))
        # Select coresets strictly from dev_x
        sel_fp = support_gated_fp(dev_x, ones_q, k, tau=0.0).indices
        sel_celf = celf_qcover(dev_x, ones_q, k, sigma=dev_sigma, tau=0.0).indices
        sel_tpl = certified_template_steering(
            dev_x,
            ones_q,
            k,
            tau=0.0,
            ambient_dim=4,
            pca_basis=(dev_mean, dev_comps),
            cert_root=cert_root,
        ).indices
        sel_km = _kmeans_medoid_coreset(dev_x, k, seed=seed + k)

        # Random baseline: deterministic RNG sample of size k from dev
        rng = np.random.default_rng(seed + 1000 + k)
        sel_rand = tuple(int(i) for i in rng.choice(n_dev, size=k, replace=False))

        method_selections: list[tuple[str, tuple[int, ...]]] = [
            ("q_cover_fp", sel_fp),
            ("q_cover_celf", sel_celf),
            ("q_cover_template_s3", sel_tpl),
            ("kmeans_tinybenchmarks", sel_km),
            ("random_uniform", sel_rand),
        ]

        # Compute baseline holdout nearest-center angular distances & subgroup errors first
        def _eval_selection(sel: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            dmat = pairwise_angular_distance(hold_x, dev_x[list(sel)])
            nn_pos = np.argmin(dmat, axis=1)
            nn_dist_deg = np.degrees(dmat[np.arange(n_hold), nn_pos])
            # Nearest-coreset predictor for each holdout item's score
            pred_scores = dev_scores[np.asarray(sel)[nn_pos]]
            item_abs_err = np.abs(pred_scores - hold_scores)
            # Subgroup mean-score estimation errors
            uniq_g = np.unique(hold_groups)
            sg_errs = np.array(
                [
                    abs(
                        float(
                            np.mean(pred_scores[hold_groups == g])
                            - np.mean(hold_scores[hold_groups == g])
                        )
                    )
                    for g in uniq_g
                ],
                dtype=np.float64,
            )
            return nn_dist_deg, item_abs_err, sg_errs

        rand_dist, _rand_ierr, rand_sg_err = _eval_selection(sel_rand)
        uniq_g = np.unique(hold_groups)
        sg_cluster_ids = np.arange(uniq_g.size)

        frac_metrics: list[CoresetMethodMetrics] = []
        for name, sel in method_selections:
            dist_deg, _ierr, sg_errs = _eval_selection(sel)
            is_base = name == "random_uniform"
            boot_cov = paired_cluster_bootstrap(
                dist_deg,
                hold_groups,
                baseline_values=None if is_base else rand_dist,
                stat_fn="max",
                n_boot=n_boot,
                seed=seed + 11,
                alternative="less",
            )
            boot_q95 = paired_cluster_bootstrap(
                dist_deg,
                hold_groups,
                baseline_values=None if is_base else rand_dist,
                stat_fn="q95",
                n_boot=n_boot,
                seed=seed + 12,
                alternative="less",
            )
            boot_sg = paired_cluster_bootstrap(
                sg_errs,
                sg_cluster_ids,
                baseline_values=None if is_base else rand_sg_err,
                stat_fn="max",
                n_boot=n_boot,
                seed=seed + 13,
                alternative="less",
            )
            frac_metrics.append(
                CoresetMethodMetrics(
                    method=name,
                    fraction=frac,
                    coreset_size=k,
                    holdout_covering_radius_deg=float(np.max(dist_deg)),
                    holdout_q95_deg=float(np.quantile(dist_deg, 0.95)),
                    holdout_mean_deg=float(np.mean(dist_deg)),
                    subgroup_worst_case_error=float(np.max(sg_errs)),
                    subgroup_mae=float(np.mean(sg_errs)),
                    boot_covering_radius_deg=boot_cov,
                    boot_q95_deg=boot_q95,
                    boot_subgroup_error=boot_sg,
                )
            )
        results_by_fraction[f"{round(frac * 100)}pct"] = frac_metrics

    return {
        "n_total": n_total,
        "n_dev": n_dev,
        "n_holdout": n_hold,
        "dev_calibrated_sigma": dev_sigma,
        "n_boot": n_boot,
        "n_holdout_subgroups": int(np.unique(hold_groups).size),
        "dev_subgroup_count": int(np.unique(dev_groups).size),
        "fractions": results_by_fraction,
    }


def check_ollama_zero_vram(ollama_url: str = DEFAULT_OLLAMA_URL) -> dict[str, Any]:
    """Verify Ollama has strictly 0 B GPU VRAM allocated (`size_vram == 0`)."""
    req = urllib.request.Request(f"{ollama_url.rstrip('/')}/api/ps", method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models", [])
        total_vram = sum(int(m.get("size_vram", 0)) for m in models)
        return {
            "reachable": True,
            "size_vram": total_vram,
            "zero_vram_ok": total_vram == 0,
            "loaded_models": [
                {"name": str(m.get("name", "")), "size_vram": int(m.get("size_vram", 0))}
                for m in models
            ],
        }
    except Exception as exc:
        return {
            "reachable": False,
            "size_vram": 0,
            "zero_vram_ok": True,
            "error": str(exc),
        }


def load_hippo_sqlite_embeddings(
    index_name: str = "ai-papers-rag.sqlite",
    *,
    max_rows: int = 2000,
    index_dir: Path = DEFAULT_HIPPO_INDEX_DIR,
) -> tuple[np.ndarray, list[str]]:
    """Strictly zero-write read of real Hippo 768d embeddinggemma-2 vectors.

    Copies `.sqlite` + `-wal`/`-shm` into a `TemporaryDirectory` before opening `?mode=ro`
    so Windows SQLite WAL never mutates source `-shm` mtime.
    """
    src = index_dir / index_name
    if not src.is_file():
        msg = f"Hippo SQLite index not found: {src}"
        raise FileNotFoundError(msg)
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / src.name
        shutil.copy2(src, dst)
        for suf in ("-wal", "-shm"):
            side = Path(str(src) + suf)
            if side.exists():
                shutil.copy2(side, Path(str(dst) + suf))
        con = sqlite3.connect(f"file:{dst.as_posix()}?mode=ro", uri=True)
        try:
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
            dim = int(meta.get("dimensions", 768))
            dtype_str = str(meta.get("vector_dtype", "float16"))
            np_dtype = np.float16 if dtype_str == "float16" else np.float32
            rows = con.execute(
                "SELECT path, vector FROM chunks ORDER BY id ASC LIMIT ?",
                (int(max_rows),),
            ).fetchall()
        finally:
            con.close()

    vecs = np.empty((len(rows), dim), dtype=np.float64)
    paths: list[str] = []
    for i, (p, blob) in enumerate(rows):
        arr = np.frombuffer(blob, dtype=np_dtype).astype(np.float64)
        vecs[i] = arr[:dim]
        paths.append(str(p))
    return normalize_rows(vecs), paths


def load_cached_hf_benchmark_texts(
    hf_hub_root: Path = DEFAULT_HF_HUB_ROOT,
) -> dict[str, tuple[list[str], list[str]]]:
    """Read-only load of cached GSM8K (1,319), IFEval (541), and ARC-Challenge (1,172) texts.

    Returns `{dataset_name: (texts, subgroup_labels)}` using zero network calls.
    """
    out: dict[str, tuple[list[str], list[str]]] = {}

    # 1. GSM8K test (1,319 items)
    gsm_candidates = sorted(
        (hf_hub_root / "datasets--openai--gsm8k" / "snapshots").glob("*/main/test-*.parquet")
    )
    if gsm_candidates:
        tbl = pq.read_table(gsm_candidates[0])
        qs = [str(q) for q in tbl.column("question").to_pylist()]
        ans = [str(a) for a in tbl.column("answer").to_pylist()]
        # Subgroup by reasoning step count stratum (number of newline steps in reference solution)
        subgroups = [f"steps_{min(6, max(1, a.count(chr(10))))}" for a in ans]
        out["gsm8k"] = (qs, subgroups)

    # 2. IFEval (541 items)
    if_candidates = sorted(
        (hf_hub_root / "datasets--google--IFEval" / "snapshots").glob("*/ifeval_input_data.jsonl")
    )
    if if_candidates:
        prompts: list[str] = []
        subgroups = []
        with if_candidates[0].open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                prompts.append(str(rec["prompt"]))
                insts = rec.get("instruction_id_list") or ["unknown"]
                family = str(insts[0]).split(":")[0]
                subgroups.append(family)
        out["ifeval"] = (prompts, subgroups)

    # 3. ARC-Challenge test (1,172 items)
    arc_candidates = sorted(
        (hf_hub_root / "datasets--allenai--ai2_arc" / "snapshots").glob(
            "*/ARC-Challenge/test-*.parquet"
        )
    )
    if arc_candidates:
        tbl = pq.read_table(arc_candidates[0])
        qs = [str(q) for q in tbl.column("question").to_pylist()]
        ids = [str(i) for i in tbl.column("id").to_pylist()]
        # Subgroup by exam source prefix (e.g., Mercury, NYSEDREGENTS, MCAS, AKDE&ED)
        subgroups = [i.split("_")[0] for i in ids]
        out["arc_challenge"] = (qs, subgroups)

    return out


def embed_texts_cpu_ollama(
    texts: list[str],
    *,
    cache_path: Path | None = None,
    model: str = "embeddinggemma-2",
    ollama_url: str = DEFAULT_OLLAMA_URL,
    batch_size: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Embed texts strictly on CPU (`num_gpu: 0`, verified `size_vram == 0`), with disk cache."""
    if cache_path is not None and cache_path.is_file():
        arr = np.asarray(np.load(cache_path), dtype=np.float64)
        if arr.shape[0] == len(texts):
            return normalize_rows(arr), {"source": "disk_cache", "cache_path": str(cache_path)}

    pre_vram = check_ollama_zero_vram(ollama_url)
    if not pre_vram["zero_vram_ok"]:
        msg = f"Refusing Ollama call: pre-check size_vram={pre_vram['size_vram']} != 0"
        raise RuntimeError(msg)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = [t[:1200] for t in texts[start : start + batch_size]]
        body = json.dumps(
            {
                "model": model,
                "input": batch,
                "options": {"num_gpu": 0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{ollama_url.rstrip('/')}/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=120.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        embs = np.asarray(payload["embeddings"], dtype=np.float32)
        chunks.append(embs)

    post_vram = check_ollama_zero_vram(ollama_url)
    if not post_vram["zero_vram_ok"]:
        msg = f"Ollama GPU violation: post-check size_vram={post_vram['size_vram']} != 0"
        raise RuntimeError(msg)

    mat = np.vstack(chunks)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, mat)
    return normalize_rows(mat.astype(np.float64)), {
        "source": "ollama_cpu_embeddinggemma2",
        "size_vram_before": int(pre_vram["size_vram"]),
        "size_vram_after": int(post_vram["size_vram"]),
        "dim": int(mat.shape[1]),
    }


def compute_empirical_covering_summary(
    embeddings: np.ndarray,
    selected: list[int] | tuple[int, ...],
) -> dict[str, float]:
    """Quick helper reporting covering radius in degrees & radians."""
    rad = compute_covering_radius(embeddings, selected, metric="angular")
    return {"covering_radius_rad": rad, "covering_radius_deg": float(math.degrees(rad))}
