"""Fail-closed Drop-In Shim for Cover-TTC (v1.0.0, strictly 0 B GPU).

Provides unified high-level entrypoints (`select_candidates`, `prune_prefixes`,
`audit_blindspots`, `verify_certificates`, `assert_certified`) with explicit
`backend="auto"|"native"|"python"` dispatch and fail-closed contract validation.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cover_ttc.algorithms import (
    DEFAULT_SPHERICAL_CERT_ROOT,
    MetricKind,
    SelectionResult,
    celf_qcover,
    certified_template_steering,
    compute_covering_radius,
    load_certified_spherical_template,
    logdet_dpp,
    normalize_rows,
    pure_gonzalez,
    support_gated_fp,
    top_prm,
    weighted_k_center,
)
from cover_ttc.blindspot_audit import (
    StereologicalAuditReport,
    VoronoiHole,
    audit_benchmark_blindspots,
    fit_pca_sphere_basis,
    lookup_certified_bound,
    project_to_pca_sphere,
    rogers_bound_rho,
    volume_lower_bound_rho,
)
from cover_ttc.native_bridge import (
    native_available,
    native_celf_qcover,
    native_info,
    native_support_gated_fp,
    native_voronoi_holes,
)
from cover_ttc.prefix_pruner import (
    PrefixPruneResult,
    PruneBackend,
    PruneMode,
    prune_prefix_pool,
)
from cover_ttc.verify_z3 import run_all_z3_sympy_checks

BackendKind = Literal["auto", "native", "python"]
ShimMode = Literal[
    "support_gated_fp",
    "celf_qcover",
    "weighted_k_center",
    "certified_template",
    "pure_gonzalez",
    "top_prm",
    "logdet_dpp",
]


def _validate_shim_inputs(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    tau: float,
    *,
    strict: bool,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(embeddings, dtype=np.float64)
    q = np.asarray(qualities, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        msg = f"embeddings must be non-empty 2D array, got shape {x.shape}"
        raise ValueError(msg)
    if q.ndim != 1 or q.shape[0] != x.shape[0]:
        msg = f"qualities must have shape ({x.shape[0]},), got {q.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(x)):
        msg = "embeddings contain non-finite values (NaN/Inf)"
        raise ValueError(msg)
    if not np.all(np.isfinite(q)):
        msg = "qualities contain non-finite values (NaN/Inf)"
        raise ValueError(msg)
    if not math.isfinite(tau):
        msg = f"tau must be finite, got {tau}"
        raise ValueError(msg)
    if k < 1 or k > x.shape[0]:
        msg = f"k must satisfy 1 <= k <= {x.shape[0]}, got {k}"
        raise ValueError(msg)
    if strict and tau > float(np.max(q)):
        msg = f"Strict support check failed: tau={tau:.6g} exceeds max(qualities)={np.max(q):.6g}"
        raise ValueError(msg)
    return x, q


def select_candidates(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    mode: ShimMode = "support_gated_fp",
    tau: float = 0.0,
    sigma: float = 0.65,
    weight_power: float = 1.0,
    ambient_dim: int = 4,
    metric: MetricKind = "angular",
    backend: BackendKind = "auto",
    strict: bool = False,
    cert_root: Path | None = None,
) -> SelectionResult:
    """Drop-in candidate pool selector with native C++20 / pure-Python dispatch."""
    x, q = _validate_shim_inputs(embeddings, qualities, k, tau, strict=strict)
    if backend not in ("auto", "native", "python"):
        msg = f"Unsupported backend: {backend!r} (expected 'auto', 'native', or 'python')"
        raise ValueError(msg)

    require_native = backend == "native"
    use_native = backend in ("auto", "native")
    croot = cert_root if cert_root is not None else DEFAULT_SPHERICAL_CERT_ROOT

    if mode == "support_gated_fp":
        res = (
            native_support_gated_fp(x, q, k, tau=tau, metric=metric, require_native=require_native)
            if use_native
            else support_gated_fp(x, q, k, tau=tau, metric=metric)
        )
    elif mode == "celf_qcover":
        res = (
            native_celf_qcover(
                x,
                q,
                k,
                sigma=sigma,
                tau=tau,
                weight_power=weight_power,
                metric=metric,
                require_native=require_native,
            )
            if use_native
            else celf_qcover(
                x, q, k, sigma=sigma, tau=tau, weight_power=weight_power, metric=metric
            )
        )
    elif mode == "weighted_k_center":
        res = weighted_k_center(x, q, k, tau=tau, weight_power=weight_power, metric=metric)
    elif mode == "certified_template":
        res = certified_template_steering(
            x,
            q,
            k,
            tau=tau,
            ambient_dim=ambient_dim,
            cert_root=croot,
            metric=metric,
        )
    elif mode == "pure_gonzalez":
        res = (
            native_support_gated_fp(
                x,
                q,
                k,
                tau=tau,
                metric=metric,
                unweighted_mode=True,
                require_native=require_native,
            )
            if use_native
            else pure_gonzalez(x, q, k, tau=tau, metric=metric)
        )
    elif mode == "top_prm":
        res = top_prm(x, q, k, tau=tau, metric=metric)
    elif mode == "logdet_dpp":
        res = logdet_dpp(x, q, k, sigma=sigma, tau=tau, metric=metric)
    else:
        msg = f"Unsupported selection mode: {mode!r}"
        raise ValueError(msg)

    if (
        strict
        and mode not in ("pure_gonzalez",)
        and res.trash_count > 0
        and int(np.sum(q >= tau)) >= k
    ):
        msg = f"Strict certification invariant violated: trash_count={res.trash_count} > 0"
        raise RuntimeError(msg)
    return res


def prune_prefixes(
    prefix_embeddings: np.ndarray,
    prefix_qualities: np.ndarray,
    k: int,
    *,
    mode: PruneMode = "support_gated_fp",
    tau: float = 0.0,
    sigma: float = 0.65,
    metric: MetricKind = "angular",
    backend: PruneBackend = "auto",
    prefix_tokens: int = 48,
    max_new_tokens: int = 256,
    strict: bool = False,
) -> PrefixPruneResult:
    """Drop-in mid-prefix branch pruner with fail-closed input & support checks."""
    return prune_prefix_pool(
        prefix_embeddings,
        prefix_qualities,
        k,
        mode=mode,
        tau=tau,
        sigma=sigma,
        metric=metric,
        backend=backend,
        prefix_tokens=prefix_tokens,
        max_new_tokens=max_new_tokens,
        strict=strict,
    )


def audit_blindspots(
    dataset_name: str,
    embeddings: np.ndarray,
    *,
    pca_dim: int = 4,
    top_k_holes: int = 5,
    seed: int = 0,
    backend: BackendKind = "auto",
    cert_root: Path | None = None,
) -> StereologicalAuditReport:
    """Run stereological covering-radius & Voronoi-hole blind-spot audit."""
    if backend not in ("auto", "native", "python"):
        msg = f"Unsupported backend: {backend!r}"
        raise ValueError(msg)
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        msg = f"embeddings must be 2D with shape >= (2, 2), got {x.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(x)):
        msg = "embeddings contain non-finite values (NaN/Inf)"
        raise ValueError(msg)
    croot = cert_root if cert_root is not None else DEFAULT_SPHERICAL_CERT_ROOT

    if backend == "python" or (backend == "auto" and not native_available()):
        return audit_benchmark_blindspots(
            dataset_name,
            x,
            pca_dim=pca_dim,
            top_k_holes=top_k_holes,
            seed=seed,
            cert_root=croot,
        )

    if backend == "native" and not native_available():
        msg = f"Native backend requested for audit_blindspots but unavailable: {native_info()}"
        raise RuntimeError(msg)

    # Native C++20 SIMD Voronoi-hole path with exact same PCA & stereological bounds
    x_unit = normalize_rows(x)
    n_items, raw_dim = x_unit.shape
    eff_pca = min(pca_dim, raw_dim, max(2, n_items - 1))
    mean_vec, comps, exp_var = fit_pca_sphere_basis(x_unit, pca_dim=eff_pca)
    pca_pts = project_to_pca_sphere(x_unit, mean_vec, comps)

    nat = native_voronoi_holes(pca_pts, top_k=top_k_holes, n_random_probes=8192, seed=seed)
    holes_list: list[VoronoiHole] = []
    for h in nat["holes"]:
        dvec = np.asarray(h["hole_direction"], dtype=np.float64)
        angs = np.arccos(np.clip(pca_pts @ dvec, -1.0, 1.0))
        nn_idx = np.argsort(angs)[: min(5, n_items)]
        holes_list.append(
            VoronoiHole(
                rank=int(h["rank"]),
                hole_radius_rad=float(h["hole_radius_rad"]),
                hole_radius_deg=float(h["hole_radius_deg"]),
                nearest_indices=tuple(int(i) for i in nn_idx),
                nearest_angles_deg=tuple(float(math.degrees(float(angs[i]))) for i in nn_idx),
                hole_direction=tuple(float(v) for v in dvec),
            )
        )

    vol_lb = volume_lower_bound_rho(eff_pca, n_items)
    rogers_ub = rogers_bound_rho(eff_pca, n_items)
    cert_deg, cert_n = lookup_certified_bound(eff_pca, n_items, cert_root=croot)

    rng = np.random.default_rng(seed + 17)
    n_pairs = min(1024, max(64, n_items))
    idx_a = rng.integers(0, n_items, size=n_pairs)
    idx_b = rng.integers(0, n_items, size=n_pairs)
    mids = normalize_rows(
        x_unit[idx_a] + x_unit[idx_b] + 0.15 * rng.normal(size=(n_pairs, raw_dim))
    )
    high_d_rad = float(np.max(np.arccos(np.clip(np.max(mids @ x_unit.T, axis=1), -1.0, 1.0))))

    emp_deg = float(nat["max_covering_radius_deg"])
    vol_deg = float(math.degrees(vol_lb))
    rogers_deg = float(math.degrees(rogers_ub))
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
        covering_efficiency_vs_vol_lb=emp_deg / max(vol_deg, 1e-12),
        top_holes=tuple(holes_list),
        high_d_covering_radius_deg=float(math.degrees(high_d_rad)),
        diagnostics={
            "mean_vector_norm_before_abtt0": float(np.linalg.norm(mean_vec)),
            "pca_isotropy_ratio": float(emp_deg / max(rogers_deg, 1e-12)),
            "backend": "native_avx512" if nat["used_avx512"] else "native_scalar",
        },
    )


def verify_certificates(
    *,
    cert_root: Path | None = None,
    include_z3: bool = True,
    include_lean: bool = False,
) -> dict[str, Any]:
    """Verify bundled CC0-1.0 certified spherical templates, Z3/SymPy proofs, and optional Lean."""
    croot = cert_root if cert_root is not None else DEFAULT_SPHERICAL_CERT_ROOT
    table_path = croot / "high_d_covering_table.json"
    if not table_path.is_file():
        msg = f"Missing certified covering table: {table_path}"
        raise FileNotFoundError(msg)

    table = json.loads(table_path.read_text(encoding="utf-8"))
    expected_templates: tuple[tuple[int, int], ...] = (
        (4, 8),
        (4, 16),
        (4, 32),
        (4, 64),
        (5, 8),
        (5, 16),
        (5, 32),
        (6, 8),
        (6, 16),
        (6, 32),
    )
    template_checks: list[dict[str, Any]] = []
    templates_ok = True
    for dim, n_pts in expected_templates:
        coords, meta = load_certified_spherical_template(dim, n_pts, cert_root=croot)
        norms = np.linalg.norm(coords, axis=1)
        norm_err = float(np.max(np.abs(norms - 1.0)))
        ok = (
            coords.shape == (n_pts, dim)
            and norm_err < 1e-9
            and int(meta["D"]) == dim
            and int(meta["N"]) == n_pts
            and float(meta["cert_deg_ub"]) > 0.0
            and float(meta["cos_rho_lb"]) > 0.0
        )
        if not ok:
            templates_ok = False
        template_checks.append(
            {
                "D": dim,
                "N": n_pts,
                "cert_deg_ub": float(meta["cert_deg_ub"]),
                "max_norm_err": norm_err,
                "passed": ok,
            }
        )

    z3_summary: dict[str, Any] = {"skipped": True, "passed": True, "checks": []}
    if include_z3:
        checks = run_all_z3_sympy_checks()
        z3_ok = all(c.passed and c.assumptions_consistent for c in checks)
        z3_summary = {
            "skipped": False,
            "passed": z3_ok,
            "n_passed": sum(1 for c in checks if c.passed),
            "n_total": len(checks),
            "checks": [
                {"name": c.name, "passed": c.passed, "entailment": c.entailment_status}
                for c in checks
            ],
        }

    lean_summary: dict[str, Any] = {"skipped": True, "passed": True}
    if include_lean:
        repo_lean = Path(__file__).resolve().parents[2] / "lean"
        pos_files = (
            "MetricCovering.lean",
            "SupportGateDominance.lean",
            "SubmodularQCover.lean",
            "SphericalBlindSpot.lean",
        )
        if not repo_lean.is_dir():
            lean_summary = {"skipped": False, "passed": False, "error": "lean/ directory not found"}
        else:
            file_results: list[dict[str, Any]] = []
            lean_ok = True
            for fname in pos_files:
                proc = subprocess.run(
                    [
                        "lean",
                        "-D",
                        "warningAsError=true",
                        "-D",
                        "warn.sorry=true",
                        str(repo_lean / fname),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=120,
                    check=False,
                )
                ok = proc.returncode == 0
                if not ok:
                    lean_ok = False
                file_results.append({"file": fname, "returncode": proc.returncode, "passed": ok})
            lean_summary = {"skipped": False, "passed": lean_ok, "files": file_results}

    all_passed = bool(
        len(table) >= 86 and templates_ok and z3_summary["passed"] and lean_summary["passed"]
    )
    return {
        "all_passed": all_passed,
        "table_entries": len(table),
        "templates_verified": len(template_checks),
        "templates_passed": templates_ok,
        "source_doi": "10.5281/zenodo.25108994",
        "templates": template_checks,
        "z3_sympy": z3_summary,
        "lean": lean_summary,
        "native_engine": native_info(),
    }


def assert_certified(
    result: SelectionResult,
    embeddings: np.ndarray,
    qualities: np.ndarray,
    *,
    tau: float,
    k: int,
    metric: MetricKind = "angular",
    max_trash: int = 0,
    max_plausible_radius_rad: float | None = None,
    strict_support: bool = True,
) -> SelectionResult:
    """Fail-closed post-selection verifier enforcing Cover-TTC certification invariants."""
    x, q = _validate_shim_inputs(embeddings, qualities, k, tau, strict=strict_support)
    if len(result.indices) != k:
        msg = f"Selection cardinality mismatch: got {len(result.indices)}, expected {k}"
        raise RuntimeError(msg)
    if len(set(result.indices)) != k:
        msg = f"Selection contains duplicate indices: {result.indices}"
        raise RuntimeError(msg)
    m = x.shape[0]
    if any(i < 0 or i >= m for i in result.indices):
        msg = f"Selection index out of bounds [0, {m}): {result.indices}"
        raise RuntimeError(msg)

    actual_trash = int(np.sum(q[list(result.indices)] < tau))
    if actual_trash > max_trash:
        msg = f"Trash-budget violation: actual_trash={actual_trash} > max_trash={max_trash}"
        raise RuntimeError(msg)
    if result.trash_count != actual_trash:
        msg = f"Reported trash_count={result.trash_count} disagrees with actual={actual_trash}"
        raise RuntimeError(msg)

    plaus_mask = q >= tau
    recomputed_rho = compute_covering_radius(x, result.indices, mask=plaus_mask, metric=metric)
    if abs(recomputed_rho - result.covering_radius_plausible) > 1e-6:
        msg = (
            f"Covering radius drift: reported={result.covering_radius_plausible:.8f} "
            f"vs recomputed={recomputed_rho:.8f}"
        )
        raise RuntimeError(msg)
    if max_plausible_radius_rad is not None and recomputed_rho > max_plausible_radius_rad + 1e-9:
        msg = (
            f"Covering radius {recomputed_rho:.6f} rad exceeds certified ceiling "
            f"{max_plausible_radius_rad:.6f} rad"
        )
        raise RuntimeError(msg)
    return result


def select_batch_summary(results: Sequence[SelectionResult]) -> dict[str, float]:
    """Aggregate covering radius & trash statistics across a batch of SelectionResults."""
    if not results:
        msg = "results must be non-empty"
        raise ValueError(msg)
    return {
        "n_batches": float(len(results)),
        "mean_covering_radius_plausible_deg": float(
            np.mean([math.degrees(r.covering_radius_plausible) for r in results])
        ),
        "mean_trash_count": float(np.mean([r.trash_count for r in results])),
    }
