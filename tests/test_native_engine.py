"""Tests for the zero-dependency C++20 AVX-512/POSIX native engine & ctypes bridge."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cover_ttc.algorithms import (
    celf_qcover,
    load_certified_spherical_template,
    naive_submodular_qcover,
    normalize_rows,
    pure_gonzalez,
    support_gated_fp,
)
from cover_ttc.native_bridge import (
    native_available,
    native_celf_qcover,
    native_info,
    native_support_gated_fp,
    native_template_match,
    native_voronoi_holes,
)


def test_native_engine_compiles_and_reports_valid_abi() -> None:
    info = native_info()
    assert native_available() is True, f"Native C++20 engine failed to build: {info}"
    assert info["abi_version"] == 100
    assert info["isa_level"] in ("avx512", "scalar_posix")


@pytest.mark.parametrize("metric", ["angular", "euclidean"])
def test_native_fp_and_celf_exact_parity_with_python_and_scalar(metric: str) -> None:
    rng = np.random.default_rng(17)
    x = rng.normal(size=(256, 24))
    q = rng.uniform(0.0, 1.0, size=256)
    # Plant exact duplicate vectors to stress lowest-index tie-breaking!
    x[10] = x[3]
    q[10] = q[3]

    m_kind = "angular" if metric == "angular" else "euclidean"
    py_fp = support_gated_fp(x, q, 12, tau=0.35, metric=m_kind)
    nat_fp = native_support_gated_fp(x, q, 12, tau=0.35, metric=m_kind, require_native=True)
    sc_fp = native_support_gated_fp(
        x, q, 12, tau=0.35, metric=m_kind, force_scalar=True, require_native=True
    )
    assert nat_fp.indices == sc_fp.indices == py_fp.indices
    assert nat_fp.trash_count == py_fp.trash_count == 0
    assert math.isclose(
        nat_fp.covering_radius_plausible, py_fp.covering_radius_plausible, abs_tol=1e-9
    )

    py_gonz = pure_gonzalez(x, q, 10, tau=0.35, seed_idx=5, metric=m_kind)
    nat_gonz = native_support_gated_fp(
        x, q, 10, tau=0.35, metric=m_kind, unweighted_mode=True, seed_idx=5, require_native=True
    )
    assert nat_gonz.indices == py_gonz.indices

    py_celf = celf_qcover(x, q, 12, sigma=0.65, tau=0.35, metric=m_kind)
    py_naive = naive_submodular_qcover(x, q, 12, sigma=0.65, tau=0.35, metric=m_kind)
    nat_celf = native_celf_qcover(
        x, q, 12, sigma=0.65, tau=0.35, metric=m_kind, require_native=True
    )
    sc_celf = native_celf_qcover(
        x, q, 12, sigma=0.65, tau=0.35, metric=m_kind, force_scalar=True, require_native=True
    )
    sc_naive = native_celf_qcover(
        x,
        q,
        12,
        sigma=0.65,
        tau=0.35,
        metric=m_kind,
        naive_mode=True,
        force_scalar=True,
        require_native=True,
    )
    assert (
        nat_celf.indices
        == sc_celf.indices
        == sc_naive.indices
        == py_celf.indices
        == py_naive.indices
    )
    assert nat_celf.objective_value is not None and py_celf.objective_value is not None
    assert math.isclose(nat_celf.objective_value, py_celf.objective_value, rel_tol=1e-11)


def test_native_100k_fp_zero_mismatches_avx_vs_scalar() -> None:
    """W3 Gate: 0 selected-index mismatches scalar vs SIMD across 100,000 candidates."""
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(100_000, 16))
    q = rng.uniform(0.0, 1.0, size=100_000)
    res_simd = native_support_gated_fp(x, q, 8, tau=0.40, require_native=True)
    res_sc = native_support_gated_fp(x, q, 8, tau=0.40, force_scalar=True, require_native=True)
    assert res_simd.indices == res_sc.indices
    assert res_simd.trash_count == 0
    assert math.isclose(
        res_simd.covering_radius_plausible, res_sc.covering_radius_plausible, abs_tol=1e-12
    )


def test_native_template_match_and_voronoi_holes_parity() -> None:
    rng = np.random.default_rng(99)
    # Confine to positive x_0 half-space so a clear Voronoi blind spot exists
    pts = rng.normal(size=(160, 4))
    pts[:, 0] = np.abs(pts[:, 0]) + 0.35
    pts = normalize_rows(pts)
    q = rng.uniform(0.4, 1.0, size=160)
    q[:15] = 0.01

    tpl, _ = load_certified_spherical_template(4, 16)
    sel_simd = native_template_match(pts, q, tpl, 16, tau=0.25)
    sel_sc = native_template_match(pts, q, tpl, 16, tau=0.25, force_scalar=True)
    assert sel_simd == sel_sc
    assert len(set(sel_simd)) == 16
    assert all(q[i] >= 0.25 for i in sel_simd)

    vh_simd = native_voronoi_holes(pts, top_k=3, n_random_probes=4096, seed=7)
    vh_sc = native_voronoi_holes(pts, top_k=3, n_random_probes=4096, seed=7, force_scalar=True)
    assert vh_simd["max_covering_radius_rad"] == vh_sc["max_covering_radius_rad"]
    assert vh_simd["max_covering_radius_deg"] > 60.0
    assert len(vh_simd["holes"]) >= 1
