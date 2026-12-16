"""Unit and mathematical invariant tests for cover_ttc.algorithms."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from cover_ttc.algorithms import (
    DEFAULT_SPHERICAL_CERT_ROOT,
    calibrate_kernel_bandwidth_dev,
    calibrate_support_threshold_dev,
    celf_qcover,
    certified_template_steering,
    compute_covering_radius,
    iid_bon,
    load_certified_spherical_template,
    logdet_dpp,
    naive_submodular_qcover,
    normalize_rows,
    pairwise_angular_distance,
    pairwise_distance,
    pure_gonzalez,
    support_gated_fp,
    top_prm,
    weighted_k_center,
)


def test_celf_exact_zero_drift_vs_naive_greedy() -> None:
    """Lazy CELF must match naive submodular greedy with 0 selected-index drift."""
    for seed in (0, 7, 42):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(80, 12))
        q = rng.uniform(0.05, 1.0, size=80)
        q[:10] = 0.01
        r_celf = celf_qcover(x, q, 10, sigma=0.6, tau=0.2)
        r_naive = naive_submodular_qcover(x, q, 10, sigma=0.6, tau=0.2)
        assert r_celf.indices == r_naive.indices
        assert r_celf.objective_value is not None and r_naive.objective_value is not None
        assert math.isclose(
            r_celf.objective_value, r_naive.objective_value, rel_tol=1e-12, abs_tol=1e-12
        )
        assert int(r_celf.diagnostics["n_gain_evals"]) < int(r_celf.diagnostics["naive_gain_evals"])


def test_support_gated_fp_zero_trash_and_anti_trash_dominance() -> None:
    """Constructive anti-trash obstruction: pure Gonzalez picks trash; Support-Gated FP picks 0."""
    # Dominant wrong mode near e_0, target basin near e_1, far trash outlier at -e_0 (q=0)
    x = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # 0: dominant wrong mode (q=0.90)
            [0.99, 0.14, 0.0, 0.0],  # 1: duplicate wrong mode (q=0.88)
            [0.0, 1.0, 0.0, 0.0],  # 2: true solution basin (q=0.60 >= tau=0.50)
            [-1.0, 0.0, 0.0, 0.0],  # 3: far antipodal trash outlier (q=0.00 < tau=0.50)
        ],
        dtype=np.float64,
    )
    q = np.array([0.90, 0.88, 0.60, 0.00], dtype=np.float64)

    unw = pure_gonzalez(x, q, 2, tau=0.50)
    assert unw.indices == (0, 3)
    assert unw.trash_count == 1

    gated = support_gated_fp(x, q, 2, tau=0.50)
    assert gated.indices == (0, 2)
    assert gated.trash_count == 0
    assert gated.covering_radius_plausible < 0.2


def test_gonzalez_2approx_exact_exhaustive_check() -> None:
    """Exhaustively verify Gonzalez <= 2 * OPT covering radius on random finite spaces."""
    rng = np.random.default_rng(123)
    x = normalize_rows(rng.normal(size=(14, 5)))
    q = np.ones(14, dtype=np.float64)
    k = 3
    res = pure_gonzalez(x, q, k, seed_idx=0)
    dmat = pairwise_angular_distance(x)
    opt_rad = min(
        float(np.max(np.min(dmat[:, list(comb)], axis=1)))
        for comb in itertools.combinations(range(14), k)
    )
    assert res.covering_radius_all <= 2.0 * opt_rad + 1e-12


def test_weighted_k_center_plesnik_2approx_exhaustive() -> None:
    """Exhaustively verify Plesnik weighted k-center <= 2 * OPT weighted covering radius."""
    rng = np.random.default_rng(321)
    x = normalize_rows(rng.normal(size=(12, 4)))
    q = rng.uniform(0.1, 1.0, size=12)
    k = 3
    res = weighted_k_center(x, q, k, tau=0.0)
    dmat = pairwise_angular_distance(x)
    opt_wrad = min(
        float(np.max(q * np.min(dmat[:, list(comb)], axis=1)))
        for comb in itertools.combinations(range(12), k)
    )
    assert res.objective_value is not None
    assert res.objective_value <= 2.0 * opt_wrad + 1e-7


def test_certified_spherical_templates_read_only_s3_s4_s5() -> None:
    """Verify certified S^3/S^4/S^5 templates load read-only and steer with 0 trash."""
    rng = np.random.default_rng(99)
    x = rng.normal(size=(96, 16))
    q = rng.uniform(0.4, 1.0, size=96)
    q[:12] = 0.01
    for dim in (4, 5, 6):
        coords, meta = load_certified_spherical_template(
            dim, 8, cert_root=DEFAULT_SPHERICAL_CERT_ROOT
        )
        assert coords.shape[1] == dim
        assert np.allclose(np.linalg.norm(coords, axis=1), 1.0, atol=1e-9)
        assert meta["D"] == dim
        res = certified_template_steering(x, q, 8, tau=0.2, ambient_dim=dim)
        assert len(res.indices) == 8
        assert len(set(res.indices)) == 8
        assert res.trash_count == 0


def test_baselines_and_dev_calibrators() -> None:
    """Check Top-PRM, i.i.d. BoN, Log-Det DPP, Euclidean metric, and dev calibrators."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(50, 8))
    q = rng.uniform(0.0, 1.0, size=50)
    y = q > 0.6

    tau = calibrate_support_threshold_dev(q, y, target_recall=0.95)
    sigma = calibrate_kernel_bandwidth_dev(x, percentile=25.0)
    assert 0.5 <= tau <= 0.8
    assert sigma > 0.0

    r_top = top_prm(x, q, 5, tau=tau)
    assert len(r_top.indices) == 5
    assert q[r_top.indices[0]] == pytest.approx(float(np.max(q)))

    r_bon1 = iid_bon(x, q, 5, tau=tau, seed=7)
    r_bon2 = iid_bon(x, q, 5, tau=tau, seed=7)
    assert r_bon1.indices == r_bon2.indices

    r_dpp = logdet_dpp(x, q, 5, sigma=sigma, tau=tau)
    assert len(set(r_dpp.indices)) == 5

    # Euclidean metric consistency + zero-norm guard
    x_zero = np.vstack([np.zeros((1, 8)), x[:5]])
    u_zero = normalize_rows(x_zero)
    assert np.allclose(np.linalg.norm(u_zero, axis=1), 1.0)
    de = pairwise_distance(x[:10], metric="euclidean")
    assert np.allclose(np.diag(de), 0.0)
    assert compute_covering_radius(x[:10], [0, 1], metric="euclidean") >= 0.0


def test_input_validation_rejects_bad_inputs() -> None:
    x = np.ones((5, 3))
    q = np.ones(5)
    with pytest.raises(ValueError, match="k must satisfy"):
        support_gated_fp(x, q, 0, tau=0.0)
    with pytest.raises(ValueError, match="non-finite"):
        support_gated_fp(np.array([[np.nan, 1.0]]), np.array([1.0]), 1, tau=0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        celf_qcover(x, q, 2, sigma=-0.1)
