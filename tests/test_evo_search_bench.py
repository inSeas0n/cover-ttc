"""Tests for Suite B evolutionary search + PACE selective verification."""

from __future__ import annotations

import numpy as np

from cover_ttc.evo_search_bench import (
    pace_selective_top1,
    project_bipartite_star_cone,
    run_evo_search_benchmark,
)


def test_bipartite_cone_projection_kkt_invariants() -> None:
    """Verify sum(residual) == 0 and <residual, proj> == 0 (Moreau decomposition)."""
    rng = np.random.default_rng(5)
    for _ in range(25):
        mu = rng.uniform(0.0, 1.0, size=6)
        proj, res = project_bipartite_star_cone(mu, [0, 1], [2])
        assert abs(float(np.sum(res))) < 1e-10
        assert abs(float(np.dot(res, proj))) < 1e-10
        assert float(np.min(proj[[0, 1]])) >= float(proj[2]) - 1e-10


def test_pace_selective_top1_identifies_dominant_candidate_and_saves_calls() -> None:
    """PACE must identify a clearly superior candidate early with > 30% verifier call savings."""
    rng = np.random.default_rng(19)
    # Candidate 2 has true pass rate 0.90; rivals have 0.20..0.35 over 80 tasks
    probs = np.array([0.20, 0.30, 0.90, 0.25, 0.15, 0.32])
    mat = (rng.random((80, 6)) < probs[None, :]).astype(np.float64)
    out = pace_selective_top1(mat, alpha=0.05)
    assert out.certified_winner == 2
    assert out.stopped_early is True
    assert out.verifier_savings_frac > 0.30


def test_evo_search_qcover_beats_baselines_with_zero_trash() -> None:
    """On multi-modal evolutionary search, Q-Cover must beat Top-PRM/i.i.d. with 0% trash."""
    res = run_evo_search_benchmark(
        n_dev_trials=15, n_holdout_trials=40, pool_size=64, budget_k=8, n_boot=500, seed=101
    )
    by_m = {m.method: m for m in res["methods"]}
    assert by_m["q_cover_support_fp"].mean_trash_picks == 0.0
    assert by_m["q_cover_celf"].mean_trash_picks == 0.0
    assert by_m["pure_gonzalez"].trash_waste_rate > 0.20
    assert (
        by_m["q_cover_support_fp"].mean_unique_basins_found
        > by_m["iid_bon"].mean_unique_basins_found
    )
    assert by_m["q_cover_support_fp"].hit_any_solution_rate > by_m["top_prm"].hit_any_solution_rate
    assert by_m["q_cover_support_fp"].pace_verifier_savings_frac > 0.15
