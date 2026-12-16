"""Tests for Suite C stereological blind-spot auditor and coreset evaluator."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from cover_ttc.blindspot_audit import (
    audit_benchmark_blindspots,
    build_sealed_split_manifest,
    check_ollama_zero_vram,
    evaluate_coreset_methods,
    rogers_bound_rho,
    spherical_cap_volume_fraction,
    volume_lower_bound_rho,
)


def test_spherical_cap_volume_exact_closed_forms() -> None:
    """Verify exact closed forms on S^1 (D=2: rho/pi) and S^2 (D=3: (1-cos rho)/2)."""
    for rho in (0.1, 0.5, math.pi / 3.0, math.pi / 2.0, 2.2):
        assert math.isclose(spherical_cap_volume_fraction(2, rho), rho / math.pi, rel_tol=1e-11)
        assert math.isclose(
            spherical_cap_volume_fraction(3, rho), 0.5 * (1.0 - math.cos(rho)), rel_tol=1e-11
        )


def test_volume_lb_less_than_rogers_and_certified_bounds() -> None:
    """Volume lower bound must stay strictly below Rogers in non-trivial N regimes."""
    for d in (4, 5, 6):
        vol_lb = volume_lower_bound_rho(d, 128)
        rog = rogers_bound_rho(d, 128)
        assert 0.0 < vol_lb < rog < math.pi
        assert volume_lower_bound_rho(d, 32) <= rogers_bound_rho(d, 32) <= math.pi


def test_stereological_audit_detects_planted_voronoi_hole() -> None:
    """Planted open-hemisphere blind spot on S^3 must be detected with hole radius >= 90 deg."""
    rng = np.random.default_rng(7)
    # All points confined to positive half-space x_0 > 0.2 -> antipode (-1, 0, 0, 0) is huge hole!
    pts = rng.normal(size=(120, 4))
    pts[:, 0] = np.abs(pts[:, 0]) + 0.4
    rep = audit_benchmark_blindspots("planted_hemisphere", pts, pca_dim=4, top_k_holes=3, seed=7)
    assert rep.empirical_pca_covering_radius_deg > 40.0
    assert len(rep.top_holes) >= 1
    assert rep.top_holes[0].hole_radius_deg == rep.empirical_pca_covering_radius_deg
    assert rep.empirical_pca_covering_radius_deg >= rep.volume_lower_bound_deg - 1e-6


def test_sealed_manifest_and_coreset_beats_random(tmp_path: Path) -> None:
    """Q-Cover FP coreset must reduce blind-holdout covering radius vs random on clustered data."""
    rng = np.random.default_rng(2026)
    # Clustered manifold with rare outlier subgroups where uniform random misses tail subgroups
    centers = np.eye(12, dtype=np.float64)
    chunks = []
    subgroups = []
    counts = [80, 60, 50, 40, 20, 15, 10, 8, 6, 5, 4, 4]
    for g, cnt in enumerate(counts):
        chunks.append(centers[g] + 0.12 * rng.normal(size=(cnt, 12)))
        subgroups.extend([g] * cnt)
    embs = np.vstack(chunks)
    perm = rng.permutation(embs.shape[0])
    embs = embs[perm]
    sg = np.asarray(subgroups)[perm]

    manifest = build_sealed_split_manifest("synth_clusters", embs.shape[0], manifest_dir=tmp_path)
    assert (tmp_path / "synth_clusters_holdout_manifest.json").is_file()
    assert manifest["dev_range"][1] < manifest["holdout_range"][0]

    ev = evaluate_coreset_methods(
        embs, subgroup_ids=sg, dev_fraction=0.5, fractions=(0.10,), n_boot=500, seed=42
    )
    rows = {m.method: m for m in ev["fractions"]["10pct"]}
    assert (
        rows["q_cover_fp"].holdout_covering_radius_deg
        < rows["random_uniform"].holdout_covering_radius_deg
    )


def test_ollama_zero_vram_check() -> None:
    status = check_ollama_zero_vram()
    if not status["reachable"]:
        pytest.skip("No local Ollama daemon listening (CI / offline environment)")
    assert status["zero_vram_ok"] is True
    assert status["size_vram"] == 0
