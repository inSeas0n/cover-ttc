"""Tests for standalone cover_ttc.adapters.agent_evolve_adapter."""

from __future__ import annotations

import json

import numpy as np

from cover_ttc.adapters.agent_evolve_adapter import (
    AdapterConfig,
    AgentEvolveCoverAdapter,
    CandidateRecord,
    infer_island_role,
    is_exempt_source,
)


def test_island_role_and_exempt_source_helpers() -> None:
    assert infer_island_role("explorer_island_1") == "explorer"
    assert infer_island_role("polisher_optuna") == "polisher"
    assert infer_island_role("main_exploiter") == "exploiter"
    assert is_exempt_source("vise") is True
    assert is_exempt_source("S_CODE") is True
    assert is_exempt_source("diff_edit") is False


def test_adapter_preserves_exempt_dedups_fp_and_blocks_trash() -> None:
    rng = np.random.default_rng(42)
    cands = [
        # Exempt source with low prior must STILL be preserved unconditionally
        CandidateRecord(
            "c_exempt", rng.normal(size=8), 0.10, mutation_source="vise", island="explorer_0"
        ),
        # Duplicate behavioral fingerprints: higher prior must win
        CandidateRecord("c_dup_lo", [1, 0, 0, 0, 0, 0, 0, 0], 0.70, behavior_fingerprint="fp_A"),
        CandidateRecord("c_dup_hi", [1, 0, 0, 0, 0, 0, 0, 0], 0.85, behavior_fingerprint="fp_A"),
        # Far trash outlier (q = 0.01 < tau = 0.40) must NOT be picked
        CandidateRecord(
            "c_trash", [-10, 0, 0, 0, 0, 0, 0, 0], 0.01, behavior_fingerprint="fp_trash"
        ),
        # Distinct plausible candidates
        CandidateRecord("c_p1", [0, 1, 0, 0, 0, 0, 0, 0], 0.65, behavior_fingerprint="fp_1"),
        CandidateRecord("c_p2", [0, 0, 1, 0, 0, 0, 0, 0], 0.62, behavior_fingerprint="fp_2"),
        CandidateRecord("c_p3", [0, 0, 0, 1, 0, 0, 0, 0], 0.58, behavior_fingerprint="fp_3"),
    ]
    adapter = AgentEvolveCoverAdapter(AdapterConfig(mode="support_gated_fp", tau=0.40))
    receipt = adapter.select(cands, budget_k=4, island="explorer_0")
    assert "c_exempt" in receipt.exempt_preserved_ids
    assert "c_exempt" in receipt.selected_ids
    assert "c_dup_lo" in receipt.dedup_dropped_ids
    assert "c_trash" not in receipt.selected_ids
    assert receipt.trash_count == 0
    assert len(receipt.selected_ids) == 4
    # Receipt must be cleanly JSON-serializable
    serialized = json.dumps(receipt.to_dict())
    assert "support_gated_fp" in serialized


def test_adapter_exploiter_island_uses_pure_top_prm_and_all_modes_run() -> None:
    rng = np.random.default_rng(7)
    cands = [
        CandidateRecord(f"c_{i}", rng.normal(size=8), float(0.5 + 0.02 * i), island="explorer_0")
        for i in range(16)
    ]
    # Exploiter island stays pure top_prm when explorer_only_diversity=True
    rec_exp = AgentEvolveCoverAdapter(AdapterConfig(mode="celf_qcover", tau=0.4)).select(
        cands, budget_k=4, island="exploiter_1"
    )
    assert rec_exp.island_role == "exploiter"
    assert rec_exp.mode_used == "top_prm"
    assert rec_exp.selected_ids == ("c_15", "c_14", "c_13", "c_12")

    # All 4 explorer modes execute cleanly
    for mode in ("support_gated_fp", "celf_qcover", "weighted_k_center", "certified_template"):
        rec = AgentEvolveCoverAdapter(AdapterConfig(mode=mode, tau=0.4)).select(
            cands, budget_k=6, island="explorer_0"
        )
        assert len(rec.selected_ids) == 6
        assert len(set(rec.selected_ids)) == 6
