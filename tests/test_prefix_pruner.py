"""Fast torch-free unit tests for cover_ttc.prefix_pruner (runs in lean CI)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from cover_ttc.prefix_pruner import (
    compute_prefix_token_savings,
    prune_prefix_pool,
    prune_prefix_texts,
)


def test_prefix_token_savings_exact_formulas() -> None:
    # M=16 -> k=4 at prefix=48, max_new_tokens=256:
    # pruned = 16*48 + 4*208 = 1600 vs full = 16*256 = 4096 -> savings = 2496/4096 = 60.9375%
    est = compute_prefix_token_savings(16, 4, 48, 256)
    assert math.isclose(est, 2496.0 / 4096.0, rel_tol=1e-12)

    # Actual variable completion lengths
    actual = compute_prefix_token_savings(
        4,
        2,
        48,
        256,
        actual_prefix_lens=[48, 48, 30, 48],
        actual_total_lens=[200, 200, 30, 100],
        kept_indices=[0, 1],
    )
    # Unpruned total = 530; kept cost = 200 + 200 + 30 + 48 = 478 -> savings = 52 / 530
    assert math.isclose(actual, 52.0 / 530.0, rel_tol=1e-12)


def test_prune_prefix_pool_escapes_mode_collapse_and_blocks_trash() -> None:
    # 10 duplicate wrong-mode prefixes (high quality), 4 distinct plausible basins, 2 trash prefixes
    embs = np.zeros((16, 6), dtype=np.float64)
    quals = np.zeros(16, dtype=np.float64)
    for i in range(10):
        embs[i] = [1.0, 0.02 * i, 0.0, 0.0, 0.0, 0.0]
        quals[i] = 0.90 - 0.005 * i
    embs[10] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    quals[10] = 0.65
    embs[11] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    quals[11] = 0.62
    embs[12] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    quals[12] = 0.60
    embs[13] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    quals[13] = 0.58
    # Trash prefixes (far away, q=0.02 < tau=0.45)
    embs[14] = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    quals[14] = 0.02
    embs[15] = [0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    quals[15] = 0.01

    res = prune_prefix_pool(embs, quals, 4, mode="support_gated_fp", tau=0.45, strict=True)
    assert len(res.kept_indices) == 4
    assert len(res.pruned_indices) == 12
    assert 14 not in res.kept_indices and 15 not in res.kept_indices
    assert res.selection.trash_count == 0
    # Must escape dominant wrong mode and cover distinct plausible branches
    assert len(set(res.kept_indices) & {10, 11, 12, 13}) == 3


def test_prune_prefix_texts_pluggable_callbacks_and_strict_controls() -> None:
    texts = [
        "Step 1: let x = 5",
        "Step 1: let x = 5 ",
        "Approach B: factor polynomial",
        "Approach C: geometric proof",
        "gibberish %%% ###",
    ]

    def fake_embedder(items: list[str] | tuple[str, ...] | object) -> np.ndarray:
        assert isinstance(items, (list, tuple))
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.05, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )

    def fake_scorer(items: list[str] | tuple[str, ...] | object) -> np.ndarray:
        assert isinstance(items, (list, tuple))
        return np.array([0.88, 0.85, 0.72, 0.70, 0.05], dtype=np.float64)

    res = prune_prefix_texts(
        texts,
        3,
        embedder=fake_embedder,
        scorer=fake_scorer,
        mode="celf_qcover",
        tau=0.40,
        sigma=0.50,
        strict=True,
    )
    assert 4 not in res.kept_indices
    assert {2, 3}.issubset(set(res.kept_indices))
    assert len(set(res.kept_indices) & {0, 1}) == 1
    assert res.selection.trash_count == 0

    with pytest.raises(ValueError, match="Strict mode rejected empty support"):
        prune_prefix_texts(
            texts, 2, embedder=fake_embedder, scorer=fake_scorer, tau=0.95, strict=True
        )


def test_phase1_qwen_verifiers_and_stop_file_rc3(tmp_path: Path) -> None:
    """Verify exact GSM8K/IFEval verifiers and --stop-file rc=3 checkpoint gate (torch-free)."""
    import os
    import subprocess
    import sys

    from benchmarks.run_phase1_qwen_cpu import (
        verify_gsm8k_completion,
        verify_ifeval_completion,
    )

    ok_g, mal_g = verify_gsm8k_completion("We get 9 * 2 = 18.\n#### 18", "Step\n#### 18")
    assert ok_g is True and mal_g is False
    bad_g, mal_empty = verify_gsm8k_completion("no digits here", "#### 42")
    assert bad_g is False and mal_empty is True

    ok_if, rate_if, mal_if = verify_ifeval_completion(
        "<<My Title>>\n\nThis has no commas and mentions correlated experiencing.",
        ["detectable_format:title", "punctuation:no_comma", "keywords:existence"],
        [{}, {}, {"keywords": ["correlated", "experiencing"]}],
    )
    assert ok_if is True and rate_if == 1.0 and mal_if is False

    # Verify --stop-file triggers clean rc=3 before loading model weights
    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop\n", encoding="utf-8")
    out_json = tmp_path / "qwen_partial.json"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks" / "run_phase1_qwen_cpu.py"),
            "--stop-file",
            str(stop_file),
            "--out-json",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 3, f"Expected rc=3, got {proc.returncode}: {proc.stderr}"
    assert out_json.is_file()
