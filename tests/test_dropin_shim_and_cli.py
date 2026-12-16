"""Tests for Drop-In Shim (fail-closed negative controls) and installed `cover-ttc` CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cover_ttc import __version__
from cover_ttc.algorithms import SelectionResult
from cover_ttc.shim import (
    assert_certified,
    audit_blindspots,
    prune_prefixes,
    select_candidates,
    verify_certificates,
)


def test_shim_backends_agree_and_pass_assert_certified() -> None:
    assert __version__ == "1.0.0"
    rng = np.random.default_rng(314)
    x = rng.normal(size=(96, 12))
    q = rng.uniform(0.3, 1.0, size=96)
    q[:10] = 0.02

    for mode in ("support_gated_fp", "celf_qcover"):
        r_auto = select_candidates(
            x, q, 8, mode=mode, tau=0.25, sigma=0.60, backend="auto", strict=True
        )
        r_py = select_candidates(
            x, q, 8, mode=mode, tau=0.25, sigma=0.60, backend="python", strict=True
        )
        assert r_auto.indices == r_py.indices
        assert r_auto.trash_count == 0
        assert_certified(r_auto, x, q, tau=0.25, k=8, max_trash=0)

    pr = prune_prefixes(x[:16], q[:16], 4, mode="support_gated_fp", tau=0.25, strict=True)
    assert len(pr.kept_indices) == 4
    assert len(pr.pruned_indices) == 12
    assert pr.estimated_token_savings_frac > 0.60

    rep_auto = audit_blindspots("shim_test", x, pca_dim=4, top_k_holes=3, backend="auto")
    rep_py = audit_blindspots("shim_test", x, pca_dim=4, top_k_holes=3, backend="python")
    assert rep_auto.certified_template_ub_deg is not None
    assert rep_py.certified_template_ub_deg == rep_auto.certified_template_ub_deg


def test_shim_fail_closed_negative_controls() -> None:
    """Hard-Negative Control #3: bad inputs and strict empty support MUST fail closed."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(16, 8))
    q = rng.uniform(0.2, 0.8, size=16)

    # 1. NaN embeddings
    x_nan = x.copy()
    x_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        select_candidates(x_nan, q, 4, tau=0.3)

    # 2. Mismatched quality vector length
    with pytest.raises(ValueError, match="qualities must have shape"):
        select_candidates(x, q[:10], 4, tau=0.3)

    # 3. Invalid k > M
    with pytest.raises(ValueError, match="k must satisfy"):
        select_candidates(x, q, 17, tau=0.3)

    # 4. tau > max(qualities) with strict=True MUST fail closed
    with pytest.raises(ValueError, match="Strict support check failed"):
        select_candidates(x, q, 4, tau=0.99, strict=True)

    with pytest.raises(ValueError, match="Strict support check failed"):
        res_valid = select_candidates(x, q, 4, tau=0.3)
        assert_certified(res_valid, x, q, tau=0.99, k=4, strict_support=True)

    # 5. Tampered SelectionResult with trash or drifted radius MUST raise RuntimeError
    q_tr = q.copy()
    q_tr[0] = 0.01
    bad_trash = SelectionResult(
        method="fake",
        indices=(0, 1, 2, 3),
        covering_radius_plausible=0.5,
        covering_radius_all=0.5,
        trash_count=1,
    )
    with pytest.raises(RuntimeError, match="Trash-budget violation"):
        assert_certified(bad_trash, x, q_tr, tau=0.3, k=4, max_trash=0)

    good = select_candidates(x, q, 4, tau=0.3)
    drifted = SelectionResult(
        method=good.method,
        indices=good.indices,
        covering_radius_plausible=good.covering_radius_plausible + 0.25,
        covering_radius_all=good.covering_radius_all,
        trash_count=good.trash_count,
    )
    with pytest.raises(RuntimeError, match="Covering radius drift"):
        assert_certified(drifted, x, q, tau=0.3, k=4, max_trash=0)


def test_verify_certificates_passes_standalone() -> None:
    rep = verify_certificates(include_z3=True, include_lean=False)
    assert rep["all_passed"] is True
    assert rep["table_entries"] == 86
    assert rep["templates_verified"] == 10
    assert rep["z3_sympy"]["n_passed"] == 5


def test_installed_cli_works_outside_cwd_without_pythonpath(tmp_path: Path) -> None:
    """Hard-Negative Control #2: installed `cover-ttc` CLI runs from tmp_path with no PYTHONPATH."""
    cli_bin = shutil.which("cover-ttc")
    assert cli_bin is not None, "Installed cover-ttc entrypoint not found on PATH"

    clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    clean_env["CUDA_VISIBLE_DEVICES"] = "-1"
    clean_env["PYTHONUTF8"] = "1"

    # 1. audit-summary --json
    p_sum = subprocess.run(
        [cli_bin, "audit-summary", "--json"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert p_sum.returncode == 0, f"audit-summary failed:\n{p_sum.stdout}\n{p_sum.stderr}"
    sum_data = json.loads(p_sum.stdout)
    assert sum_data["version"] == "1.0.0"
    assert sum_data["templates_passed"] is True
    assert sum_data["vendored_templates_verified"] == 10

    # 2. select --strict (using JSON input written inside tmp_path)
    rng = np.random.default_rng(7)
    in_json = tmp_path / "pool.json"
    in_json.write_text(
        json.dumps(
            {
                "embeddings": rng.normal(size=(32, 8)).tolist(),
                "qualities": rng.uniform(0.4, 0.9, size=32).tolist(),
            }
        ),
        encoding="utf-8",
    )
    p_sel = subprocess.run(
        [cli_bin, "select", "--input", str(in_json), "--k", "6", "--tau", "0.35", "--strict"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert p_sel.returncode == 0, f"select failed:\n{p_sel.stdout}\n{p_sel.stderr}"
    sel_data = json.loads(p_sel.stdout)
    assert len(sel_data["indices"]) == 6
    assert sel_data["trash_count"] == 0

    # 3. verify-certs --skip-z3
    p_ver = subprocess.run(
        [cli_bin, "verify-certs", "--skip-z3"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert p_ver.returncode == 0, f"verify-certs failed:\n{p_ver.stdout}\n{p_ver.stderr}"
    assert json.loads(p_ver.stdout)["all_passed"] is True
