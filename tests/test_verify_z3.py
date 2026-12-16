"""Tests for Z3 QF_LRA/QF_NRA, SymPy, and benchmark rc=3 checkpoint gate."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from cover_ttc.verify_z3 import run_all_z3_sympy_checks

REPO_ROOT: Path = Path(__file__).resolve().parents[1]


def test_all_z3_sympy_verifications_pass_with_anti_vacuity() -> None:
    checks = run_all_z3_sympy_checks()
    assert len(checks) == 5
    for chk in checks:
        assert chk.assumptions_consistent is True, f"{chk.name} failed anti-vacuity"
        assert chk.entailment_status == "unsat", f"{chk.name} entailment={chk.entailment_status}"
        assert chk.passed is True, f"{chk.name} failed: {chk.details}"


def test_benchmark_runner_honors_stop_file_rc3(tmp_path: Path) -> None:
    """Verify --stop-file triggers clean rc = 3 checkpoint JSON before heavy suites."""
    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop\n", encoding="utf-8")
    out_json = tmp_path / "partial.json"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "run_phase0_benchmarks.py"),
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
