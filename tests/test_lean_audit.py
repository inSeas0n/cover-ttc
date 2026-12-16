"""Kernel-checked Lean 4.37.0 positive proof & 7 failing negative-control audit tests."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
LEAN_DIR: Path = REPO_ROOT / "lean"

POSITIVE_FILES: tuple[str, ...] = (
    "MetricCovering.lean",
    "SupportGateDominance.lean",
    "SubmodularQCover.lean",
    "SphericalBlindSpot.lean",
)

NEGATIVE_FILES: tuple[str, ...] = (
    "neg_triangle_ineq_dropped_gonzalez.lean",
    "neg_unweighted_trash_outlier_waste.lean",
    "neg_supermodular_kernel_breaks_diminishing.lean",
    "neg_negative_weight_breaks_monotonicity.lean",
    "neg_basin_smaller_than_covering_radius.lean",
    "neg_vol_bound_under_covered.lean",
    "neg_polar_convexity_violated.lean",
)

ALLOWED_AXIOMS: set[str] = {"propext", "Quot.sound"}
FORBIDDEN_TOKENS: tuple[str, ...] = (
    "import Mathlib",
    "sorry",
    "native_decide",
    "Lean.ofReduceBool",
    "by grind",
    "grind",
    "Classical.choice",
)


def _resolve_lean_bin() -> str:
    found = shutil.which("lean")
    if found:
        return found
    exe = "lean.exe" if os.name == "nt" else "lean"
    elan_bin = Path.home() / ".elan" / "bin" / exe
    if elan_bin.is_file():
        return str(elan_bin)
    return "lean"


def _run_lean(path: Path) -> subprocess.CompletedProcess[str]:
    timeout_sec = int(os.environ.get("COVER_TTC_LEAN_MAX_SECONDS", "120"))
    return subprocess.run(
        [_resolve_lean_bin(), "-D", "warningAsError=true", "-D", "warn.sorry=true", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout_sec,
        check=False,
    )


@pytest.mark.parametrize("filename", POSITIVE_FILES)
def test_positive_lean_proof_and_axioms(filename: str) -> None:
    path = LEAN_DIR / filename
    assert path.is_file(), f"Missing positive Lean proof: {path}"
    src = path.read_text(encoding="utf-8")
    # Strip block/line comments when scanning for forbidden tokens in proof code
    code_no_comments = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_no_comments = re.sub(r"--[^\n]*", "", code_no_comments)
    for tok in FORBIDDEN_TOKENS:
        assert tok not in code_no_comments, f"Forbidden token {tok!r} in {filename}"

    proc = _run_lean(path)
    assert proc.returncode == 0, f"Lean failed on {filename}:\n{proc.stdout}\n{proc.stderr}"

    # Audit every `#print axioms` output line
    axiom_lines = [
        ln.strip()
        for ln in proc.stdout.splitlines()
        if "depends on axioms:" in ln or "does not depend on any axioms" in ln
    ]
    assert len(axiom_lines) >= 3, f"Expected >= 3 #print axioms checks in {filename}"
    for ln in axiom_lines:
        if "does not depend on any axioms" in ln:
            continue
        m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", ln)
        assert m is not None, f"Unparseable axiom line: {ln}"
        axioms = {a.strip() for a in m.group(1).split(",") if a.strip()}
        assert axioms <= ALLOWED_AXIOMS, f"Disallowed axioms in {filename}: {axioms}"


@pytest.mark.parametrize("filename", NEGATIVE_FILES)
def test_negative_lean_control_fails_elaboration(filename: str) -> None:
    path = LEAN_DIR / "neg" / filename
    assert path.is_file(), f"Missing negative control: {path}"
    proc = _run_lean(path)
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 1, f"Negative control {filename} did NOT fail with rc=1:\n{combined}"
    assert "proved that the proposition" in combined, (
        f"Negative control {filename} failed for wrong reason (must be elaboration refutation, "
        f"not syntax/import error):\n{combined}"
    )
