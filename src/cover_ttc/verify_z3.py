"""Deterministic Z3 (QF_LRA / QF_NRA) and SymPy verification suite for Cover-TTC (Phase 0).

Every Z3 theorem enforces the anti-vacuity gate (`sat(hypotheses)` BEFORE checking
`unsat(hypotheses and Not(claim))`), fails closed on `z3.unknown`, and pairs positive
theorems with explicit sharpness witnesses (`sat`) and dropped-hypothesis negative
controls (`sat` counterexamples).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import sympy as sp
import z3


@dataclass(frozen=True, slots=True)
class VerificationCheck:
    """Single deterministic solver check verdict."""

    name: str
    passed: bool
    assumptions_consistent: bool
    entailment_status: str
    details: dict[str, Any]


def _z3_check_entailment(
    hypotheses: Any,
    claim: Any,
    *,
    timeout_ms: int = 10_000,
) -> tuple[bool, str, dict[str, str]]:
    """Run anti-vacuity check `sat(hypotheses)` followed by `unsat(hypotheses & !claim)`."""
    ctx = z3.Context()
    # Caller constructs formulas in default context; use fresh solver on same ctx
    del ctx
    s_vac = z3.Solver()
    s_vac.set("timeout", timeout_ms)
    s_vac.add(hypotheses)
    vac_res = s_vac.check()
    assumptions_consistent = vac_res == z3.sat

    s_ent = z3.Solver()
    s_ent.set("timeout", timeout_ms)
    s_ent.add(hypotheses, z3.Not(claim))
    ent_res = s_ent.check()
    witness: dict[str, str] = {}
    if ent_res == z3.sat:
        m = s_ent.model()
        witness = {str(d): str(m[d]) for d in m.decls()}
    return assumptions_consistent, str(ent_res), witness


def verify_gonzalez_two_approx_z3() -> VerificationCheck:
    """QF_LRA verification of Gonzalez 2-approx, tightness witness, and dropped-triangle neg."""
    rho, r_opt, d_uv, d_uo, d_vo = z3.Reals("rho r_opt d_uv d_uo d_vo")
    hyps = z3.And(
        rho >= 0,
        r_opt >= 0,
        d_uv >= 0,
        d_uo >= 0,
        d_vo >= 0,
        rho <= d_uv,  # Gonzalez pairwise separation >= rho
        d_uo <= r_opt,  # Pigeonhole collision at optimal center o
        d_vo <= r_opt,
        d_uv <= d_uo + d_vo,  # Triangle inequality + symmetry
    )
    claim = rho <= 2 * r_opt
    vac_ok, ent_status, cex = _z3_check_entailment(hyps, claim)

    # Sharpness witness: equality rho == 2 * r_opt with r_opt > 0
    s_sharp = z3.Solver()
    s_sharp.set("timeout", 10_000)
    s_sharp.add(hyps, r_opt > 0, rho == 2 * r_opt)
    sharp_res = s_sharp.check()
    sharp_ok = sharp_res == z3.sat

    # Negative control: drop triangle inequality -> rho > 2 * r_opt becomes sat
    hyps_no_tri = z3.And(
        rho >= 0,
        r_opt >= 0,
        d_uv >= 0,
        d_uo >= 0,
        d_vo >= 0,
        rho <= d_uv,
        d_uo <= r_opt,
        d_vo <= r_opt,
    )
    s_neg = z3.Solver()
    s_neg.set("timeout", 10_000)
    s_neg.add(hyps_no_tri, rho > 2 * r_opt)
    neg_res = s_neg.check()
    neg_ok = neg_res == z3.sat
    neg_model = {str(d): str(s_neg.model()[d]) for d in s_neg.model().decls()} if neg_ok else {}

    passed = vac_ok and (ent_status == "unsat") and sharp_ok and neg_ok
    return VerificationCheck(
        name="z3_gonzalez_two_approx",
        passed=passed,
        assumptions_consistent=vac_ok,
        entailment_status=ent_status,
        details={
            "sharpness_sat": sharp_ok,
            "neg_no_triangle_sat": neg_ok,
            "neg_counterexample": neg_model,
            "unexpected_cex": cex,
        },
    )


def verify_weighted_kcenter_z3() -> VerificationCheck:
    """QF_NRA verification of Plesnik weighted 2-approx and naive-ordering failure control."""
    w_i, w_j, d_ij, d_io, d_jo, r = z3.Reals("w_i w_j d_ij d_io d_jo r")
    hyps = z3.And(
        w_i > 0,
        w_j > 0,
        w_j <= w_i,  # Plesnik heaviest-first ordering
        d_ij >= 0,
        d_io >= 0,
        d_jo >= 0,
        r >= 0,
        d_ij <= d_io + d_jo,  # Triangle inequality
        w_i * d_io <= r,
        w_j * d_jo <= r,
    )
    claim = w_j * d_ij <= 2 * r
    vac_ok, ent_status, cex = _z3_check_entailment(hyps, claim)

    # Sharpness witness: w_j * d_ij == 2 * r with r > 0
    s_sharp = z3.Solver()
    s_sharp.set("timeout", 10_000)
    s_sharp.add(hyps, r > 0, w_j * d_ij == 2 * r)
    sharp_ok = s_sharp.check() == z3.sat

    # Negative control: drop w_j <= w_i (as in naive unordered weighted greedy) -> fails 2-approx!
    hyps_no_order = z3.And(
        w_i > 0,
        w_j > 0,
        d_ij >= 0,
        d_io >= 0,
        d_jo >= 0,
        r > 0,
        d_ij <= d_io + d_jo,
        w_i * d_io <= r,
        w_j * d_jo <= r,
    )
    s_neg = z3.Solver()
    s_neg.set("timeout", 10_000)
    s_neg.add(hyps_no_order, w_j * d_ij > 2 * r)
    neg_res = s_neg.check()
    neg_ok = neg_res == z3.sat
    neg_model = {str(d): str(s_neg.model()[d]) for d in s_neg.model().decls()} if neg_ok else {}

    passed = vac_ok and (ent_status == "unsat") and sharp_ok and neg_ok
    return VerificationCheck(
        name="z3_weighted_kcenter_plesnik",
        passed=passed,
        assumptions_consistent=vac_ok,
        entailment_status=ent_status,
        details={
            "sharpness_sat": sharp_ok,
            "neg_unordered_breaks_2approx_sat": neg_ok,
            "neg_counterexample": neg_model,
            "unexpected_cex": cex,
        },
    )


def verify_submodular_diminishing_z3_and_sympy() -> VerificationCheck:
    """QF_NRA + SymPy proof of Q-Cover diminishing returns, negative-weight break, & finite-k."""
    w, k_u, p_a, p_b = z3.Reals("w k_u p_a p_b")
    hyps = z3.And(w >= 0, k_u >= 0, k_u <= 1, p_b >= 0, p_b <= p_a, p_a <= 1)
    # Marginal gain difference: delta(u|A) - delta(u|B) = w * k_u * (p_a - p_b) >= 0
    claim = w * p_a * k_u - w * p_b * k_u >= 0
    vac_ok, ent_status, cex = _z3_check_entailment(hyps, claim)

    # Negative control: negative weight breaks monotonicity (gain < 0)
    s_neg = z3.Solver()
    s_neg.set("timeout", 10_000)
    s_neg.add(k_u > 0, k_u <= 1, p_a > 0, p_a <= 1, w < 0, w * p_a * k_u < 0)
    neg_ok = s_neg.check() == z3.sat

    # SymPy exact algebraic factorization & finite-k ratios vs 1 - 1/e
    sw, sku, spa, spb = sp.symbols("w k_u p_a p_b", nonnegative=True, real=True)
    diff_sym = sp.factor(sw * spa * sku - sw * spb * sku)
    sympy_factored_ok = bool(diff_sym == sw * sku * (spa - spb))

    one_minus_inv_e = 1.0 - math.exp(-1.0)
    finite_k_ratios: dict[int, float] = {}
    all_above_e = True
    for k in (1, 2, 4, 8, 16, 32, 64):
        exact_rat = sp.Integer(1) - sp.Rational(k - 1, k) ** k
        val = float(sp.N(exact_rat, 30))
        finite_k_ratios[k] = val
        if val <= one_minus_inv_e:
            all_above_e = False

    passed = vac_ok and (ent_status == "unsat") and neg_ok and sympy_factored_ok and all_above_e
    return VerificationCheck(
        name="z3_sympy_submodular_qcover",
        passed=passed,
        assumptions_consistent=vac_ok,
        entailment_status=ent_status,
        details={
            "neg_weight_breaks_monotonicity_sat": neg_ok,
            "sympy_factored": str(diff_sym),
            "finite_k_ratios": finite_k_ratios,
            "one_minus_inv_e": one_minus_inv_e,
            "all_finite_k_gt_1_minus_inv_e": all_above_e,
            "unexpected_cex": cex,
        },
    )


def verify_polar_polytope_bridge_z3() -> VerificationCheck:
    """QF_NRA verification of the polar-polytope covering-radius bridge cos^2 >= 1/(U2 * R^2)."""
    x2, v2, p2, det, m_dot, u2, r2_num, r2_den = z3.Reals("x2 v2 p2 det m_dot u2 r2_num r2_den")
    # Atomic algebraic step matching Lean T4b (factored to stay cleanly within QF_NRA):
    # From Cauchy-Schwarz + cone combination: x2 * det^2 <= p2 * m_dot^2
    # Plus certificate bounds: p2 * r2_den <= r2_num * det^2 and 0 < v2 <= u2
    hyps = z3.And(
        x2 > 0,
        v2 > 0,
        u2 > 0,
        p2 > 0,
        det > 0,
        r2_num > 0,
        r2_den > 0,
        m_dot >= 0,
        v2 <= u2,
        x2 * det * det <= p2 * m_dot * m_dot,
        p2 * r2_den <= r2_num * det * det,
    )
    claim = x2 * v2 * r2_den <= u2 * r2_num * m_dot * m_dot
    vac_ok, ent_status, cex = _z3_check_entailment(hyps, claim)

    # Sharpness witness at S^3 cross-polytope (u2=1, r2_num=4, r2_den=1, det=1, p2=4, x2=4, m_dot=1)
    s_sharp = z3.Solver()
    s_sharp.set("timeout", 10_000)
    s_sharp.add(
        hyps,
        u2 == 1,
        v2 == 1,
        r2_num == 4,
        r2_den == 1,
        det == 1,
        p2 == 4,
        x2 == 4,
        m_dot == 1,
        x2 * v2 * r2_den == u2 * r2_num * m_dot * m_dot,
    )
    sharp_ok = s_sharp.check() == z3.sat

    # Negative control: drop polar radius bound -> covering bound fails (sat)
    hyps_no_rad = z3.And(
        x2 > 0,
        v2 > 0,
        u2 > 0,
        p2 > 0,
        det > 0,
        r2_num > 0,
        r2_den > 0,
        m_dot >= 0,
        v2 <= u2,
        x2 * det * det <= p2 * m_dot * m_dot,
    )
    s_neg = z3.Solver()
    s_neg.set("timeout", 10_000)
    s_neg.add(hyps_no_rad, x2 * v2 * r2_den > u2 * r2_num * m_dot * m_dot)
    neg_ok = s_neg.check() == z3.sat

    passed = vac_ok and (ent_status == "unsat") and sharp_ok and neg_ok
    return VerificationCheck(
        name="z3_polar_polytope_bridge",
        passed=passed,
        assumptions_consistent=vac_ok,
        entailment_status=ent_status,
        details={
            "s3_cross_polytope_sharpness_sat": sharp_ok,
            "neg_missing_polar_rad_sat": neg_ok,
            "unexpected_cex": cex,
        },
    )


def verify_volume_lower_bound_z3() -> VerificationCheck:
    """QF_LRA verification of spherical-cap volume lower bound: N * sigma < 1 -> hole > 0."""
    n_caps, sigma, union_vol = z3.Reals("n_caps sigma union_vol")
    hyps = z3.And(
        n_caps >= 1,
        sigma >= 0,
        union_vol >= 0,
        union_vol <= n_caps * sigma,  # Finite subadditivity
        n_caps * sigma < 1,  # Under-covered regime
    )
    claim = 1 - union_vol > 0  # Mandatory uncovered Voronoi-hole mass
    vac_ok, ent_status, cex = _z3_check_entailment(hyps, claim)

    # Negative control: when N * sigma >= 1, full coverage (union_vol == 1) is satisfiable
    s_neg = z3.Solver()
    s_neg.set("timeout", 10_000)
    s_neg.add(
        n_caps >= 1, sigma >= 0, union_vol <= n_caps * sigma, n_caps * sigma >= 1, union_vol == 1
    )
    neg_ok = s_neg.check() == z3.sat

    passed = vac_ok and (ent_status == "unsat") and neg_ok
    return VerificationCheck(
        name="z3_volume_covering_lower_bound",
        passed=passed,
        assumptions_consistent=vac_ok,
        entailment_status=ent_status,
        details={"neg_sufficient_volume_sat": neg_ok, "unexpected_cex": cex},
    )


def run_all_z3_sympy_checks() -> list[VerificationCheck]:
    """Execute all 5 deterministic Z3/SymPy verification checks."""
    return [
        verify_gonzalez_two_approx_z3(),
        verify_weighted_kcenter_z3(),
        verify_submodular_diminishing_z3_and_sympy(),
        verify_polar_polytope_bridge_z3(),
        verify_volume_lower_bound_z3(),
    ]
