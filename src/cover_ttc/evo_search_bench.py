"""Suite B: Evolutionary / Combinatorial Search Pool Diversity + PACE Selective Verification.

Implements:
1. Standalone PACE anytime-valid selective verifier (`PaceSelectiveVerifier`, Kuang & Xia
   arXiv:2611.37108): exact bipartite star-cone Euclidean projection + predictable P_32 FTRL
   supermartingale wealth E_{C,t} = prod_{s<=t} (1 + lambda_{C,s} z_{C,s}) with Ville's
   inequality stopping floor E >= 1 / alpha.
2. Multi-modal combinatorial/evolutionary search benchmark (`run_evo_search_benchmark`):
   deceptive high-proxy trap mode + multiple distinct functional solution basins + low-proxy
   syntax-broken/trash mutation outliers, comparing Q-Cover (Support-Gated FP, Lazy CELF,
   Weighted k-Center, Certified S^3 Template) vs Tournament/Top-PRM, Uniform Random, and
   Unweighted Gonzalez (negative control), with paired cluster bootstrap CIs (`n_boot = 5,000`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cover_ttc.algorithms import (
    DEFAULT_SPHERICAL_CERT_ROOT,
    calibrate_kernel_bandwidth_dev,
    calibrate_support_threshold_dev,
    celf_qcover,
    certified_template_steering,
    iid_bon,
    normalize_rows,
    pure_gonzalez,
    support_gated_fp,
    top_prm,
    weighted_k_center,
)
from cover_ttc.blindspot_audit import BootstrapCI, paired_cluster_bootstrap

_EPS: float = 1e-12
_FTRL_DEGREE: int = 32
_FTRL_MAX_BET: float = 0.5
_ALT_SIGNS: np.ndarray = np.array(
    [1.0 if (k % 2 == 0) else -1.0 for k in range(_FTRL_DEGREE)],
    dtype=np.float64,
)


def project_bipartite_star_cone(
    mu: np.ndarray,
    hi_indices: Sequence[int],
    lo_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean projection onto C = {theta : theta_i >= theta_j, i in hi, j in lo}.

    Returns `(proj, residual)` with `residual = mu - proj`, `sum(residual) == 0`,
    and `<residual, theta> <= 0` for every theta in C.
    """
    proj = np.array(mu, dtype=np.float64, copy=True)
    if len(hi_indices) == 0 or len(lo_indices) == 0:
        return proj, np.zeros_like(proj)

    if len(lo_indices) == 1:
        j_idx = lo_indices[0]
        lo_val = float(proj[j_idx])
        violators = sorted(float(proj[i]) for i in hi_indices if float(proj[i]) < lo_val - _EPS)
        if not violators:
            return proj, np.zeros_like(proj)
        s = lo_val
        cnt = 1
        tau = lo_val
        for v in violators:
            if v < tau:
                s += v
                cnt += 1
                tau = s / cnt
            else:
                break
        res = np.zeros_like(proj)
        for i in hi_indices:
            vi = float(proj[i])
            if vi < tau:
                proj[i] = tau
                res[i] = vi - tau
        proj[j_idx] = tau
        res[j_idx] = lo_val - tau
        return proj, res

    if len(hi_indices) == 1:
        i_idx = hi_indices[0]
        hi_val = float(proj[i_idx])
        violators = sorted(
            (float(proj[j]) for j in lo_indices if float(proj[j]) > hi_val + _EPS),
            reverse=True,
        )
        if not violators:
            return proj, np.zeros_like(proj)
        s = hi_val
        cnt = 1
        tau = hi_val
        for v in violators:
            if v > tau:
                s += v
                cnt += 1
                tau = s / cnt
            else:
                break
        res = np.zeros_like(proj)
        for j in lo_indices:
            vj = float(proj[j])
            if vj > tau:
                proj[j] = tau
                res[j] = vj - tau
        proj[i_idx] = tau
        res[i_idx] = hi_val - tau
        return proj, res

    # General bipartite cone via exact piecewise-linear KKT balance function h(tau) = 0
    hi_vals = proj[list(hi_indices)]
    lo_vals = proj[list(lo_indices)]
    if float(np.min(hi_vals)) >= float(np.max(lo_vals)) - _EPS:
        return proj, np.zeros_like(proj)
    pts = np.sort(np.concatenate((hi_vals, lo_vals)))
    tau = float(pts[-1])
    prev_t = float(pts[0])
    prev_h = float(
        np.sum(np.maximum(0.0, prev_t - hi_vals)) - np.sum(np.maximum(0.0, lo_vals - prev_t))
    )
    if abs(prev_h) <= _EPS:
        tau = prev_t
    else:
        for raw_t in pts[1:]:
            cur_t = float(raw_t)
            if cur_t <= prev_t + 1e-15:
                continue
            cur_h = float(
                np.sum(np.maximum(0.0, cur_t - hi_vals)) - np.sum(np.maximum(0.0, lo_vals - cur_t))
            )
            if cur_h >= -_EPS:
                denom = cur_h - prev_h
                frac = 1.0 if denom <= 1e-15 else max(0.0, min(1.0, -prev_h / denom))
                tau = prev_t + frac * (cur_t - prev_t)
                break
            prev_t = cur_t
            prev_h = cur_h
    for i in hi_indices:
        if proj[i] < tau:
            proj[i] = tau
    for j in lo_indices:
        if proj[j] > tau:
            proj[j] = tau
    return proj, mu - proj


def _ftrl_p32_bet(moment_sums: np.ndarray) -> float:
    """Predictable P_32 FTRL betting fraction in [0, 0.5] maximizing regularized log wealth."""

    # Derivative of sum_s log(1 + lam * z_s) - 0.5 * lam^2 via degree-32 Taylor moments:
    # g'(lam) = sum_{k=0}^{31} (-1)^k * M_{k+1} * lam^k - lam
    def grad(lam: float) -> float:
        pows = np.power(lam, np.arange(_FTRL_DEGREE, dtype=np.float64))
        return float(np.dot(_ALT_SIGNS * moment_sums, pows) - lam)

    g0 = grad(0.0)
    if g0 <= 0.0:
        return 0.0
    g_hi = grad(_FTRL_MAX_BET)
    if g_hi >= 0.0:
        return _FTRL_MAX_BET
    lo, hi = 0.0, _FTRL_MAX_BET
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if grad(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True, slots=True)
class PaceOutcome:
    """Anytime-valid selective top-1 identification outcome via PACE."""

    certified_winner: int
    stopped_early: bool
    tasks_evaluated: int
    total_candidate_evals: int
    full_eval_cost: int
    verifier_savings_frac: float
    min_active_log_wealth: float
    alpha: float


def pace_selective_top1(
    task_score_matrix: np.ndarray,
    *,
    alpha: float = 0.05,
    min_tasks: int = 4,
) -> PaceOutcome:
    """PACE anytime-valid selective top-1 verifier over K selected evolutionary candidates.

    `task_score_matrix` has shape `(T_tasks, K_candidates)` with entries in `[0, 1]`.
    Maintains K - 1 rival hypothesis accounts `H_j: theta_j >= theta_{best_hat}` (or pairwise
    star cones for each candidate being optimal), selectively querying ONLY candidates whose
    eliminating cone has nonzero support on each task `t`, and stopping as soon as all
    non-winning hypotheses cross Ville's threshold `log_wealth >= log((K - 1) / alpha)`.
    """
    scores = np.clip(np.asarray(task_score_matrix, dtype=np.float64), 0.0, 1.0)
    if scores.ndim != 2 or scores.shape[0] < 1 or scores.shape[1] < 1:
        msg = f"task_score_matrix must be non-empty 2D (T, K), got {scores.shape}"
        raise ValueError(msg)
    n_tasks, k_cands = scores.shape
    full_cost = n_tasks * k_cands
    if k_cands == 1:
        return PaceOutcome(
            certified_winner=0,
            stopped_early=True,
            tasks_evaluated=1,
            total_candidate_evals=1,
            full_eval_cost=full_cost,
            verifier_savings_frac=1.0 - (1.0 / max(1, full_cost)),
            min_active_log_wealth=float("inf"),
            alpha=alpha,
        )

    # Track pairwise elimination accounts H_{i beats j} (refuting theta_j >= theta_i)
    # Candidate j is eliminated once any competitor i achieves log_wealth(j -> i) >= log_thresh
    log_thresh = math.log(float(k_cands - 1) / alpha)
    active = np.ones(k_cands, dtype=bool)
    sum_scores = np.zeros(k_cands, dtype=np.float64)
    counts = np.zeros(k_cands, dtype=np.int64)

    # Pairwise FTRL state: moments[i, j] tracks payoffs against H_{theta_j >= theta_i}
    moments = np.zeros((k_cands, k_cands, _FTRL_DEGREE), dtype=np.float64)
    log_wealth = np.zeros((k_cands, k_cands), dtype=np.float64)

    total_evals = 0
    tasks_used = 0
    stopped = False

    for t in range(n_tasks):
        act_idx = np.flatnonzero(active)
        if act_idx.size <= 1 and tasks_used >= min_tasks:
            stopped = True
            break
        tasks_used += 1
        # Selectively evaluate ONLY active candidates on task t!
        x_t = scores[t, act_idx]
        total_evals += int(act_idx.size)

        # Before updating running means, compute predictable cone-projection residuals & bets
        if tasks_used > 1:
            means = np.where(counts > 0, sum_scores / np.maximum(counts, 1), 0.5)
            # Current leader among active candidates
            leader = int(act_idx[int(np.argmax(means[act_idx]))])
            for j in act_idx:
                jj = int(j)
                if jj == leader:
                    continue
                # Star cone H_jj: theta_jj >= theta_leader
                _, res = project_bipartite_star_cone(means, [jj], [leader])
                l1_norm = float(np.sum(np.abs(res)))
                if l1_norm > _EPS:
                    # Payoff z in [-1, 1], E[z | H_jj] <= 0
                    z_val = float(
                        2.0 * (res[leader] * scores[t, leader] + res[jj] * scores[t, jj]) / l1_norm
                    )
                    z_val = max(-1.0, min(1.0, z_val))
                    lam = _ftrl_p32_bet(moments[leader, jj])
                    step_inc = math.log1p(max(-0.999999, lam * z_val))
                    log_wealth[leader, jj] = min(700.0, log_wealth[leader, jj] + step_inc)
                    # Update Taylor moment sums M_p = sum z^p for p = 1..32
                    moments[leader, jj] += np.power(
                        z_val, np.arange(1, _FTRL_DEGREE + 1, dtype=np.float64)
                    )

        # Update running statistics
        sum_scores[act_idx] += x_t
        counts[act_idx] += 1

        # Eliminate dominated candidates crossing Ville's threshold (after min_tasks warmup)
        if tasks_used >= min_tasks:
            means = np.where(counts > 0, sum_scores / np.maximum(counts, 1), 0.0)
            leader = int(act_idx[int(np.argmax(means[act_idx]))])
            for j in act_idx:
                jj = int(j)
                if jj != leader and log_wealth[leader, jj] >= log_thresh:
                    active[jj] = False
            if int(np.sum(active)) <= 1:
                stopped = True
                break

    means = np.where(counts > 0, sum_scores / np.maximum(counts, 1), -1.0)
    act_final = np.flatnonzero(active)
    winner = (
        int(act_final[int(np.argmax(means[act_final]))])
        if act_final.size > 0
        else int(np.argmax(means))
    )
    other_w = [float(log_wealth[winner, j]) for j in range(k_cands) if j != winner]
    min_lw = min(other_w) if other_w else 0.0
    return PaceOutcome(
        certified_winner=winner,
        stopped_early=stopped,
        tasks_evaluated=tasks_used,
        total_candidate_evals=total_evals,
        full_eval_cost=full_cost,
        verifier_savings_frac=1.0 - float(total_evals) / float(max(1, full_cost)),
        min_active_log_wealth=min_lw,
        alpha=alpha,
    )


@dataclass(frozen=True, slots=True)
class EvoTrialData:
    """Single evolutionary candidate pool instance with multi-modal basins and trash outliers."""

    embeddings: np.ndarray
    proxy_scores: np.ndarray
    is_solution: np.ndarray
    basin_ids: np.ndarray  # -1 for non-solution, 0..B-1 for distinct solution basins
    is_trash: np.ndarray
    task_matrix: np.ndarray  # (T_tasks, M_candidates) true verifier pass/fail scores in [0, 1]


def generate_evo_trial(
    rng: np.random.Generator,
    *,
    pool_size: int = 128,
    dim: int = 16,
    n_solution_basins: int = 4,
    n_tasks: int = 80,
    trap_frac: float = 0.55,
    trash_frac: float = 0.12,
    isotropic_null: bool = False,
) -> EvoTrialData:
    """Generate a single evolutionary search candidate pool (or isotropic negative control)."""
    if isotropic_null:
        # Mandatory isotropic uniform-sphere negative control (symmetry collapses diversity gain)
        embs = normalize_rows(rng.normal(size=(pool_size, dim)))
        proxy = rng.uniform(0.35, 0.85, size=pool_size)
        is_sol = rng.random(pool_size) < 0.15
        basin_ids = np.where(is_sol, rng.integers(0, n_solution_basins, size=pool_size), -1)
        is_trash = np.zeros(pool_size, dtype=bool)
        task_p = np.where(is_sol, 0.78, 0.32)
        task_mat = (rng.random((n_tasks, pool_size)) < task_p[None, :]).astype(np.float64)
        return EvoTrialData(embs, proxy, is_sol, basin_ids, is_trash, task_mat)

    n_trap = round(pool_size * trap_frac)
    n_trash = round(pool_size * trash_frac)
    n_sol_total = max(n_solution_basins * 2, pool_size - n_trap - n_trash)
    # Rebalance exact pool_size
    n_trap = pool_size - n_trash - n_sol_total

    # Construct orthogonal/separated trap center + B distinct functional solution basins
    basis_raw = rng.normal(size=(n_solution_basins + 1, dim))
    q_orth, _ = np.linalg.qr(basis_raw.T)
    trap_center = q_orth[:, 0]
    sol_centers = [q_orth[:, 1 + b] for b in range(n_solution_basins)]

    embs = np.empty((pool_size, dim), dtype=np.float64)
    proxy = np.empty(pool_size, dtype=np.float64)
    is_sol = np.zeros(pool_size, dtype=bool)
    basin_ids = np.full(pool_size, -1, dtype=np.int64)
    is_trash = np.zeros(pool_size, dtype=bool)

    idx = 0
    # 1. Dominant deceptive wrong-mode trap (high proxy score, fails true verifier!)
    for _ in range(n_trap):
        embs[idx] = trap_center + 0.14 * rng.normal(size=dim)
        proxy[idx] = float(np.clip(rng.normal(0.84, 0.05), 0.65, 0.99))
        idx += 1

    # 2. Distinct genuine solution basins (moderate calibrated proxy score >= tau)
    for j in range(n_sol_total):
        b = j % n_solution_basins
        embs[idx] = sol_centers[b] + 0.16 * rng.normal(size=dim)
        proxy[idx] = float(np.clip(rng.normal(0.58, 0.06), 0.40, 0.76))
        is_sol[idx] = True
        basin_ids[idx] = b
        idx += 1

    # 3. Far-flung low-proxy syntax-broken/hallucination trash mutations (q ≈ 0)
    for _ in range(n_trash):
        # Place far in antipodal/orthogonal directions to bait unweighted farthest-point!
        raw_dir = -trap_center + 1.5 * rng.normal(size=dim)
        embs[idx] = raw_dir
        proxy[idx] = float(np.clip(rng.uniform(0.0, 0.08), 0.0, 0.10))
        is_trash[idx] = True
        idx += 1

    embs = normalize_rows(embs)
    # Deterministic shuffle of rows so algorithms cannot exploit row ordering
    perm = rng.permutation(pool_size)
    embs = embs[perm]
    proxy = proxy[perm]
    is_sol = is_sol[perm]
    basin_ids = basin_ids[perm]
    is_trash = is_trash[perm]

    # True multi-task verifier matrix (common task difficulty effects + graded basin quality)
    # Distinct functional solution basins have graded true verifier pass rates (best basin = 0.94)
    # while deceptive trap candidates score 0.30 and trash mutations score 0.02.
    task_diff = rng.normal(0.0, 0.18, size=n_tasks)
    basin_skills = np.linspace(0.94, 0.58, num=max(1, n_solution_basins))
    base_skill = np.where(is_trash, 0.02, 0.30)
    for b in range(n_solution_basins):
        base_skill = np.where(basin_ids == b, float(basin_skills[b]), base_skill)
    probs = np.clip(base_skill[None, :] + 0.12 * task_diff[:, None], 0.0, 1.0)
    task_mat = (rng.random((n_tasks, pool_size)) < probs).astype(np.float64)

    return EvoTrialData(embs, proxy, is_sol, basin_ids, is_trash, task_mat)


@dataclass(frozen=True, slots=True)
class EvoMethodSummary:
    """Aggregated sealed-holdout Suite B metrics for one selection method."""

    method: str
    hit_any_solution_rate: float
    mean_unique_basins_found: float
    mean_solutions_per_k: float
    mean_trash_picks: float
    trash_waste_rate: float
    pace_verifier_savings_frac: float
    pace_top1_solution_rate: float
    boot_hit_rate: BootstrapCI
    boot_unique_basins: BootstrapCI


def run_evo_search_benchmark(
    *,
    n_dev_trials: int = 40,
    n_holdout_trials: int = 200,
    pool_size: int = 128,
    budget_k: int = 8,
    dim: int = 16,
    n_solution_basins: int = 4,
    n_tasks: int = 80,
    n_boot: int = 5000,
    seed: int = 20261215,
    isotropic_null: bool = False,
    cert_root: Path = DEFAULT_SPHERICAL_CERT_ROOT,
) -> dict[str, Any]:
    """Run sealed-holdout Suite B evolutionary pool selection + PACE verification benchmark."""
    rng_dev = np.random.default_rng(seed)
    dev_trials = [
        generate_evo_trial(
            rng_dev,
            pool_size=pool_size,
            dim=dim,
            n_solution_basins=n_solution_basins,
            n_tasks=n_tasks,
            isotropic_null=isotropic_null,
        )
        for _ in range(n_dev_trials)
    ]

    # Calibrate tau and sigma STRICTLY on dev trials (H3 / H5)
    dev_q = np.concatenate([t.proxy_scores for t in dev_trials])
    dev_y = np.concatenate([t.is_solution for t in dev_trials])
    dev_e = np.vstack([t.embeddings for t in dev_trials[:10]])
    tau_cal = calibrate_support_threshold_dev(dev_q, dev_y, target_recall=0.95)
    sigma_cal = calibrate_kernel_bandwidth_dev(dev_e, percentile=25.0, seed=seed)

    # Independent sealed holdout trials
    rng_hold = np.random.default_rng(seed + 999_999)
    hold_trials = [
        generate_evo_trial(
            rng_hold,
            pool_size=pool_size,
            dim=dim,
            n_solution_basins=n_solution_basins,
            n_tasks=n_tasks,
            isotropic_null=isotropic_null,
        )
        for _ in range(n_holdout_trials)
    ]

    method_names = (
        "q_cover_support_fp",
        "q_cover_celf",
        "q_cover_weighted_kcenter",
        "q_cover_template_s3",
        "top_prm",
        "iid_bon",
        "pure_gonzalez",
    )
    hits: dict[str, np.ndarray] = {
        m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names
    }
    basins: dict[str, np.ndarray] = {
        m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names
    }
    sol_cnts: dict[str, np.ndarray] = {
        m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names
    }
    trash_cnts: dict[str, np.ndarray] = {
        m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names
    }
    pace_sav: dict[str, np.ndarray] = {
        m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names
    }
    pace_win_sol: dict[str, np.ndarray] = {
        m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names
    }

    for t_idx, trial in enumerate(hold_trials):
        sels = {
            "q_cover_support_fp": support_gated_fp(
                trial.embeddings, trial.proxy_scores, budget_k, tau=tau_cal
            ).indices,
            "q_cover_celf": celf_qcover(
                trial.embeddings, trial.proxy_scores, budget_k, sigma=sigma_cal, tau=tau_cal
            ).indices,
            "q_cover_weighted_kcenter": weighted_k_center(
                trial.embeddings, trial.proxy_scores, budget_k, tau=tau_cal
            ).indices,
            "q_cover_template_s3": certified_template_steering(
                trial.embeddings,
                trial.proxy_scores,
                budget_k,
                tau=tau_cal,
                ambient_dim=4,
                cert_root=cert_root,
            ).indices,
            "top_prm": top_prm(trial.embeddings, trial.proxy_scores, budget_k, tau=tau_cal).indices,
            "iid_bon": iid_bon(
                trial.embeddings,
                trial.proxy_scores,
                budget_k,
                tau=tau_cal,
                seed=seed + 5000 + t_idx,
            ).indices,
            "pure_gonzalez": pure_gonzalez(
                trial.embeddings, trial.proxy_scores, budget_k, tau=tau_cal
            ).indices,
        }
        for name, sel in sels.items():
            sel_arr = np.asarray(sel, dtype=np.int64)
            sol_mask = trial.is_solution[sel_arr]
            hits[name][t_idx] = 1.0 if np.any(sol_mask) else 0.0
            sol_cnts[name][t_idx] = float(np.sum(sol_mask))
            found_b = set(int(b) for b in trial.basin_ids[sel_arr] if b >= 0)
            basins[name][t_idx] = float(len(found_b))
            trash_cnts[name][t_idx] = float(np.sum(trial.is_trash[sel_arr]))

            # Pair with PACE selective verification over the k selected candidates
            pace_res = pace_selective_top1(trial.task_matrix[:, sel_arr], alpha=0.05)
            pace_sav[name][t_idx] = pace_res.verifier_savings_frac
            pace_win_sol[name][t_idx] = (
                1.0 if trial.is_solution[sel_arr[pace_res.certified_winner]] else 0.0
            )

    cluster_ids = np.arange(n_holdout_trials)
    summaries: list[EvoMethodSummary] = []
    for name in method_names:
        is_base = name == "iid_bon"
        boot_hit = paired_cluster_bootstrap(
            hits[name],
            cluster_ids,
            baseline_values=None if is_base else hits["iid_bon"],
            stat_fn="mean",
            n_boot=n_boot,
            seed=seed + 31,
            alternative="greater",
        )
        boot_bas = paired_cluster_bootstrap(
            basins[name],
            cluster_ids,
            baseline_values=None if is_base else basins["iid_bon"],
            stat_fn="mean",
            n_boot=n_boot,
            seed=seed + 32,
            alternative="greater",
        )
        mean_trash = float(np.mean(trash_cnts[name]))
        summaries.append(
            EvoMethodSummary(
                method=name,
                hit_any_solution_rate=float(np.mean(hits[name])),
                mean_unique_basins_found=float(np.mean(basins[name])),
                mean_solutions_per_k=float(np.mean(sol_cnts[name])),
                mean_trash_picks=mean_trash,
                trash_waste_rate=mean_trash / float(budget_k),
                pace_verifier_savings_frac=float(np.mean(pace_sav[name])),
                pace_top1_solution_rate=float(np.mean(pace_win_sol[name])),
                boot_hit_rate=boot_hit,
                boot_unique_basins=boot_bas,
            )
        )

    return {
        "isotropic_null": isotropic_null,
        "n_dev_trials": n_dev_trials,
        "n_holdout_trials": n_holdout_trials,
        "pool_size": pool_size,
        "budget_k": budget_k,
        "dev_calibrated_tau": tau_cal,
        "dev_calibrated_sigma": sigma_cal,
        "n_boot": n_boot,
        "methods": summaries,
    }
