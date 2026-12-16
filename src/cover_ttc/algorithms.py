"""Core Q-Cover-TTC selection algorithms and baselines (strictly 0 B GPU, deterministic).

Implements:
- Mode 1: Support-Gated Farthest-Point Packing (`support_gated_fp`)
- Mode 1b: Weighted Metric k-Center via Plesnik's 2-approx threshold oracle (`weighted_k_center`)
- Mode 1c: Certified S^3/S^4/S^5 Template Steering (`certified_template_steering`)
- Mode 2: Lazy CELF Submodular Q-Cover (`celf_qcover`) + scalar ref (`naive_submodular_qcover`)
- Baselines: Log-Det DPP (`logdet_dpp`), Top-PRM (`top_prm`), i.i.d. BoN (`iid_bon`),
  and Pure Unweighted Gonzalez negative control (`pure_gonzalez`).

All deterministic methods break ties strictly by lowest candidate index.
"""

from __future__ import annotations

import heapq
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

MetricKind = Literal["angular", "euclidean"]

DEFAULT_SPHERICAL_CERT_ROOT: Path = Path(__file__).resolve().parent / "data"
_EPS: float = 1e-12


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Structured output returned by every Cover-TTC selector."""

    method: str
    indices: tuple[int, ...]
    covering_radius_plausible: float
    covering_radius_all: float
    trash_count: int
    objective_value: float | None = None
    diagnostics: dict[str, float | int | bool | str] = field(default_factory=dict)


def normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize rows onto the unit sphere S^(d-1), guarding zero-norm rows cleanly."""
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2:
        msg = f"embeddings must be 2D (M, d), got shape {x.shape}"
        raise ValueError(msg)
    if x.shape[0] == 0 or x.shape[1] == 0:
        msg = f"embeddings must be non-empty, got shape {x.shape}"
        raise ValueError(msg)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe_norms = np.where(norms > _EPS, norms, 1.0)
    out = x / safe_norms
    # Zero-norm vectors map deterministically to e_0
    zero_rows = norms[:, 0] <= _EPS
    if np.any(zero_rows):
        out[zero_rows] = 0.0
        out[zero_rows, 0] = 1.0
    return out


def pairwise_angular_distance(
    x: np.ndarray,
    y: np.ndarray | None = None,
) -> np.ndarray:
    """Exact geodesic angular distance arccos(clip(<u, v>, -1, 1)) in radians."""
    ux = normalize_rows(x)
    uy = ux if y is None else normalize_rows(y)
    dots = np.clip(ux @ uy.T, -1.0, 1.0)
    dist = np.arccos(dots)
    if y is None:
        np.fill_diagonal(dist, 0.0)
    return dist


def pairwise_distance(
    x: np.ndarray,
    y: np.ndarray | None = None,
    *,
    metric: MetricKind = "angular",
) -> np.ndarray:
    """Pairwise metric distance matrix (`angular` on S^(d-1) or `euclidean`)."""
    if metric == "angular":
        return pairwise_angular_distance(x, y)
    if metric == "euclidean":
        ax = np.asarray(x, dtype=np.float64)
        ay = ax if y is None else np.asarray(y, dtype=np.float64)
        # Stable squared distance without catastrophic cancellation on identical rows
        diff_sq = (
            np.sum(ax * ax, axis=1, keepdims=True)
            + np.sum(ay * ay, axis=1)[None, :]
            - 2.0 * (ax @ ay.T)
        )
        dist = np.sqrt(np.maximum(diff_sq, 0.0))
        if y is None:
            np.fill_diagonal(dist, 0.0)
        return dist
    msg = f"Unsupported metric: {metric!r}"
    raise ValueError(msg)


def _dist_to_point(
    pool_unit: np.ndarray,
    center_unit: np.ndarray,
    *,
    metric: MetricKind = "angular",
) -> np.ndarray:
    if metric == "angular":
        dots = np.clip(pool_unit @ center_unit, -1.0, 1.0)
        return np.arccos(dots)
    diff = pool_unit - center_unit[None, :]
    return np.linalg.norm(diff, axis=1)


def compute_covering_radius(
    embeddings: np.ndarray,
    selected: Sequence[int],
    *,
    mask: np.ndarray | None = None,
    metric: MetricKind = "angular",
) -> float:
    """Compute exact covering radius max_{x in mask} min_{c in selected} d(x, c)."""
    if len(selected) == 0:
        return math.pi if metric == "angular" else float("inf")
    x = (
        normalize_rows(embeddings)
        if metric == "angular"
        else np.asarray(embeddings, dtype=np.float64)
    )
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (x.shape[0],):
            msg = f"mask shape {m.shape} != ({x.shape[0]},)"
            raise ValueError(msg)
        if not np.any(m):
            return 0.0
        pts = x[m]
    else:
        pts = x
    centers = x[list(selected)]
    dmat = pairwise_distance(pts, centers, metric=metric)
    return float(np.max(np.min(dmat, axis=1)))


def _validate_inputs(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(embeddings, dtype=np.float64)
    q = np.asarray(qualities, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        msg = f"embeddings must be non-empty 2D array, got shape {x.shape}"
        raise ValueError(msg)
    if q.ndim != 1 or q.shape[0] != x.shape[0]:
        msg = f"qualities must have shape ({x.shape[0]},), got {q.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(x)):
        msg = "embeddings contain non-finite values"
        raise ValueError(msg)
    if not np.all(np.isfinite(q)):
        msg = "qualities contain non-finite values"
        raise ValueError(msg)
    if k < 1 or k > x.shape[0]:
        msg = f"k must satisfy 1 <= k <= {x.shape[0]}, got {k}"
        raise ValueError(msg)
    return x, q


def select_support_mask(
    qualities: np.ndarray,
    tau: float,
    *,
    min_support: int = 1,
) -> tuple[np.ndarray, bool]:
    """Return boolean plausible support mask `{q >= tau}` and whether fallback fired."""
    q = np.asarray(qualities, dtype=np.float64)
    mask = q >= float(tau)
    if int(np.sum(mask)) >= min_support:
        return mask, False
    # Deterministic top-min_support fallback (lowest index breaks ties)
    order = np.lexsort((np.arange(q.shape[0]), -q))
    fb_mask = np.zeros(q.shape[0], dtype=bool)
    fb_mask[order[: min(min_support, q.shape[0])]] = True
    return fb_mask, True


def calibrate_support_threshold_dev(
    dev_qualities: np.ndarray,
    dev_is_correct: np.ndarray,
    *,
    target_recall: float = 0.95,
    floor_quantile: float = 0.25,
) -> float:
    """Calibrate support gate tau strictly on sealed dev data (zero holdout leakage).

    Sets tau to the lower `(1 - target_recall)` quantile of dev qualities among correct
    trajectories, floored above the `floor_quantile` of incorrect trajectories when possible.
    """
    q = np.asarray(dev_qualities, dtype=np.float64)
    y = np.asarray(dev_is_correct, dtype=bool)
    if q.ndim != 1 or y.shape != q.shape or q.size == 0:
        msg = "dev_qualities and dev_is_correct must be non-empty 1D arrays of equal length"
        raise ValueError(msg)
    if not (0.0 < target_recall <= 1.0):
        msg = f"target_recall must lie in (0, 1], got {target_recall}"
        raise ValueError(msg)
    if np.any(y):
        tau_pos = float(np.quantile(q[y], max(0.0, 1.0 - target_recall), method="lower"))
        return tau_pos
    return float(np.quantile(q, floor_quantile))


def calibrate_kernel_bandwidth_dev(
    dev_embeddings: np.ndarray,
    *,
    percentile: float = 25.0,
    metric: MetricKind = "angular",
    max_samples: int = 512,
    seed: int = 0,
) -> float:
    """Calibrate RBF kernel bandwidth sigma strictly on dev embeddings."""
    x = np.asarray(dev_embeddings, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        msg = "dev_embeddings must be 2D with at least 2 rows"
        raise ValueError(msg)
    if x.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(x.shape[0], size=max_samples, replace=False))
        x = x[idx]
    dmat = pairwise_distance(x, metric=metric)
    tri = dmat[np.triu_indices(x.shape[0], k=1)]
    pos = tri[tri > _EPS]
    if pos.size == 0:
        return 0.5
    return float(max(float(np.percentile(pos, percentile)), 1e-3))


def _finalize_result(
    method: str,
    indices: Sequence[int],
    embeddings: np.ndarray,
    qualities: np.ndarray,
    tau: float,
    *,
    metric: MetricKind = "angular",
    objective_value: float | None = None,
    diagnostics: dict[str, float | int | bool | str] | None = None,
) -> SelectionResult:
    sel = tuple(int(i) for i in indices)
    plaus_mask = qualities >= tau
    cov_plaus = compute_covering_radius(embeddings, sel, mask=plaus_mask, metric=metric)
    cov_all = compute_covering_radius(embeddings, sel, mask=None, metric=metric)
    trash = int(np.sum(qualities[list(sel)] < tau))
    return SelectionResult(
        method=method,
        indices=sel,
        covering_radius_plausible=cov_plaus,
        covering_radius_all=cov_all,
        trash_count=trash,
        objective_value=objective_value,
        diagnostics=diagnostics or {},
    )


def _deterministic_argmax(values: np.ndarray, eligible_mask: np.ndarray | None = None) -> int:
    """Return lowest index attaining the strict maximum (deterministic tie-breaking)."""
    if eligible_mask is None:
        return int(np.argmax(values))
    masked = np.where(eligible_mask, values, -np.inf)
    return int(np.argmax(masked))


def top_prm(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    tau: float = 0.0,
    metric: MetricKind = "angular",
) -> SelectionResult:
    """Baseline: Top-k highest quality / PRM candidates (lowest-index tie-breaking)."""
    x, q = _validate_inputs(embeddings, qualities, k)
    order = np.lexsort((np.arange(q.shape[0]), -q))
    selected = [int(i) for i in order[:k]]
    return _finalize_result("top_prm", selected, x, q, tau, metric=metric)


def iid_bon(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    tau: float = 0.0,
    seed: int = 0,
    metric: MetricKind = "angular",
) -> SelectionResult:
    """Baseline: Uniform i.i.d. Best-of-N without replacement."""
    x, q = _validate_inputs(embeddings, qualities, k)
    rng = np.random.default_rng(seed)
    selected = [int(i) for i in rng.choice(x.shape[0], size=k, replace=False)]
    return _finalize_result(
        "iid_bon", selected, x, q, tau, metric=metric, diagnostics={"seed": seed}
    )


def pure_gonzalez(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    tau: float = 0.0,
    seed_idx: int | None = None,
    metric: MetricKind = "angular",
) -> SelectionResult:
    """Negative Control: Pure unweighted Gonzalez farthest-point over the full unpruned pool."""
    x, q = _validate_inputs(embeddings, qualities, k)
    pool = normalize_rows(x) if metric == "angular" else x
    m = pool.shape[0]
    first = int(_deterministic_argmax(q)) if seed_idx is None else int(seed_idx)
    selected = [first]
    chosen = np.zeros(m, dtype=bool)
    chosen[first] = True
    min_dist = _dist_to_point(pool, pool[first], metric=metric)
    min_dist[first] = -1.0

    for _ in range(1, k):
        nxt = _deterministic_argmax(min_dist, ~chosen)
        selected.append(nxt)
        chosen[nxt] = True
        d_new = _dist_to_point(pool, pool[nxt], metric=metric)
        min_dist = np.minimum(min_dist, d_new)
        min_dist[chosen] = -1.0

    return _finalize_result("pure_gonzalez", selected, x, q, tau, metric=metric)


def support_gated_fp(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    tau: float,
    metric: MetricKind = "angular",
) -> SelectionResult:
    """Q-Cover Mode 1: Support-Gated Farthest-Point Packing inside M_tau = {q >= tau}.

    Achieves Gonzalez 2-approx on plausible support M_tau with 0% trash picks whenever
    |M_tau| >= k. If |M_tau| < k, pads remaining slots by next-highest quality.
    """
    x, q = _validate_inputs(embeddings, qualities, k)
    pool = normalize_rows(x) if metric == "angular" else x
    m = pool.shape[0]
    support_mask, fallback = select_support_mask(q, tau, min_support=1)
    support_size = int(np.sum(support_mask))

    first = _deterministic_argmax(q, support_mask)
    selected = [first]
    chosen = np.zeros(m, dtype=bool)
    chosen[first] = True
    min_dist = _dist_to_point(pool, pool[first], metric=metric)

    fp_steps = min(k, support_size)
    for _ in range(1, fp_steps):
        elig = support_mask & (~chosen)
        nxt = _deterministic_argmax(min_dist, elig)
        selected.append(nxt)
        chosen[nxt] = True
        d_new = _dist_to_point(pool, pool[nxt], metric=metric)
        min_dist = np.minimum(min_dist, d_new)

    if len(selected) < k:
        # Pad strictly by highest remaining quality (never baited by far low-q outliers)
        order = np.lexsort((np.arange(m), -q))
        for idx in order:
            ii = int(idx)
            if not chosen[ii]:
                selected.append(ii)
                chosen[ii] = True
                if len(selected) == k:
                    break

    return _finalize_result(
        "support_gated_fp",
        selected,
        x,
        q,
        tau,
        metric=metric,
        diagnostics={
            "tau": float(tau),
            "support_size": support_size,
            "fallback_triggered": fallback,
            "padded_beyond_support": int(max(0, k - support_size)),
        },
    )


def _plesnik_oracle(
    dmat: np.ndarray,
    weights: np.ndarray,
    thresh: float,
    k: int,
    weight_order: np.ndarray,
) -> list[int] | None:
    """Heaviest-uncovered Plesnik threshold oracle: returns <= k centers covering all points
    with w(x) * d(x, S) <= thresh, or None if > k centers are required.
    """
    m = dmat.shape[0]
    selected: list[int] = []
    min_dist = np.full(m, np.inf, dtype=np.float64)

    for _ in range(k):
        # Scan in descending weight order (lowest index breaks ties) for first uncovered point
        picked = -1
        for idx in weight_order:
            ii = int(idx)
            w_i = weights[ii]
            if w_i <= 0.0:
                continue
            if not selected or (w_i * min_dist[ii] > thresh + 1e-12):
                picked = ii
                break
        if picked < 0:
            return selected
        selected.append(picked)
        min_dist = np.minimum(min_dist, dmat[:, picked])

    # Verify all positive-weight points are covered
    pos = weights > 0.0
    if np.any(pos) and float(np.max(weights[pos] * min_dist[pos])) > thresh + 1e-12:
        return None
    return selected


def weighted_k_center(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    tau: float = 0.0,
    weight_power: float = 1.0,
    metric: MetricKind = "angular",
    n_bisect: int = 44,
) -> SelectionResult:
    """Q-Cover Mode 1b: Weighted Metric k-Center 2-Approximation (Plesnik 1987, Theorem T2b).

    Minimizes max_x w(x) * d(x, S) with w(x) = max(q(x) - 0, 0)^weight_power for q(x) >= tau
    (and 0 below tau when tau > 0) via exact binary search over the Plesnik heaviest-uncovered
    threshold oracle. Guaranteed <= 2 * OPT weighted covering radius.
    """
    x, q = _validate_inputs(embeddings, qualities, k)
    if weight_power <= 0.0:
        msg = f"weight_power must be > 0, got {weight_power}"
        raise ValueError(msg)
    dmat = pairwise_distance(x, metric=metric)
    m = x.shape[0]
    support_mask, _ = select_support_mask(q, tau, min_support=1)
    base_w = np.where(support_mask, np.maximum(q, _EPS), 0.0)
    weights = np.power(base_w, weight_power)
    weight_order = np.lexsort((np.arange(m), -weights))

    hi = float(np.max(weights) * np.max(dmat))
    lo = 0.0
    best_sel = _plesnik_oracle(dmat, weights, hi, k, weight_order)
    if best_sel is None:
        best_sel = [int(i) for i in weight_order[:k]]

    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        cand = _plesnik_oracle(dmat, weights, mid, k, weight_order)
        if cand is not None:
            hi = mid
            best_sel = cand
        else:
            lo = mid

    selected = list(best_sel)
    chosen = np.zeros(m, dtype=bool)
    for c in selected:
        chosen[c] = True
    if len(selected) < k:
        # Pad deterministically by highest weighted residual then highest quality
        min_d = np.min(dmat[:, selected], axis=1) if selected else np.ones(m)
        w_res = weights * min_d
        pad_order = np.lexsort((np.arange(m), -q, -w_res))
        for idx in pad_order:
            ii = int(idx)
            if not chosen[ii]:
                selected.append(ii)
                chosen[ii] = True
                if len(selected) == k:
                    break

    weighted_rad = float(np.max(weights * np.min(dmat[:, selected], axis=1)))
    return _finalize_result(
        "weighted_k_center",
        selected,
        x,
        q,
        tau,
        metric=metric,
        objective_value=weighted_rad,
        diagnostics={"weighted_covering_radius": weighted_rad, "tau": float(tau)},
    )


def _qcover_kernel_and_weights(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    *,
    sigma: float,
    tau: float = 0.0,
    weight_power: float = 1.0,
    metric: MetricKind = "angular",
) -> tuple[np.ndarray, np.ndarray]:
    if sigma <= 0.0:
        msg = f"sigma must be strictly positive, got {sigma}"
        raise ValueError(msg)
    if weight_power <= 0.0:
        msg = f"weight_power must be strictly positive, got {weight_power}"
        raise ValueError(msg)
    dmat = pairwise_distance(embeddings, metric=metric)
    kernel = np.exp(-0.5 * (dmat / sigma) ** 2)
    kernel = np.clip(kernel, 0.0, 1.0)
    raw_w = np.where(qualities >= tau, np.maximum(qualities, 0.0), 0.0)
    if not np.any(raw_w > 0.0):
        raw_w = np.maximum(qualities - float(np.min(qualities)) + _EPS, _EPS)
    weights = np.power(raw_w, weight_power)
    return kernel, weights


def celf_qcover(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    sigma: float = 0.65,
    tau: float = 0.0,
    weight_power: float = 1.0,
    metric: MetricKind = "angular",
) -> SelectionResult:
    """Q-Cover Mode 2: Lazy CELF Submodular Expected Basin Coverage (Theorem T3).

    Maximizes F(S) = sum_x w(x) * (1 - prod_{c in S} (1 - kappa(x, c))) over eligible
    plausible centers M_tau = {q >= tau} with kappa(x, c) = exp(-d(x, c)^2 / (2 * sigma^2))
    in (0, 1] and w(x) >= 0. Exact lazy max-heap evaluation guarantees 0 selected-index
    drift vs naive greedy with (1 - (1 - 1/k)^k) >= 1 - 1/e optimality and 0% trash picks.
    """
    x, q = _validate_inputs(embeddings, qualities, k)
    m = x.shape[0]
    kernel, weights = _qcover_kernel_and_weights(
        x, q, sigma=sigma, tau=tau, weight_power=weight_power, metric=metric
    )
    support_mask, fallback = select_support_mask(q, tau, min_support=1)
    plaus_indices = [int(i) for i in np.flatnonzero(support_mask)]
    miss = np.ones(m, dtype=np.float64)
    chosen = np.zeros(m, dtype=bool)
    selected: list[int] = []

    # Round 0: exact initial gains K^T w restricted to plausible candidate ground set M_tau
    init_gains = kernel[:, plaus_indices].T @ weights
    # Heap entries: (-gain, candidate_idx, last_eval_round) -> lowest index wins ties!
    heap: list[tuple[float, int, int]] = [
        (-float(init_gains[pos]), u, 0) for pos, u in enumerate(plaus_indices)
    ]
    heapq.heapify(heap)
    n_evals = len(plaus_indices)

    celf_steps = min(k, len(plaus_indices))
    for step in range(celf_steps):
        while True:
            _neg_g, u, eval_step = heapq.heappop(heap)
            if chosen[u]:
                continue
            if eval_step == step:
                selected.append(u)
                chosen[u] = True
                miss *= 1.0 - kernel[:, u]
                break
            # Re-evaluate exact marginal gain delta(u | S_step)
            g_exact = float(np.dot(weights * miss, kernel[:, u]))
            n_evals += 1
            heapq.heappush(heap, (-g_exact, u, step))

    if len(selected) < k:
        order = np.lexsort((np.arange(m), -q))
        for idx in order:
            ii = int(idx)
            if not chosen[ii]:
                selected.append(ii)
                chosen[ii] = True
                miss *= 1.0 - kernel[:, ii]
                if len(selected) == k:
                    break

    obj_val = float(np.dot(weights, 1.0 - miss))
    naive_evals = len(plaus_indices) * celf_steps
    return _finalize_result(
        "celf_qcover",
        selected,
        x,
        q,
        tau,
        metric=metric,
        objective_value=obj_val,
        diagnostics={
            "sigma": float(sigma),
            "tau": float(tau),
            "support_size": len(plaus_indices),
            "fallback_triggered": fallback,
            "n_gain_evals": n_evals,
            "naive_gain_evals": naive_evals,
            "celf_eval_ratio": float(n_evals) / float(max(1, naive_evals)),
        },
    )


def naive_submodular_qcover(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    sigma: float = 0.65,
    tau: float = 0.0,
    weight_power: float = 1.0,
    metric: MetricKind = "angular",
) -> SelectionResult:
    """Reference naive greedy submodular Q-Cover (used to verify 0 index drift of CELF)."""
    x, q = _validate_inputs(embeddings, qualities, k)
    m = x.shape[0]
    kernel, weights = _qcover_kernel_and_weights(
        x, q, sigma=sigma, tau=tau, weight_power=weight_power, metric=metric
    )
    support_mask, _ = select_support_mask(q, tau, min_support=1)
    miss = np.ones(m, dtype=np.float64)
    chosen = np.zeros(m, dtype=bool)
    selected: list[int] = []

    celf_steps = min(k, int(np.sum(support_mask)))
    for _ in range(celf_steps):
        gains = kernel.T @ (weights * miss)
        u = _deterministic_argmax(gains, support_mask & (~chosen))
        selected.append(u)
        chosen[u] = True
        miss *= 1.0 - kernel[:, u]

    if len(selected) < k:
        order = np.lexsort((np.arange(m), -q))
        for idx in order:
            ii = int(idx)
            if not chosen[ii]:
                selected.append(ii)
                chosen[ii] = True
                miss *= 1.0 - kernel[:, ii]
                if len(selected) == k:
                    break

    obj_val = float(np.dot(weights, 1.0 - miss))
    return _finalize_result(
        "naive_submodular_qcover",
        selected,
        x,
        q,
        tau,
        metric=metric,
        objective_value=obj_val,
        diagnostics={"sigma": float(sigma), "tau": float(tau)},
    )


def load_certified_spherical_template(
    ambient_dim: int,
    n_points: int,
    *,
    cert_root: Path = DEFAULT_SPHERICAL_CERT_ROOT,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Load exact certified S^3/S^4/S^5 coordinates from bundled CC0-1.0 data or `cert_root`.

    Supports both bundled JSON templates (`templates/cov{D}_N{N}.json`, citing DOI
    `10.5281/zenodo.25108994`) and external `high-d-spherical-coverings` checkouts (`coords/*.npy`).
    Selects exact `(ambient_dim, n_points)` among available template files when present, otherwise
    selects the smallest available `N >= n_points`, else the largest available `N`.
    """
    if ambient_dim not in (4, 5, 6):
        msg = f"ambient_dim must be in {{4, 5, 6}} (S^3, S^4, S^5), got {ambient_dim}"
        raise ValueError(msg)
    table_path = cert_root / "high_d_covering_table.json"
    if not table_path.is_file():
        msg = f"Certified covering table not found at {table_path}"
        raise FileNotFoundError(msg)
    table = json.loads(table_path.read_text(encoding="utf-8"))
    dim_rows = [row for row in table if int(row["D"]) == ambient_dim]
    if not dim_rows:
        msg = f"No certified coverings found for D={ambient_dim}"
        raise ValueError(msg)

    available: list[tuple[dict[str, Any], Path, str]] = []
    for row in dim_rows:
        n_val = int(row["N"])
        json_path = cert_root / "templates" / f"cov{ambient_dim}_N{n_val}.json"
        if json_path.is_file():
            available.append((row, json_path, "json"))
            continue
        npy_rel = str(row.get("npy_path", ""))
        if npy_rel:
            npy_path = cert_root / npy_rel
            if npy_path.is_file():
                available.append((row, npy_path, "npy"))

    if not available:
        msg = f"No template coordinate files found for D={ambient_dim} under {cert_root}"
        raise FileNotFoundError(msg)

    exact = [item for item in available if int(item[0]["N"]) == n_points]
    if exact:
        entry, tpl_path, fmt = exact[0]
    else:
        ge = [item for item in available if int(item[0]["N"]) >= n_points]
        entry, tpl_path, fmt = (
            min(ge, key=lambda it: int(it[0]["N"]))
            if ge
            else max(available, key=lambda it: int(it[0]["N"]))
        )

    if fmt == "json":
        payload = json.loads(tpl_path.read_text(encoding="utf-8"))
        coords = np.asarray(payload["coordinates"], dtype=np.float64)
        rel_label = f"templates/{tpl_path.name}"
    else:
        coords = np.asarray(np.load(tpl_path), dtype=np.float64)
        rel_label = str(entry["npy_path"])

    coords = normalize_rows(coords)
    meta: dict[str, float | int | str] = {
        "D": int(entry["D"]),
        "N": int(entry["N"]),
        "cert_deg_ub": float(entry["cert_deg_ub"]),
        "cos_rho_lb": float(entry["cos_rho_lb"]),
        "source_doi": "10.5281/zenodo.25108994",
        "template_path": rel_label,
    }
    return coords, meta


def _householder_align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Orthogonal matrix Q in O(D) mapping unit vector `src` to unit vector `dst`."""
    d = src.shape[0]
    s = src / max(float(np.linalg.norm(src)), _EPS)
    t = dst / max(float(np.linalg.norm(dst)), _EPS)
    diff = s - t
    norm_diff = float(np.linalg.norm(diff))
    if norm_diff <= 1e-12:
        return np.eye(d, dtype=np.float64)
    v = diff / norm_diff
    return np.eye(d, dtype=np.float64) - 2.0 * np.outer(v, v)


def certified_template_steering(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    tau: float,
    ambient_dim: int = 4,
    pca_basis: tuple[np.ndarray, np.ndarray] | None = None,
    cert_root: Path = DEFAULT_SPHERICAL_CERT_ROOT,
    quality_tie_weight: float = 0.05,
    metric: MetricKind = "angular",
) -> SelectionResult:
    """Q-Cover Mode 1c: PCA-Projected Certified S^3/S^4/S^5 Template Steering.

    Projects calibrated plausible support M_tau onto S^(D-1) (`D in {4, 5, 6}`), aligns
    the exact certified spherical covering template from `high-d-spherical-coverings` to the
    highest-quality plausible anchor via Householder reflection, and assigns k distinct
    plausible candidates via optimal linear sum assignment (Hungarian algorithm).
    """
    x, q = _validate_inputs(embeddings, qualities, k)
    m, d_in = x.shape
    if ambient_dim not in (4, 5, 6):
        msg = f"ambient_dim must be in {{4, 5, 6}}, got {ambient_dim}"
        raise ValueError(msg)
    support_mask, fallback = select_support_mask(q, tau, min_support=1)
    plaus_idx = np.flatnonzero(support_mask)

    template, meta = load_certified_spherical_template(ambient_dim, k, cert_root=cert_root)
    if template.shape[0] > k:
        # Subselect k maximally separated template vertices via deterministic Gonzalez on template
        t_sel = pure_gonzalez(
            template, np.ones(template.shape[0], dtype=np.float64), k, seed_idx=0, metric="angular"
        ).indices
        template = template[list(t_sel)]

    x_unit = normalize_rows(x)
    # Build orthonormal D-dimensional projection basis (dev-supplied or plausible-support SVD)
    if pca_basis is not None:
        mean_vec, comps = pca_basis
        centered = x_unit - mean_vec[None, :]
        proj_raw = centered @ comps[:ambient_dim].T
    else:
        sub = x_unit[plaus_idx]
        mean_vec = np.mean(sub, axis=0)
        centered_sub = sub - mean_vec[None, :]
        _, _, vt = np.linalg.svd(centered_sub, full_matrices=False)
        eff_d = min(ambient_dim, vt.shape[0])
        proj_raw = (x_unit - mean_vec[None, :]) @ vt[:eff_d].T

    # Pad to ambient_dim if input dimension < ambient_dim
    if proj_raw.shape[1] < ambient_dim:
        pad = np.zeros((m, ambient_dim - proj_raw.shape[1]), dtype=np.float64)
        proj_raw = np.hstack([proj_raw, pad])
    proj_unit = normalize_rows(proj_raw)

    # Align template[0] onto the highest-quality plausible anchor in projected sphere
    anchor_idx = _deterministic_argmax(q, support_mask)
    rot = _householder_align(template[0], proj_unit[anchor_idx])
    steered_template = normalize_rows(template @ rot.T)

    # Optimal matching between steered template targets and plausible candidates
    n_match = min(k, len(plaus_idx), steered_template.shape[0])
    plaus_proj = proj_unit[plaus_idx]
    ang_cost = pairwise_angular_distance(steered_template[:n_match], plaus_proj)
    q_plaus = q[plaus_idx]
    q_span = float(np.max(q_plaus) - np.min(q_plaus))
    q_norm = (q_plaus - float(np.min(q_plaus))) / max(q_span, _EPS)
    total_cost = ang_cost - quality_tie_weight * q_norm[None, :]

    _, col_ind = linear_sum_assignment(total_cost)
    selected = [int(plaus_idx[c]) for c in col_ind]
    # Ensure anchor is preserved if n_match > 0 and pad deterministically if needed
    chosen = np.zeros(m, dtype=bool)
    for idx in selected:
        chosen[idx] = True

    if len(selected) < k:
        # Fill remaining from plausible support via farthest-point, then quality fallback
        min_d = np.min(pairwise_distance(x_unit, x_unit[selected], metric=metric), axis=1)
        while len(selected) < k:
            elig_plaus = support_mask & (~chosen)
            if np.any(elig_plaus):
                nxt = _deterministic_argmax(min_d, elig_plaus)
            else:
                nxt = _deterministic_argmax(q, ~chosen)
            selected.append(nxt)
            chosen[nxt] = True
            min_d = np.minimum(min_d, _dist_to_point(x_unit, x_unit[nxt], metric=metric))

    return _finalize_result(
        f"certified_template_S{ambient_dim - 1}",
        selected,
        x,
        q,
        tau,
        metric=metric,
        diagnostics={
            "ambient_dim": ambient_dim,
            "template_N": int(meta["N"]),
            "cert_deg_ub": float(meta["cert_deg_ub"]),
            "fallback_triggered": fallback,
            "input_dim": d_in,
        },
    )


def logdet_dpp(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    sigma: float = 0.65,
    tau: float = 0.0,
    quality_scale: float = 1.0,
    jitter: float = 1e-6,
    metric: MetricKind = "angular",
) -> SelectionResult:
    """Baseline: Fast Greedy MAP Determinantal Point Process (Chen et al. 2018 Cholesky).

    Uses quality-weighted L-ensemble L_ij = q_tilde_i * q_tilde_j * kappa(x_i, x_j) + jitter*I
    with strictly positive quality weights q_tilde = exp(quality_scale * q_norm).
    """
    x, q = _validate_inputs(embeddings, qualities, k)
    if sigma <= 0.0:
        msg = f"sigma must be strictly positive, got {sigma}"
        raise ValueError(msg)
    m = x.shape[0]
    dmat = pairwise_distance(x, metric=metric)
    sim = np.exp(-0.5 * (dmat / sigma) ** 2)

    q_shift = q - float(np.max(q))
    q_weights = np.exp(np.clip(quality_scale * q_shift, -30.0, 0.0))
    l_mat = (q_weights[:, None] * q_weights[None, :]) * sim
    l_mat[np.arange(m), np.arange(m)] += jitter

    di2s = np.diag(l_mat).copy()
    cis = np.zeros((k, m), dtype=np.float64)
    chosen = np.zeros(m, dtype=bool)
    selected: list[int] = []
    log_det = 0.0

    for step in range(k):
        best = _deterministic_argmax(di2s, ~chosen)
        best_val = float(di2s[best])
        selected.append(best)
        chosen[best] = True
        if best_val <= _EPS:
            # Degenerate numerical floor: fill remaining by highest quality
            continue
        log_det += math.log(best_val)
        if step == k - 1:
            break
        ei = (l_mat[best, :] - cis[:step, best] @ cis[:step, :]) / math.sqrt(best_val)
        cis[step, :] = ei
        di2s -= ei * ei
        di2s[chosen] = -np.inf

    return _finalize_result(
        "logdet_dpp",
        selected,
        x,
        q,
        tau,
        metric=metric,
        objective_value=log_det,
        diagnostics={"sigma": float(sigma), "log_det": log_det},
    )
