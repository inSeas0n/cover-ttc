// Cover-TTC Header-Only C++20 Engine: Lazy CELF Submodular Q-Cover (Theorem T3).
// Matrix-free SoA AVX-512 & bit-identical scalar marginal-gain evaluation with exact
// lazy max-heap (lowest-index tie-breaking) and naive reference implementation.
// License: MIT (Copyright 2026 Jordan D. Endres)

#ifndef COVER_TTC_CELF_QCOVER_HPP
#define COVER_TTC_CELF_QCOVER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <vector>

#include "metric_fp.hpp"

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

namespace cover_ttc {

struct CelfOutput {
    std::vector<int32_t> indices;
    double objective_value = 0.0;
    double covering_radius_plausible = 0.0;
    double covering_radius_all = 0.0;
    int32_t trash_count = 0;
    int32_t support_size = 0;
    int64_t n_gain_evals = 0;
    int64_t naive_gain_evals = 0;
    bool fallback_triggered = false;
    bool used_avx512 = false;
};

struct CelfHeapEntry {
    double gain;
    int32_t idx;
    int32_t eval_step;

    // std::priority_queue returns largest element first:
    // higher gain wins; on exact ties, LOWER candidate index wins deterministically.
    bool operator<(const CelfHeapEntry& other) const noexcept {
        if (gain != other.gain) return gain < other.gain;
        return idx > other.idx;
    }
};

namespace detail {

// Dot product of two 64-byte aligned arrays `a`, `b` of length `m_act` with bit-identical
// 8-lane accumulation between AVX-512 and scalar.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
inline double dot_aligned_8lane_scalar(
    const double* a,
    const double* b,
    std::size_t m_act
) noexcept {
    double lanes[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::size_t full_blocks = m_act & ~static_cast<std::size_t>(7u);
    for (std::size_t i = 0; i < full_blocks; i += 8) {
#if defined(_MSC_VER)
#pragma loop(no_vector)
#elif defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (std::size_t r = 0; r < 8; ++r) {
            lanes[r] = lanes[r] + (a[i + r] * b[i + r]);
        }
    }
    double sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                 ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (std::size_t i = full_blocks; i < m_act; ++i) {
        sum = sum + (a[i] * b[i]);
    }
    return sum;
}

inline double dot_aligned_8lane(
    const double* a,
    const double* b,
    std::size_t m_act,
    bool force_scalar
) noexcept {
#if defined(__AVX512F__)
    if (!force_scalar) {
        const std::size_t full_blocks = m_act & ~static_cast<std::size_t>(7u);
        __m512d vacc = _mm512_setzero_pd();
        for (std::size_t i = 0; i < full_blocks; i += 8) {
            vacc = _mm512_add_pd(vacc, _mm512_mul_pd(_mm512_load_pd(a + i), _mm512_load_pd(b + i)));
        }
        alignas(64) double lanes[8];
        _mm512_store_pd(lanes, vacc);
        double sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                     ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for (std::size_t i = full_blocks; i < m_act; ++i) {
            sum = sum + (a[i] * b[i]);
        }
        return sum;
    }
#else
    (void)force_scalar;
#endif
    return dot_aligned_8lane_scalar(a, b, m_act);
}

// Compute kernel vector `out_kap[0..m_act)` for one candidate `cand_vec` against `active_targets`.
inline void compute_kernel_vec_soa(
    const SoAMatrix& active_targets,
    const double* cand_vec,
    double inv_neg_2sigma2,
    MetricKind metric,
    AlignedBuffer64& scratch_metric,
    double* out_kap,
    bool force_scalar
) {
    const std::size_t m_act = active_targets.n_rows;
    if (metric == MetricKind::Angular) {
        soa_dot_all(active_targets, cand_vec, scratch_metric.data(), force_scalar);
        for (std::size_t i = 0; i < m_act; ++i) {
            const double ang = std::acos(clamp_unit(scratch_metric[i]));
            double kap = std::exp(inv_neg_2sigma2 * (ang * ang));
            if (kap > 1.0) kap = 1.0;
            if (kap < 0.0) kap = 0.0;
            out_kap[i] = kap;
        }
    } else {
        soa_sq_dist_all(active_targets, cand_vec, scratch_metric.data(), force_scalar);
        for (std::size_t i = 0; i < m_act; ++i) {
            const double sq = std::max(0.0, scratch_metric[i]);
            double kap = std::exp(inv_neg_2sigma2 * sq);
            if (kap > 1.0) kap = 1.0;
            if (kap < 0.0) kap = 0.0;
            out_kap[i] = kap;
        }
    }
}

// Evaluate marginal gain sum_{t=0..m_active-1} r[t] * kappa(T_active[t], cand_vec)
// using bit-identical 8-lane accumulation across active targets in both AVX-512 and scalar.
inline double eval_marginal_gain_soa(
    const SoAMatrix& active_targets,
    const double* residual_w,
    const double* cand_vec,
    double inv_neg_2sigma2,
    MetricKind metric,
    AlignedBuffer64& scratch_metric,
    AlignedBuffer64& scratch_kap,
    bool force_scalar
) {
    compute_kernel_vec_soa(
        active_targets,
        cand_vec,
        inv_neg_2sigma2,
        metric,
        scratch_metric,
        scratch_kap.data(),
        force_scalar
    );
    return dot_aligned_8lane(residual_w, scratch_kap.data(), active_targets.n_rows, force_scalar);
}

inline void update_miss_from_kernel(
    const double* active_weights,
    const double* kap_vec,
    double* miss,
    double* residual_w,
    std::size_t m_act
) noexcept {
    for (std::size_t i = 0; i < m_act; ++i) {
        miss[i] = miss[i] * (1.0 - kap_vec[i]);
        residual_w[i] = active_weights[i] * miss[i];
    }
}

}  // namespace detail

// Matrix-free Q-Cover Mode 2: Lazy CELF (or naive greedy when `naive_mode == true`).
// Optional target/reference set (`targets`, `target_weights`, `n_targets`) supports O(N * M_ref)
// scaling at N = 100,000 candidates; pass `targets == nullptr` / `n_targets == 0` for self-coverage.
inline CelfOutput celf_qcover_core(
    const double* embeddings,
    const double* qualities,
    std::size_t n,
    std::size_t d,
    std::size_t k,
    double sigma,
    double tau,
    double weight_power,
    MetricKind metric,
    bool naive_mode,
    bool force_scalar,
    const double* targets = nullptr,
    const double* target_weights = nullptr,
    std::size_t n_targets = 0
) {
    CelfOutput out;
    if (n == 0 || d == 0 || k == 0 || k > n || sigma <= 0.0 || weight_power <= 0.0) {
        return out;
    }
    out.used_avx512 = kCompiledWithAvx512 && !force_scalar;
    const bool is_ang = (metric == MetricKind::Angular);
    const double inv_neg_2sigma2 = -0.5 / (sigma * sigma);

    // Build normalized candidate matrix (row-major for fast single-candidate extraction).
    std::vector<double> cand_norm(n * d);
    for (std::size_t i = 0; i < n; ++i) {
        const double* src = embeddings + i * d;
        double* dst = cand_norm.data() + i * d;
        if (!is_ang) {
            std::memcpy(dst, src, d * sizeof(double));
        } else {
            double sq = 0.0;
            for (std::size_t j = 0; j < d; ++j) sq += src[j] * src[j];
            const double norm = std::sqrt(sq);
            if (norm > kEps) {
                const double inv = 1.0 / norm;
                for (std::size_t j = 0; j < d; ++j) dst[j] = src[j] * inv;
            } else {
                for (std::size_t j = 0; j < d; ++j) dst[j] = (j == 0) ? 1.0 : 0.0;
            }
        }
    }

    // Build plausible candidate mask M_tau.
    std::vector<uint8_t> support_mask;
    out.support_size = build_support_mask(qualities, n, tau, support_mask, out.fallback_triggered);
    std::vector<int32_t> plaus_indices;
    plaus_indices.reserve(static_cast<std::size_t>(out.support_size));
    for (std::size_t i = 0; i < n; ++i) {
        if (support_mask[i]) plaus_indices.push_back(static_cast<int32_t>(i));
    }

    // Build active target weights & compact positive-weight targets into SoA layout.
    const bool use_custom_targets = (targets != nullptr && target_weights != nullptr && n_targets > 0);
    const std::size_t raw_m = use_custom_targets ? n_targets : n;
    std::vector<double> full_weights(raw_m, 0.0);
    if (use_custom_targets) {
        for (std::size_t i = 0; i < raw_m; ++i) {
            full_weights[i] = std::max(0.0, target_weights[i]);
        }
    } else {
        bool any_pos = false;
        for (std::size_t i = 0; i < n; ++i) {
            const double w = (qualities[i] >= tau) ? std::max(qualities[i], 0.0) : 0.0;
            full_weights[i] = w;
            if (w > 0.0) any_pos = true;
        }
        if (!any_pos) {
            double min_q = qualities[0];
            for (std::size_t i = 1; i < n; ++i) {
                if (qualities[i] < min_q) min_q = qualities[i];
            }
            for (std::size_t i = 0; i < n; ++i) {
                full_weights[i] = std::max(qualities[i] - min_q + kEps, kEps);
            }
        }
        if (weight_power != 1.0) {
            for (std::size_t i = 0; i < n; ++i) {
                if (full_weights[i] > 0.0) {
                    full_weights[i] = std::pow(full_weights[i], weight_power);
                }
            }
        }
    }

    std::vector<std::size_t> active_pos;
    active_pos.reserve(raw_m);
    for (std::size_t i = 0; i < raw_m; ++i) {
        if (full_weights[i] > 0.0) active_pos.push_back(i);
    }
    const std::size_t m_act = active_pos.size();
    std::vector<double> active_rows(m_act * d);
    AlignedBuffer64 active_w((m_act + 7u) & ~static_cast<std::size_t>(7u));
    AlignedBuffer64 miss(active_w.size);
    AlignedBuffer64 residual_w(active_w.size);

    for (std::size_t a = 0; a < m_act; ++a) {
        const std::size_t orig = active_pos[a];
        if (use_custom_targets) {
            std::memcpy(active_rows.data() + a * d, targets + orig * d, d * sizeof(double));
        } else {
            std::memcpy(active_rows.data() + a * d, cand_norm.data() + orig * d, d * sizeof(double));
        }
        active_w[a] = full_weights[orig];
        miss[a] = 1.0;
        residual_w[a] = active_w[a];
    }

    SoAMatrix active_soa;
    active_soa.build_from_row_major(active_rows.data(), m_act, d, use_custom_targets && is_ang);
    AlignedBuffer64 scratch_metric(active_soa.n_pad);
    AlignedBuffer64 scratch_kap(active_soa.n_pad);

    std::vector<uint8_t> chosen(n, 0);
    out.indices.reserve(k);
    const std::size_t celf_steps = std::min(k, plaus_indices.size());
    out.naive_gain_evals = static_cast<int64_t>(plaus_indices.size()) * static_cast<int64_t>(celf_steps);
    int64_t n_evals = 0;

    if (naive_mode) {
        for (std::size_t step = 0; step < celf_steps; ++step) {
            int32_t best_u = -1;
            double best_g = -std::numeric_limits<double>::infinity();
            for (int32_t u : plaus_indices) {
                if (chosen[static_cast<std::size_t>(u)]) continue;
                const double g = detail::eval_marginal_gain_soa(
                    active_soa,
                    residual_w.data(),
                    cand_norm.data() + static_cast<std::size_t>(u) * d,
                    inv_neg_2sigma2,
                    metric,
                    scratch_metric,
                    scratch_kap,
                    force_scalar
                );
                ++n_evals;
                if (best_u < 0 || g > best_g) {
                    best_g = g;
                    best_u = u;
                }
            }
            if (best_u < 0) break;
            out.indices.push_back(best_u);
            chosen[static_cast<std::size_t>(best_u)] = 1;
            detail::compute_kernel_vec_soa(
                active_soa,
                cand_norm.data() + static_cast<std::size_t>(best_u) * d,
                inv_neg_2sigma2,
                metric,
                scratch_metric,
                scratch_kap.data(),
                force_scalar
            );
            detail::update_miss_from_kernel(
                active_w.data(), scratch_kap.data(), miss.data(), residual_w.data(), m_act
            );
        }
    } else {
        // Lazy CELF max-heap with bounded 64-byte-aligned kernel row cache (<= 64 MiB).
        // Avoids redundant acos/exp recomputation on re-evaluated candidates with 0.0-ULP drift.
        const std::size_t row_stride = active_soa.n_pad;
        const uint64_t full_cache_elems =
            static_cast<uint64_t>(plaus_indices.size()) * static_cast<uint64_t>(row_stride);
        const bool cache_all_round0 = (full_cache_elems > 0 && full_cache_elems <= 8'000'000ULL);
        AlignedBuffer64 full_cache;
        std::vector<int32_t> cand_to_slot;
        if (cache_all_round0) {
            full_cache.resize(static_cast<std::size_t>(full_cache_elems));
            cand_to_slot.assign(n, -1);
        }

        // Bounded on-demand cache for large N (> 64 MiB full table): up to 32 MiB of hot rows.
        const std::size_t max_hot_slots =
            (!cache_all_round0 && row_stride > 0)
                ? std::min<std::size_t>(4096u, 4'000'000u / row_stride)
                : 0u;
        AlignedBuffer64 hot_cache;
        if (max_hot_slots > 0) {
            hot_cache.resize(max_hot_slots * row_stride);
        }
        std::unordered_map<int32_t, std::size_t> hot_map;
        hot_map.reserve(max_hot_slots);

        std::vector<CelfHeapEntry> init_entries;
        init_entries.reserve(plaus_indices.size());
        for (std::size_t pos = 0; pos < plaus_indices.size(); ++pos) {
            const int32_t u = plaus_indices[pos];
            double* k_dst =
                cache_all_round0 ? (full_cache.data() + pos * row_stride) : scratch_kap.data();
            if (cache_all_round0) {
                cand_to_slot[static_cast<std::size_t>(u)] = static_cast<int32_t>(pos);
            }
            detail::compute_kernel_vec_soa(
                active_soa,
                cand_norm.data() + static_cast<std::size_t>(u) * d,
                inv_neg_2sigma2,
                metric,
                scratch_metric,
                k_dst,
                force_scalar
            );
            const double g0 = detail::dot_aligned_8lane(residual_w.data(), k_dst, m_act, force_scalar);
            ++n_evals;
            init_entries.push_back(CelfHeapEntry{g0, u, 0});
        }
        std::priority_queue<CelfHeapEntry> heap(init_entries.begin(), init_entries.end());

        auto get_or_compute_kap = [&](int32_t u) -> const double* {
            if (cache_all_round0) {
                const int32_t slot = cand_to_slot[static_cast<std::size_t>(u)];
                if (slot >= 0) return full_cache.data() + static_cast<std::size_t>(slot) * row_stride;
            }
            if (max_hot_slots > 0) {
                auto it = hot_map.find(u);
                if (it != hot_map.end()) {
                    return hot_cache.data() + it->second * row_stride;
                }
                if (hot_map.size() < max_hot_slots) {
                    const std::size_t slot = hot_map.size();
                    double* dst = hot_cache.data() + slot * row_stride;
                    detail::compute_kernel_vec_soa(
                        active_soa,
                        cand_norm.data() + static_cast<std::size_t>(u) * d,
                        inv_neg_2sigma2,
                        metric,
                        scratch_metric,
                        dst,
                        force_scalar
                    );
                    hot_map.emplace(u, slot);
                    return dst;
                }
            }
            detail::compute_kernel_vec_soa(
                active_soa,
                cand_norm.data() + static_cast<std::size_t>(u) * d,
                inv_neg_2sigma2,
                metric,
                scratch_metric,
                scratch_kap.data(),
                force_scalar
            );
            return scratch_kap.data();
        };

        for (std::size_t step = 0; step < celf_steps; ++step) {
            const int32_t cur_step = static_cast<int32_t>(step);
            while (!heap.empty()) {
                const CelfHeapEntry top = heap.top();
                heap.pop();
                if (chosen[static_cast<std::size_t>(top.idx)]) continue;
                if (top.eval_step == cur_step) {
                    out.indices.push_back(top.idx);
                    chosen[static_cast<std::size_t>(top.idx)] = 1;
                    const double* k_vec = get_or_compute_kap(top.idx);
                    detail::update_miss_from_kernel(
                        active_w.data(), k_vec, miss.data(), residual_w.data(), m_act
                    );
                    break;
                }
                const double* k_vec = get_or_compute_kap(top.idx);
                const double g_exact =
                    detail::dot_aligned_8lane(residual_w.data(), k_vec, m_act, force_scalar);
                ++n_evals;
                heap.push(CelfHeapEntry{g_exact, top.idx, cur_step});
            }
        }
    }

    // Quality-sorted fallback padding when |M_tau| < k.
    if (out.indices.size() < k) {
        std::vector<int32_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return qualities[a] > qualities[b];
        });
        for (int32_t idx : order) {
            if (!chosen[static_cast<std::size_t>(idx)]) {
                out.indices.push_back(idx);
                chosen[static_cast<std::size_t>(idx)] = 1;
                detail::compute_kernel_vec_soa(
                    active_soa,
                    cand_norm.data() + static_cast<std::size_t>(idx) * d,
                    inv_neg_2sigma2,
                    metric,
                    scratch_metric,
                    scratch_kap.data(),
                    force_scalar
                );
                detail::update_miss_from_kernel(
                    active_w.data(), scratch_kap.data(), miss.data(), residual_w.data(), m_act
                );
                if (out.indices.size() == k) break;
            }
        }
    }

    out.n_gain_evals = n_evals;
    double obj = 0.0;
    for (std::size_t a = 0; a < m_act; ++a) {
        obj += active_w[a] * (1.0 - miss[a]);
    }
    out.objective_value = obj;

    // Compute covering radii & trash count on candidate pool.
    SoAMatrix cand_soa;
    cand_soa.build_from_row_major(cand_norm.data(), n, d, false);
    AlignedBuffer64 tmp(cand_soa.n_pad);
    AlignedBuffer64 best_tr(cand_soa.n_pad);
    for (std::size_t i = 0; i < cand_soa.n_pad; ++i) {
        best_tr[i] = is_ang ? -1.0 : std::numeric_limits<double>::infinity();
    }
    for (int32_t c : out.indices) {
        const double* cvec = cand_norm.data() + static_cast<std::size_t>(c) * d;
        if (is_ang) {
            soa_dot_all(cand_soa, cvec, tmp.data(), force_scalar);
            for (std::size_t i = 0; i < n; ++i) {
                const double nd = clamp_unit(tmp[i]);
                if (nd > best_tr[i]) best_tr[i] = nd;
            }
        } else {
            soa_sq_dist_all(cand_soa, cvec, tmp.data(), force_scalar);
            for (std::size_t i = 0; i < n; ++i) {
                if (tmp[i] < best_tr[i]) best_tr[i] = tmp[i];
            }
        }
    }
    double max_plaus = 0.0;
    double max_all = 0.0;
    bool has_plaus = false;
    for (std::size_t i = 0; i < n; ++i) {
        const double dist_i =
            is_ang ? std::acos(clamp_unit(best_tr[i])) : std::sqrt(std::max(0.0, best_tr[i]));
        if (dist_i > max_all) max_all = dist_i;
        if (qualities[i] >= tau) {
            has_plaus = true;
            if (dist_i > max_plaus) max_plaus = dist_i;
        }
    }
    out.covering_radius_plausible = has_plaus ? max_plaus : 0.0;
    out.covering_radius_all = max_all;
    int32_t trash = 0;
    for (int32_t c : out.indices) {
        if (qualities[c] < tau) ++trash;
    }
    out.trash_count = trash;
    return out;
}

}  // namespace cover_ttc

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif

#endif  // COVER_TTC_CELF_QCOVER_HPP
