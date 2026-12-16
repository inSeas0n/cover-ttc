// Cover-TTC Header-Only C++20 Engine: Metric Primitives, Support-Gated FP & Weighted k-Center.
// Zero external runtime dependencies. Strictly deterministic lowest-index tie-breaking.
// Bit-identical 0.0-ULP scalar vs AVX-512 SoA dot-product & squared-distance reductions.
// License: MIT (Copyright 2026 Jordan D. Endres)

#ifndef COVER_TTC_METRIC_FP_HPP
#define COVER_TTC_METRIC_FP_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#if defined(__AVX512F__)
#include <immintrin.h>
#include <intrin.h>
#endif
#else
#pragma STDC FP_CONTRACT OFF
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#endif

namespace cover_ttc {

inline constexpr double kEps = 1e-12;
inline constexpr double kPi = 3.141592653589793238462643383279502884;

enum class MetricKind : int32_t {
    Angular = 0,
    Euclidean = 1,
};

inline constexpr bool kCompiledWithAvx512 =
#if defined(__AVX512F__)
    true;
#else
    false;
#endif

// 64-byte aligned contiguous buffer (portable C++20 without platform-specific aligned alloc quirks).
struct AlignedBuffer64 {
    std::vector<double> storage;
    double* ptr = nullptr;
    std::size_t size = 0;

    AlignedBuffer64() = default;

    explicit AlignedBuffer64(std::size_t count) { resize(count); }

    void resize(std::size_t count) {
        size = count;
        storage.assign(count + 8, 0.0);
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(storage.data());
        const std::uintptr_t aligned = (addr + 63u) & ~static_cast<std::uintptr_t>(63u);
        ptr = reinterpret_cast<double*>(aligned);
    }

    double* data() noexcept { return ptr; }
    const double* data() const noexcept { return ptr; }
    double& operator[](std::size_t i) noexcept { return ptr[i]; }
    const double& operator[](std::size_t i) const noexcept { return ptr[i]; }
};

// Structure-of-Arrays (SoA) matrix layout: [dim][n_pad], where n_pad is padded to a multiple of 8.
// Guarantees 0.0-ULP bit-identical sequential accumulation across `dim` between AVX-512 and scalar.
struct SoAMatrix {
    std::size_t n_rows = 0;
    std::size_t n_pad = 0;
    std::size_t dim = 0;
    AlignedBuffer64 cols;

    void build_from_row_major(const double* src, std::size_t n, std::size_t d, bool l2_normalize) {
        n_rows = n;
        dim = d;
        n_pad = (n + 7u) & ~static_cast<std::size_t>(7u);
        cols.resize(dim * n_pad);

        for (std::size_t i = 0; i < n; ++i) {
            const double* row = src + i * d;
            if (!l2_normalize) {
                for (std::size_t j = 0; j < d; ++j) {
                    cols[j * n_pad + i] = row[j];
                }
            } else {
                double sq = 0.0;
                for (std::size_t j = 0; j < d; ++j) {
                    sq += row[j] * row[j];
                }
                const double norm = std::sqrt(sq);
                if (norm > kEps) {
                    const double inv_norm = 1.0 / norm;
                    for (std::size_t j = 0; j < d; ++j) {
                        cols[j * n_pad + i] = row[j] * inv_norm;
                    }
                } else {
                    for (std::size_t j = 0; j < d; ++j) {
                        cols[j * n_pad + i] = (j == 0) ? 1.0 : 0.0;
                    }
                }
            }
        }
        // Pad trailing lanes with e_0 so SIMD loads stay finite.
        for (std::size_t i = n; i < n_pad; ++i) {
            if (d > 0) {
                cols[i] = 1.0;
            }
            for (std::size_t j = 1; j < d; ++j) {
                cols[j * n_pad + i] = 0.0;
            }
        }
    }

    void extract_row(std::size_t i, std::vector<double>& out) const {
        out.resize(dim);
        for (std::size_t j = 0; j < dim; ++j) {
            out[j] = cols[j * n_pad + i];
        }
    }
};

inline double clamp_unit(double v) noexcept {
    if (v > 1.0) return 1.0;
    if (v < -1.0) return -1.0;
    return v;
}

// Compute dot(SoA[i], query) for all i in [0, soa.n_rows), storing into `out_dots[0..n_pad)`.
// Bit-identical between scalar and AVX-512 because every lane accumulates sequentially across j=0..d-1.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
inline void soa_dot_all_scalar_impl(
    const double* base,
    const double* query,
    double* out_dots,
    std::size_t n_pad,
    std::size_t d
) {
    for (std::size_t i = 0; i < n_pad; ++i) {
        double acc = 0.0;
#if defined(_MSC_VER)
#pragma loop(no_vector)
#elif defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (std::size_t j = 0; j < d; ++j) {
            acc = acc + (query[j] * base[j * n_pad + i]);
        }
        out_dots[i] = acc;
    }
}

inline void soa_dot_all(
    const SoAMatrix& soa,
    const double* query,
    double* out_dots,
    bool force_scalar
) {
    const std::size_t n_pad = soa.n_pad;
    const std::size_t d = soa.dim;
    const double* base = soa.cols.data();

#if defined(__AVX512F__)
    if (!force_scalar) {
        std::size_t i = 0;
        const std::size_t n32 = n_pad & ~static_cast<std::size_t>(31u);
        for (; i < n32; i += 32) {
            __m512d acc0 = _mm512_setzero_pd();
            __m512d acc1 = _mm512_setzero_pd();
            __m512d acc2 = _mm512_setzero_pd();
            __m512d acc3 = _mm512_setzero_pd();
            for (std::size_t j = 0; j < d; ++j) {
                const __m512d vq = _mm512_set1_pd(query[j]);
                const double* col = base + j * n_pad + i;
                acc0 = _mm512_add_pd(acc0, _mm512_mul_pd(vq, _mm512_load_pd(col)));
                acc1 = _mm512_add_pd(acc1, _mm512_mul_pd(vq, _mm512_load_pd(col + 8)));
                acc2 = _mm512_add_pd(acc2, _mm512_mul_pd(vq, _mm512_load_pd(col + 16)));
                acc3 = _mm512_add_pd(acc3, _mm512_mul_pd(vq, _mm512_load_pd(col + 24)));
            }
            _mm512_store_pd(out_dots + i, acc0);
            _mm512_store_pd(out_dots + i + 8, acc1);
            _mm512_store_pd(out_dots + i + 16, acc2);
            _mm512_store_pd(out_dots + i + 24, acc3);
        }
        for (; i < n_pad; i += 8) {
            __m512d acc = _mm512_setzero_pd();
            for (std::size_t j = 0; j < d; ++j) {
                const __m512d vq = _mm512_set1_pd(query[j]);
                const __m512d vx = _mm512_load_pd(base + j * n_pad + i);
                acc = _mm512_add_pd(acc, _mm512_mul_pd(vq, vx));
            }
            _mm512_store_pd(out_dots + i, acc);
        }
        return;
    }
#else
    (void)force_scalar;
#endif
    soa_dot_all_scalar_impl(base, query, out_dots, n_pad, d);
}

// Compute squared Euclidean distance ||SoA[i] - query||^2 for all i in [0, soa.n_rows).
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
inline void soa_sq_dist_all_scalar_impl(
    const double* base,
    const double* query,
    double* out_sq,
    std::size_t n_pad,
    std::size_t d
) {
    for (std::size_t i = 0; i < n_pad; ++i) {
        double acc = 0.0;
#if defined(_MSC_VER)
#pragma loop(no_vector)
#elif defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (std::size_t j = 0; j < d; ++j) {
            const double diff = base[j * n_pad + i] - query[j];
            acc = acc + (diff * diff);
        }
        out_sq[i] = acc;
    }
}

inline void soa_sq_dist_all(
    const SoAMatrix& soa,
    const double* query,
    double* out_sq,
    bool force_scalar
) {
    const std::size_t n_pad = soa.n_pad;
    const std::size_t d = soa.dim;
    const double* base = soa.cols.data();

#if defined(__AVX512F__)
    if (!force_scalar) {
        std::size_t i = 0;
        const std::size_t n32 = n_pad & ~static_cast<std::size_t>(31u);
        for (; i < n32; i += 32) {
            __m512d acc0 = _mm512_setzero_pd();
            __m512d acc1 = _mm512_setzero_pd();
            __m512d acc2 = _mm512_setzero_pd();
            __m512d acc3 = _mm512_setzero_pd();
            for (std::size_t j = 0; j < d; ++j) {
                const __m512d vq = _mm512_set1_pd(query[j]);
                const double* col = base + j * n_pad + i;
                const __m512d d0 = _mm512_sub_pd(_mm512_load_pd(col), vq);
                const __m512d d1 = _mm512_sub_pd(_mm512_load_pd(col + 8), vq);
                const __m512d d2 = _mm512_sub_pd(_mm512_load_pd(col + 16), vq);
                const __m512d d3 = _mm512_sub_pd(_mm512_load_pd(col + 24), vq);
                acc0 = _mm512_add_pd(acc0, _mm512_mul_pd(d0, d0));
                acc1 = _mm512_add_pd(acc1, _mm512_mul_pd(d1, d1));
                acc2 = _mm512_add_pd(acc2, _mm512_mul_pd(d2, d2));
                acc3 = _mm512_add_pd(acc3, _mm512_mul_pd(d3, d3));
            }
            _mm512_store_pd(out_sq + i, acc0);
            _mm512_store_pd(out_sq + i + 8, acc1);
            _mm512_store_pd(out_sq + i + 16, acc2);
            _mm512_store_pd(out_sq + i + 24, acc3);
        }
        for (; i < n_pad; i += 8) {
            __m512d acc = _mm512_setzero_pd();
            for (std::size_t j = 0; j < d; ++j) {
                const __m512d vq = _mm512_set1_pd(query[j]);
                const __m512d vx = _mm512_load_pd(base + j * n_pad + i);
                const __m512d diff = _mm512_sub_pd(vx, vq);
                acc = _mm512_add_pd(acc, _mm512_mul_pd(diff, diff));
            }
            _mm512_store_pd(out_sq + i, acc);
        }
        return;
    }
#else
    (void)force_scalar;
#endif
    soa_sq_dist_all_scalar_impl(base, query, out_sq, n_pad, d);
}

struct FpSelectionOutput {
    std::vector<int32_t> indices;
    double covering_radius_plausible = 0.0;
    double covering_radius_all = 0.0;
    int32_t trash_count = 0;
    int32_t support_size = 0;
    bool fallback_triggered = false;
    bool used_avx512 = false;
};

// Deterministic argmax with strict lowest-index tie-breaking over masked candidates.
inline int32_t deterministic_argmax_masked(
    const double* values,
    const uint8_t* eligible,
    std::size_t n
) noexcept {
    int32_t best_idx = -1;
    double best_val = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        if (eligible && !eligible[i]) continue;
        if (best_idx < 0 || values[i] > best_val) {
            best_val = values[i];
            best_idx = static_cast<int32_t>(i);
        }
    }
    return best_idx;
}

// Deterministic argmin with strict lowest-index tie-breaking over masked candidates.
inline int32_t deterministic_argmin_masked(
    const double* values,
    const uint8_t* eligible,
    std::size_t n
) noexcept {
    int32_t best_idx = -1;
    double best_val = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        if (eligible && !eligible[i]) continue;
        if (best_idx < 0 || values[i] < best_val) {
            best_val = values[i];
            best_idx = static_cast<int32_t>(i);
        }
    }
    return best_idx;
}

// Build plausible support mask {q >= tau} with deterministic top-1 fallback when empty.
inline int32_t build_support_mask(
    const double* qualities,
    std::size_t n,
    double tau,
    std::vector<uint8_t>& mask,
    bool& fallback_triggered
) {
    mask.assign(n, 0);
    int32_t count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (qualities[i] >= tau) {
            mask[i] = 1;
            ++count;
        }
    }
    if (count >= 1) {
        fallback_triggered = false;
        return count;
    }
    fallback_triggered = true;
    const int32_t top0 = deterministic_argmax_masked(qualities, nullptr, n);
    if (top0 >= 0) {
        mask[static_cast<std::size_t>(top0)] = 1;
        return 1;
    }
    return 0;
}

// Q-Cover Mode 1: Support-Gated Farthest-Point Packing inside M_tau = {q >= tau}.
// When `unweighted_mode == true`, executes Pure Unweighted Gonzalez over full pool (negative control).
inline FpSelectionOutput support_gated_fp_core(
    const double* embeddings,
    const double* qualities,
    std::size_t n,
    std::size_t d,
    std::size_t k,
    double tau,
    MetricKind metric,
    bool unweighted_mode,
    int32_t explicit_seed_idx,
    bool force_scalar
) {
    FpSelectionOutput out;
    if (n == 0 || d == 0 || k == 0 || k > n) {
        return out;
    }
    out.used_avx512 = kCompiledWithAvx512 && !force_scalar;

    SoAMatrix soa;
    soa.build_from_row_major(embeddings, n, d, metric == MetricKind::Angular);

    std::vector<uint8_t> support_mask;
    if (unweighted_mode) {
        support_mask.assign(n, 1);
        out.support_size = static_cast<int32_t>(n);
        out.fallback_triggered = false;
    } else {
        out.support_size = build_support_mask(qualities, n, tau, support_mask, out.fallback_triggered);
    }

    int32_t first = -1;
    if (unweighted_mode && explicit_seed_idx >= 0 && static_cast<std::size_t>(explicit_seed_idx) < n) {
        first = explicit_seed_idx;
    } else {
        first = deterministic_argmax_masked(qualities, support_mask.data(), n);
    }

    out.indices.reserve(k);
    out.indices.push_back(first);

    std::vector<uint8_t> chosen(n, 0);
    chosen[static_cast<std::size_t>(first)] = 1;

    AlignedBuffer64 tmp_metric(soa.n_pad);
    AlignedBuffer64 best_tracker(soa.n_pad);  // Angular: max_dot; Euclidean: min_sq_dist
    std::vector<double> center_buf(d);
    soa.extract_row(static_cast<std::size_t>(first), center_buf);

    if (metric == MetricKind::Angular) {
        soa_dot_all(soa, center_buf.data(), best_tracker.data(), force_scalar);
        for (std::size_t i = 0; i < n; ++i) {
            best_tracker[i] = clamp_unit(best_tracker[i]);
        }
    } else {
        soa_sq_dist_all(soa, center_buf.data(), best_tracker.data(), force_scalar);
    }

    const std::size_t fp_steps = std::min(k, static_cast<std::size_t>(out.support_size));
    std::vector<uint8_t> eligible(n, 0);

    for (std::size_t step = 1; step < fp_steps; ++step) {
        for (std::size_t i = 0; i < n; ++i) {
            eligible[i] = (support_mask[i] && !chosen[i]) ? 1 : 0;
        }
        int32_t nxt = -1;
        if (metric == MetricKind::Angular) {
            // Maximizing arccos(max_dot) is strictly equivalent to minimizing max_dot!
            nxt = deterministic_argmin_masked(best_tracker.data(), eligible.data(), n);
        } else {
            nxt = deterministic_argmax_masked(best_tracker.data(), eligible.data(), n);
        }
        if (nxt < 0) break;
        out.indices.push_back(nxt);
        chosen[static_cast<std::size_t>(nxt)] = 1;

        soa.extract_row(static_cast<std::size_t>(nxt), center_buf);
        if (metric == MetricKind::Angular) {
            soa_dot_all(soa, center_buf.data(), tmp_metric.data(), force_scalar);
#if defined(__AVX512F__)
            if (!force_scalar) {
                const __m512d vone = _mm512_set1_pd(1.0);
                const __m512d vmone = _mm512_set1_pd(-1.0);
                for (std::size_t i = 0; i < soa.n_pad; i += 8) {
                    __m512d cur = _mm512_load_pd(best_tracker.data() + i);
                    __m512d nd = _mm512_load_pd(tmp_metric.data() + i);
                    nd = _mm512_min_pd(vone, _mm512_max_pd(vmone, nd));
                    _mm512_store_pd(best_tracker.data() + i, _mm512_max_pd(cur, nd));
                }
            } else
#endif
            {
                for (std::size_t i = 0; i < n; ++i) {
                    const double nd = clamp_unit(tmp_metric[i]);
                    if (nd > best_tracker[i]) best_tracker[i] = nd;
                }
            }
        } else {
            soa_sq_dist_all(soa, center_buf.data(), tmp_metric.data(), force_scalar);
#if defined(__AVX512F__)
            if (!force_scalar) {
                for (std::size_t i = 0; i < soa.n_pad; i += 8) {
                    __m512d cur = _mm512_load_pd(best_tracker.data() + i);
                    __m512d nd = _mm512_load_pd(tmp_metric.data() + i);
                    _mm512_store_pd(best_tracker.data() + i, _mm512_min_pd(cur, nd));
                }
            } else
#endif
            {
                for (std::size_t i = 0; i < n; ++i) {
                    if (tmp_metric[i] < best_tracker[i]) best_tracker[i] = tmp_metric[i];
                }
            }
        }
    }

    // Pad remaining slots strictly by highest remaining quality (lowest index breaks ties).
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
                soa.extract_row(static_cast<std::size_t>(idx), center_buf);
                if (metric == MetricKind::Angular) {
                    soa_dot_all(soa, center_buf.data(), tmp_metric.data(), force_scalar);
                    for (std::size_t i = 0; i < n; ++i) {
                        const double nd = clamp_unit(tmp_metric[i]);
                        if (nd > best_tracker[i]) best_tracker[i] = nd;
                    }
                } else {
                    soa_sq_dist_all(soa, center_buf.data(), tmp_metric.data(), force_scalar);
                    for (std::size_t i = 0; i < n; ++i) {
                        if (tmp_metric[i] < best_tracker[i]) best_tracker[i] = tmp_metric[i];
                    }
                }
                if (out.indices.size() == k) break;
            }
        }
    }

    // Compute exact covering radii (plausible {q >= tau} and full pool) and trash count.
    double max_rad_plaus = 0.0;
    double max_rad_all = 0.0;
    bool has_plaus = false;
    for (std::size_t i = 0; i < n; ++i) {
        const double dist_i = (metric == MetricKind::Angular)
                                  ? std::acos(clamp_unit(best_tracker[i]))
                                  : std::sqrt(std::max(0.0, best_tracker[i]));
        if (dist_i > max_rad_all) max_rad_all = dist_i;
        if (qualities[i] >= tau) {
            has_plaus = true;
            if (dist_i > max_rad_plaus) max_rad_plaus = dist_i;
        }
    }
    out.covering_radius_plausible = has_plaus ? max_rad_plaus : 0.0;
    out.covering_radius_all = max_rad_all;
    int32_t trash = 0;
    for (int32_t idx : out.indices) {
        if (qualities[idx] < tau) ++trash;
    }
    out.trash_count = trash;
    return out;
}

}  // namespace cover_ttc

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif

#endif  // COVER_TTC_METRIC_FP_HPP
