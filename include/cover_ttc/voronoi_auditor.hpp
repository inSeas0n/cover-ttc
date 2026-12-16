// Cover-TTC Header-Only C++20 Engine: Stereological Spherical Voronoi-Hole Auditor (Theorem T4).
// Deterministic SplitMix64 Haar-uniform probes + antipodes + projected spherical minimax ascent
// with AVX-512 / scalar SoA max-dot scanning to uncover deepest uncovered spherical caps.
// License: MIT (Copyright 2026 Jordan D. Endres)

#ifndef COVER_TTC_VORONOI_AUDITOR_HPP
#define COVER_TTC_VORONOI_AUDITOR_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "metric_fp.hpp"

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

namespace cover_ttc {

struct VoronoiHoleResult {
    double max_covering_radius_rad = 0.0;
    std::vector<double> hole_radii_rad;     // length <= top_k
    std::vector<double> hole_directions;    // flattened (n_holes x dim)
    std::vector<int32_t> nearest_indices;   // flattened (n_holes x 1: closest item per hole)
    bool used_avx512 = false;
};

namespace detail {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double next_open01() noexcept {
        // Uniform in (0, 1) using top 53 bits.
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    double next_normal() noexcept {
        const double u1 = next_open01();
        const double u2 = next_open01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }
};

// Return (max_dot, argmax_idx) of `probe` against all rows in `pts_soa`.
inline std::pair<double, int32_t> max_dot_and_nn(
    const SoAMatrix& pts_soa,
    const double* probe,
    AlignedBuffer64& dots_buf,
    bool force_scalar
) {
    soa_dot_all(pts_soa, probe, dots_buf.data(), force_scalar);
    double best_dot = -2.0;
    int32_t best_idx = 0;
    for (std::size_t i = 0; i < pts_soa.n_rows; ++i) {
        const double v = clamp_unit(dots_buf[i]);
        if (v > best_dot) {
            best_dot = v;
            best_idx = static_cast<int32_t>(i);
        }
    }
    return {best_dot, best_idx};
}

}  // namespace detail

// Discover empirical covering radius and top_k separated deepest Voronoi holes on S^(d-1).
// Combines antipodes, deterministic Haar-uniform probes, and projected spherical minimax ascent.
inline VoronoiHoleResult audit_voronoi_holes_core(
    const double* points,
    std::size_t n_pts,
    std::size_t d,
    std::size_t top_k,
    std::size_t n_random_probes,
    uint64_t seed,
    double min_sep_rad,
    bool force_scalar
) {
    VoronoiHoleResult out;
    if (n_pts == 0 || d < 2 || top_k == 0) return out;
    out.used_avx512 = kCompiledWithAvx512 && !force_scalar;

    SoAMatrix pts_soa;
    pts_soa.build_from_row_major(points, n_pts, d, true);

    const std::size_t n_antipodes = std::min<std::size_t>(n_pts, 1024);
    const std::size_t total_init = n_antipodes + n_random_probes;
    std::vector<double> cand_dirs(total_init * d, 0.0);

    // 1. Antipodal directions of points.
    std::vector<double> row_buf(d);
    for (std::size_t i = 0; i < n_antipodes; ++i) {
        pts_soa.extract_row(i, row_buf);
        for (std::size_t j = 0; j < d; ++j) {
            cand_dirs[i * d + j] = -row_buf[j];
        }
    }

    // 2. Deterministic Haar-uniform spherical probes.
    detail::SplitMix64 rng(seed ^ 0x243f6a8885a308d3ULL);
    for (std::size_t p = 0; p < n_random_probes; ++p) {
        double* dst = cand_dirs.data() + (n_antipodes + p) * d;
        double sq = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double g = rng.next_normal();
            dst[j] = g;
            sq += g * g;
        }
        const double inv = (sq > kEps * kEps) ? (1.0 / std::sqrt(sq)) : 0.0;
        if (inv > 0.0) {
            for (std::size_t j = 0; j < d; ++j) dst[j] *= inv;
        } else {
            dst[0] = 1.0;
        }
    }

    // Evaluate max_dot for every probe.
    AlignedBuffer64 dots_buf(pts_soa.n_pad);
    std::vector<double> max_dots(total_init, 1.0);
    std::vector<int32_t> nn_ids(total_init, 0);
    for (std::size_t c = 0; c < total_init; ++c) {
        const auto [md, nn] =
            detail::max_dot_and_nn(pts_soa, cand_dirs.data() + c * d, dots_buf, force_scalar);
        max_dots[c] = md;
        nn_ids[c] = nn;
    }

    // 3. Projected spherical minimax ascent on top-32 deepest probe seeds (smallest max_dot).
    std::vector<std::size_t> seed_order(total_init);
    std::iota(seed_order.begin(), seed_order.end(), 0);
    const std::size_t n_refine = std::min<std::size_t>(32, total_init);
    std::partial_sort(
        seed_order.begin(),
        seed_order.begin() + static_cast<std::ptrdiff_t>(n_refine),
        seed_order.end(),
        [&](std::size_t a, std::size_t b) {
            if (max_dots[a] != max_dots[b]) return max_dots[a] < max_dots[b];
            return a < b;
        }
    );

    const std::size_t total_all = total_init + n_refine;
    cand_dirs.resize(total_all * d);
    max_dots.resize(total_all);
    nn_ids.resize(total_all);

    std::vector<double> cur(d), cand_v(d), nn_vec(d), grad(d);
    for (std::size_t r = 0; r < n_refine; ++r) {
        const std::size_t src_idx = seed_order[r];
        std::copy_n(cand_dirs.data() + src_idx * d, d, cur.data());
        double cur_md = max_dots[src_idx];
        int32_t cur_nn = nn_ids[src_idx];

        double step_size = 0.25;
        for (int iter = 0; iter < 25; ++iter) {
            pts_soa.extract_row(static_cast<std::size_t>(cur_nn), nn_vec);
            double proj = 0.0;
            for (std::size_t j = 0; j < d; ++j) proj += cur[j] * nn_vec[j];
            double g2 = 0.0;
            for (std::size_t j = 0; j < d; ++j) {
                grad[j] = -(nn_vec[j] - proj * cur[j]);
                g2 += grad[j] * grad[j];
            }
            if (g2 > 1e-24) {
                const double inv_g = 1.0 / std::sqrt(g2);
                double cn2 = 0.0;
                for (std::size_t j = 0; j < d; ++j) {
                    cand_v[j] = cur[j] + step_size * grad[j] * inv_g;
                    cn2 += cand_v[j] * cand_v[j];
                }
                const double inv_c = 1.0 / std::max(std::sqrt(cn2), kEps);
                for (std::size_t j = 0; j < d; ++j) cand_v[j] *= inv_c;
                const auto [md_new, nn_new] =
                    detail::max_dot_and_nn(pts_soa, cand_v.data(), dots_buf, force_scalar);
                if (md_new < cur_md) {
                    cur.swap(cand_v);
                    cur_md = md_new;
                    cur_nn = nn_new;
                }
            }
            step_size *= 0.85;
        }
        std::copy_n(cur.data(), d, cand_dirs.data() + (total_init + r) * d);
        max_dots[total_init + r] = cur_md;
        nn_ids[total_init + r] = cur_nn;
    }

    // Sort all probes by descending covering angle (ascending max_dot).
    std::vector<std::size_t> order(total_all);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return max_dots[a] < max_dots[b];
    });

    out.max_covering_radius_rad = std::acos(clamp_unit(max_dots[order[0]]));

    // Select top_k mutually separated Voronoi holes.
    const double max_sep_dot = std::cos(min_sep_rad);
    for (std::size_t idx : order) {
        const double* dv = cand_dirs.data() + idx * d;
        bool too_close = false;
        const std::size_t chosen_cnt = out.hole_radii_rad.size();
        for (std::size_t prev = 0; prev < chosen_cnt; ++prev) {
            const double* pv = out.hole_directions.data() + prev * d;
            double dp = 0.0;
            for (std::size_t j = 0; j < d; ++j) dp += dv[j] * pv[j];
            if (dp > max_sep_dot) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;
        out.hole_radii_rad.push_back(std::acos(clamp_unit(max_dots[idx])));
        out.nearest_indices.push_back(nn_ids[idx]);
        for (std::size_t j = 0; j < d; ++j) out.hole_directions.push_back(dv[j]);
        if (out.hole_radii_rad.size() >= top_k) break;
    }
    return out;
}

}  // namespace cover_ttc

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif

#endif  // COVER_TTC_VORONOI_AUDITOR_HPP
