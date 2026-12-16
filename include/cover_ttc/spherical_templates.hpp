// Cover-TTC Header-Only C++20 Engine: Certified S^3/S^4/S^5 Spherical Template Steering.
// Exact O(D) Householder alignment + Jonker-Volgenant / Hungarian O(n_rows^2 * n_cols)
// optimal linear sum assignment (zero external dependencies).
// License: MIT (Copyright 2026 Jordan D. Endres)

#ifndef COVER_TTC_SPHERICAL_TEMPLATES_HPP
#define COVER_TTC_SPHERICAL_TEMPLATES_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "metric_fp.hpp"

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

namespace cover_ttc {

// Apply Householder reflection H in O(D) mapping unit vector `src` onto unit vector `dst`
// to every row of `template_pts` (`n_tpl x d`).
inline void householder_steer_template(
    const double* template_pts,
    std::size_t n_tpl,
    std::size_t d,
    const double* dst_anchor,
    std::vector<double>& steered_out
) {
    steered_out.assign(n_tpl * d, 0.0);
    if (n_tpl == 0 || d == 0) return;

    std::vector<double> s(d), t(d), v(d);
    double sn2 = 0.0, tn2 = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
        sn2 += template_pts[j] * template_pts[j];
        tn2 += dst_anchor[j] * dst_anchor[j];
    }
    const double sn = std::max(std::sqrt(sn2), kEps);
    const double tn = std::max(std::sqrt(tn2), kEps);
    double vn2 = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
        s[j] = template_pts[j] / sn;
        t[j] = dst_anchor[j] / tn;
        v[j] = s[j] - t[j];
        vn2 += v[j] * v[j];
    }
    const double vn = std::sqrt(vn2);
    const bool identity = (vn <= 1e-12);
    if (!identity) {
        for (std::size_t j = 0; j < d; ++j) v[j] /= vn;
    }

    for (std::size_t i = 0; i < n_tpl; ++i) {
        const double* row = template_pts + i * d;
        double* dst = steered_out.data() + i * d;
        double rv = 0.0;
        if (!identity) {
            for (std::size_t j = 0; j < d; ++j) rv += row[j] * v[j];
        }
        double norm2 = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double val = identity ? row[j] : (row[j] - 2.0 * rv * v[j]);
            dst[j] = val;
            norm2 += val * val;
        }
        const double norm = std::sqrt(norm2);
        if (norm > kEps) {
            const double inv = 1.0 / norm;
            for (std::size_t j = 0; j < d; ++j) dst[j] *= inv;
        } else {
            dst[0] = 1.0;
            for (std::size_t j = 1; j < d; ++j) dst[j] = 0.0;
        }
    }
}

// Exact Hungarian algorithm for rectangular cost matrix `cost` (`n_rows x n_cols`, n_rows <= n_cols).
// Returns vector of length `n_rows` containing distinct assigned column indices in [0, n_cols).
inline std::vector<int32_t> linear_sum_assignment_min(
    const double* cost,
    std::size_t n_rows,
    std::size_t n_cols
) {
    std::vector<int32_t> result(n_rows, -1);
    if (n_rows == 0 || n_cols == 0 || n_rows > n_cols) return result;

    // 1-indexed Kuhn-Munkres (O(n_rows^2 * n_cols)) with deterministic lowest-column scans.
    const std::size_t nr = n_rows;
    const std::size_t nc = n_cols;
    std::vector<double> u(nr + 1, 0.0);
    std::vector<double> v(nc + 1, 0.0);
    std::vector<std::size_t> p(nc + 1, 0);
    std::vector<std::size_t> way(nc + 1, 0);

    for (std::size_t i = 1; i <= nr; ++i) {
        p[0] = i;
        std::size_t j0 = 0;
        std::vector<double> minv(nc + 1, std::numeric_limits<double>::infinity());
        std::vector<uint8_t> used(nc + 1, 0);
        do {
            used[j0] = 1;
            const std::size_t i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            std::size_t j1 = 0;
            const double* row_cost = cost + (i0 - 1) * nc;
            for (std::size_t j = 1; j <= nc; ++j) {
                if (used[j]) continue;
                const double cur = row_cost[j - 1] - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (std::size_t j = 0; j <= nc; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            const std::size_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    for (std::size_t j = 1; j <= nc; ++j) {
        if (p[j] > 0 && p[j] <= nr) {
            result[p[j] - 1] = static_cast<int32_t>(j - 1);
        }
    }
    return result;
}

// Match steered certified template vertices (`n_tpl x d`) onto projected candidate points (`n_cand x d`)
// inside plausible support `{q >= tau}`, minimizing `arccos(<tpl, cand>) - quality_tie_weight * q_norm`.
inline std::vector<int32_t> match_certified_template_projected(
    const double* proj_embeddings,
    const double* qualities,
    std::size_t n_cand,
    std::size_t d,
    const double* template_pts,
    std::size_t n_tpl,
    std::size_t k,
    double tau,
    double quality_tie_weight,
    bool force_scalar
) {
    std::vector<int32_t> selected;
    if (n_cand == 0 || d == 0 || n_tpl == 0 || k == 0 || k > n_cand) return selected;

    // Normalize projected embeddings & select plausible support.
    SoAMatrix proj_soa;
    proj_soa.build_from_row_major(proj_embeddings, n_cand, d, true);

    std::vector<uint8_t> support_mask;
    bool fb = false;
    build_support_mask(qualities, n_cand, tau, support_mask, fb);
    std::vector<int32_t> plaus_idx;
    for (std::size_t i = 0; i < n_cand; ++i) {
        if (support_mask[i]) plaus_idx.push_back(static_cast<int32_t>(i));
    }

    // Align template[0] onto the highest-quality plausible anchor.
    const int32_t anchor = deterministic_argmax_masked(qualities, support_mask.data(), n_cand);
    std::vector<double> anchor_vec(d);
    proj_soa.extract_row(static_cast<std::size_t>(anchor), anchor_vec);

    std::vector<double> steered;
    householder_steer_template(template_pts, n_tpl, d, anchor_vec.data(), steered);

    const std::size_t n_match = std::min({k, plaus_idx.size(), n_tpl});
    double q_min = qualities[plaus_idx[0]];
    double q_max = qualities[plaus_idx[0]];
    for (int32_t idx : plaus_idx) {
        if (qualities[idx] < q_min) q_min = qualities[idx];
        if (qualities[idx] > q_max) q_max = qualities[idx];
    }
    const double q_span = std::max(q_max - q_min, kEps);

    std::vector<double> cost(n_match * plaus_idx.size(), 0.0);
    AlignedBuffer64 dots(proj_soa.n_pad);
    for (std::size_t r = 0; r < n_match; ++r) {
        soa_dot_all(proj_soa, steered.data() + r * d, dots.data(), force_scalar);
        for (std::size_t c = 0; c < plaus_idx.size(); ++c) {
            const int32_t ci = plaus_idx[c];
            const double ang = std::acos(clamp_unit(dots[static_cast<std::size_t>(ci)]));
            const double q_norm = (qualities[ci] - q_min) / q_span;
            cost[r * plaus_idx.size() + c] = ang - quality_tie_weight * q_norm;
        }
    }

    const std::vector<int32_t> col_ind =
        linear_sum_assignment_min(cost.data(), n_match, plaus_idx.size());
    std::vector<uint8_t> chosen(n_cand, 0);
    selected.reserve(k);
    for (int32_t c : col_ind) {
        if (c >= 0) {
            const int32_t ci = plaus_idx[static_cast<std::size_t>(c)];
            selected.push_back(ci);
            chosen[static_cast<std::size_t>(ci)] = 1;
        }
    }

    // Pad deterministically if n_match < k (highest remaining quality, lowest index tie-break).
    if (selected.size() < k) {
        std::vector<int32_t> order(n_cand);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return qualities[a] > qualities[b];
        });
        for (int32_t idx : order) {
            if (!chosen[static_cast<std::size_t>(idx)]) {
                selected.push_back(idx);
                chosen[static_cast<std::size_t>(idx)] = 1;
                if (selected.size() == k) break;
            }
        }
    }
    return selected;
}

}  // namespace cover_ttc

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif

#endif  // COVER_TTC_SPHERICAL_TEMPLATES_HPP
