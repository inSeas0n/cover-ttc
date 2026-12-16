// Cover-TTC Thin extern "C" Shared Library Bridge (Windows MSVC AVX-512 & Linux POSIX g++).
// License: MIT (Copyright 2026 Jordan D. Endres)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <vector>

#include "cover_ttc/celf_qcover.hpp"
#include "cover_ttc/metric_fp.hpp"
#include "cover_ttc/spherical_templates.hpp"
#include "cover_ttc/voronoi_auditor.hpp"

#if defined(_WIN32)
#define COVER_TTC_API extern "C" __declspec(dllexport)
#else
#define COVER_TTC_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

inline bool has_nonfinite(const double* ptr, std::size_t count) noexcept {
    if (!ptr) return true;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ptr[i])) return true;
    }
    return false;
}

}  // namespace

COVER_TTC_API int32_t cover_ttc_abi_version(void) {
    return 100;
}

COVER_TTC_API int32_t cover_ttc_isa_level(void) {
    return cover_ttc::kCompiledWithAvx512 ? 1 : 0;
}

// Returns 0 on success, negative error code on invalid arguments or exception.
COVER_TTC_API int32_t cover_ttc_support_gated_fp(
    const double* embeddings,
    const double* qualities,
    int32_t n,
    int32_t d,
    int32_t k,
    double tau,
    int32_t metric_kind,
    int32_t unweighted_mode,
    int32_t explicit_seed_idx,
    int32_t force_scalar,
    int32_t* out_indices,
    double* out_cov_plausible,
    double* out_cov_all,
    int32_t* out_trash_count,
    int32_t* out_support_size,
    int32_t* out_fallback,
    int32_t* out_used_avx512
) {
    try {
        if (n <= 0 || d <= 0 || k <= 0 || k > n || !embeddings || !qualities || !out_indices) {
            return -1;
        }
        const std::size_t sn = static_cast<std::size_t>(n);
        const std::size_t sd = static_cast<std::size_t>(d);
        if (has_nonfinite(embeddings, sn * sd) || has_nonfinite(qualities, sn) ||
            !std::isfinite(tau)) {
            return -2;
        }
        const auto metric =
            (metric_kind == 1) ? cover_ttc::MetricKind::Euclidean : cover_ttc::MetricKind::Angular;
        auto res = cover_ttc::support_gated_fp_core(
            embeddings,
            qualities,
            sn,
            sd,
            static_cast<std::size_t>(k),
            tau,
            metric,
            unweighted_mode != 0,
            explicit_seed_idx,
            force_scalar != 0
        );
        if (res.indices.size() != static_cast<std::size_t>(k)) return -3;
        std::memcpy(out_indices, res.indices.data(), static_cast<std::size_t>(k) * sizeof(int32_t));
        if (out_cov_plausible) *out_cov_plausible = res.covering_radius_plausible;
        if (out_cov_all) *out_cov_all = res.covering_radius_all;
        if (out_trash_count) *out_trash_count = res.trash_count;
        if (out_support_size) *out_support_size = res.support_size;
        if (out_fallback) *out_fallback = res.fallback_triggered ? 1 : 0;
        if (out_used_avx512) *out_used_avx512 = res.used_avx512 ? 1 : 0;
        return 0;
    } catch (const std::exception&) {
        return -99;
    }
}

COVER_TTC_API int32_t cover_ttc_celf_qcover(
    const double* embeddings,
    const double* qualities,
    int32_t n,
    int32_t d,
    int32_t k,
    double sigma,
    double tau,
    double weight_power,
    int32_t metric_kind,
    int32_t naive_mode,
    int32_t force_scalar,
    const double* targets,
    const double* target_weights,
    int32_t n_targets,
    int32_t* out_indices,
    double* out_objective,
    double* out_cov_plausible,
    double* out_cov_all,
    int32_t* out_trash_count,
    int32_t* out_support_size,
    int64_t* out_n_evals,
    int64_t* out_naive_evals,
    int32_t* out_fallback,
    int32_t* out_used_avx512
) {
    try {
        if (n <= 0 || d <= 0 || k <= 0 || k > n || !embeddings || !qualities || !out_indices) {
            return -1;
        }
        if (!std::isfinite(sigma) || sigma <= 0.0 || !std::isfinite(weight_power) ||
            weight_power <= 0.0 || !std::isfinite(tau)) {
            return -2;
        }
        const std::size_t sn = static_cast<std::size_t>(n);
        const std::size_t sd = static_cast<std::size_t>(d);
        if (has_nonfinite(embeddings, sn * sd) || has_nonfinite(qualities, sn)) {
            return -2;
        }
        const std::size_t snt = (n_targets > 0) ? static_cast<std::size_t>(n_targets) : 0;
        if (snt > 0) {
            if (!targets || !target_weights || has_nonfinite(targets, snt * sd) ||
                has_nonfinite(target_weights, snt)) {
                return -2;
            }
        }
        const auto metric =
            (metric_kind == 1) ? cover_ttc::MetricKind::Euclidean : cover_ttc::MetricKind::Angular;
        auto res = cover_ttc::celf_qcover_core(
            embeddings,
            qualities,
            sn,
            sd,
            static_cast<std::size_t>(k),
            sigma,
            tau,
            weight_power,
            metric,
            naive_mode != 0,
            force_scalar != 0,
            snt > 0 ? targets : nullptr,
            snt > 0 ? target_weights : nullptr,
            snt
        );
        if (res.indices.size() != static_cast<std::size_t>(k)) return -3;
        std::memcpy(out_indices, res.indices.data(), static_cast<std::size_t>(k) * sizeof(int32_t));
        if (out_objective) *out_objective = res.objective_value;
        if (out_cov_plausible) *out_cov_plausible = res.covering_radius_plausible;
        if (out_cov_all) *out_cov_all = res.covering_radius_all;
        if (out_trash_count) *out_trash_count = res.trash_count;
        if (out_support_size) *out_support_size = res.support_size;
        if (out_n_evals) *out_n_evals = res.n_gain_evals;
        if (out_naive_evals) *out_naive_evals = res.naive_gain_evals;
        if (out_fallback) *out_fallback = res.fallback_triggered ? 1 : 0;
        if (out_used_avx512) *out_used_avx512 = res.used_avx512 ? 1 : 0;
        return 0;
    } catch (const std::exception&) {
        return -99;
    }
}

COVER_TTC_API int32_t cover_ttc_template_match(
    const double* proj_embeddings,
    const double* qualities,
    int32_t n_cand,
    int32_t d,
    const double* template_pts,
    int32_t n_tpl,
    int32_t k,
    double tau,
    double quality_tie_weight,
    int32_t force_scalar,
    int32_t* out_indices
) {
    try {
        if (n_cand <= 0 || d <= 0 || n_tpl <= 0 || k <= 0 || k > n_cand || !proj_embeddings ||
            !qualities || !template_pts || !out_indices) {
            return -1;
        }
        const std::size_t sn = static_cast<std::size_t>(n_cand);
        const std::size_t sd = static_cast<std::size_t>(d);
        const std::size_t st = static_cast<std::size_t>(n_tpl);
        if (has_nonfinite(proj_embeddings, sn * sd) || has_nonfinite(qualities, sn) ||
            has_nonfinite(template_pts, st * sd) || !std::isfinite(tau) ||
            !std::isfinite(quality_tie_weight)) {
            return -2;
        }
        auto sel = cover_ttc::match_certified_template_projected(
            proj_embeddings,
            qualities,
            sn,
            sd,
            template_pts,
            st,
            static_cast<std::size_t>(k),
            tau,
            quality_tie_weight,
            force_scalar != 0
        );
        if (sel.size() != static_cast<std::size_t>(k)) return -3;
        std::memcpy(out_indices, sel.data(), static_cast<std::size_t>(k) * sizeof(int32_t));
        return 0;
    } catch (const std::exception&) {
        return -99;
    }
}

COVER_TTC_API int32_t cover_ttc_voronoi_holes(
    const double* points,
    int32_t n_pts,
    int32_t d,
    int32_t top_k,
    int32_t n_random_probes,
    uint64_t seed,
    double min_sep_rad,
    int32_t force_scalar,
    double* out_max_radius_rad,
    int32_t* out_n_holes,
    double* out_hole_radii_rad,
    double* out_hole_directions,
    int32_t* out_nearest_indices,
    int32_t* out_used_avx512
) {
    try {
        if (n_pts <= 0 || d < 2 || top_k <= 0 || n_random_probes < 0 || !points ||
            !out_max_radius_rad || !out_n_holes || !out_hole_radii_rad || !out_hole_directions ||
            !out_nearest_indices) {
            return -1;
        }
        const std::size_t sn = static_cast<std::size_t>(n_pts);
        const std::size_t sd = static_cast<std::size_t>(d);
        if (has_nonfinite(points, sn * sd) || !std::isfinite(min_sep_rad)) {
            return -2;
        }
        auto res = cover_ttc::audit_voronoi_holes_core(
            points,
            sn,
            sd,
            static_cast<std::size_t>(top_k),
            static_cast<std::size_t>(n_random_probes),
            seed,
            min_sep_rad,
            force_scalar != 0
        );
        const std::size_t nh = res.hole_radii_rad.size();
        *out_max_radius_rad = res.max_covering_radius_rad;
        *out_n_holes = static_cast<int32_t>(nh);
        if (nh > 0) {
            std::memcpy(out_hole_radii_rad, res.hole_radii_rad.data(), nh * sizeof(double));
            std::memcpy(out_hole_directions, res.hole_directions.data(), nh * sd * sizeof(double));
            std::memcpy(out_nearest_indices, res.nearest_indices.data(), nh * sizeof(int32_t));
        }
        if (out_used_avx512) *out_used_avx512 = res.used_avx512 ? 1 : 0;
        return 0;
    } catch (const std::exception&) {
        return -99;
    }
}
