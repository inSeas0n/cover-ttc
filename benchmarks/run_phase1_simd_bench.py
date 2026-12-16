"""Phase 1a C++20 AVX-512/POSIX SIMD Parity & CELF Speedup Benchmark (0 B GPU).

Proves and logs to `results/phase1/phase1_simd_bench.json`:
1. 0 selected-index mismatches scalar vs AVX-512 across 100,000 candidates
   (both Support-Gated FP and target-set CELF Q-Cover).
2. >= 15x wall-time speedup of C++20 AVX-512 CELF vs naive greedy (with 0 index mismatches
   against C++ scalar naive, C++ scalar CELF, and Python reference).
3. Exact scalar vs AVX-512 parity on Certified Template Matching and Voronoi-Hole Auditing.
4. Strict 0 B GPU telemetry (`CUDA_VISIBLE_DEVICES='-1'`, Ollama `size_vram == 0`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from cover_ttc.algorithms import (
    celf_qcover,
    load_certified_spherical_template,
    naive_submodular_qcover,
    normalize_rows,
    support_gated_fp,
)
from cover_ttc.blindspot_audit import check_ollama_zero_vram
from cover_ttc.native_bridge import (
    native_celf_qcover,
    native_info,
    native_support_gated_fp,
    native_template_match,
    native_voronoi_holes,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_OUT: Path = REPO_ROOT / "results" / "phase1" / "phase1_simd_bench.json"


def make_multibasin_pool(
    n: int,
    d: int,
    *,
    n_modes: int = 16,
    seed: int = 20261216,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic multi-basin + 10% trash-outlier pool mirroring LLM rollout geometry."""
    rng = np.random.default_rng(seed)
    centers = normalize_rows(rng.normal(size=(n_modes, d)))
    weights = np.array([1.0 / ((m + 1) ** 1.35) for m in range(n_modes)], dtype=np.float64)
    weights /= float(np.sum(weights))
    n_trash = int(0.10 * n)
    n_plaus = n - n_trash
    modes = rng.choice(n_modes, size=n_plaus, p=weights)
    x_plaus = centers[modes] + 0.14 * rng.normal(size=(n_plaus, d))
    q_plaus = np.clip(0.85 - 0.04 * modes + 0.04 * rng.normal(size=n_plaus), 0.35, 0.99)
    x_trash = -centers[0] + 1.5 * rng.normal(size=(n_trash, d))
    q_trash = rng.uniform(0.0, 0.08, size=n_trash)
    x = normalize_rows(np.vstack([x_plaus, x_trash]))
    q = np.concatenate([q_plaus, q_trash])
    perm = rng.permutation(n)
    return np.ascontiguousarray(x[perm], dtype=np.float64), np.ascontiguousarray(
        q[perm], dtype=np.float64
    )


def run_simd_benchmark(
    *,
    n_large: int = 100_000,
    dim: int = 64,
    k_large: int = 16,
    n_celf: int = 2048,
    k_celf: int = 32,
    repeats: int = 5,
    seed: int = 20261216,
) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    pre_vram = check_ollama_zero_vram()
    if not pre_vram["zero_vram_ok"]:
        msg = f"H1 Violation: pre-run Ollama size_vram={pre_vram['size_vram']} != 0"
        raise RuntimeError(msg)

    info = native_info()
    if not info.get("available"):
        msg = f"Native C++20 engine must be compiled for Phase 1a benchmark: {info}"
        raise RuntimeError(msg)

    # 1. Exact cross-language parity check (N=512, Python vs C++ AVX-512 vs C++ Scalar vs Naive)
    x_512, q_512 = make_multibasin_pool(512, dim, seed=seed)
    py_fp = support_gated_fp(x_512, q_512, 16, tau=0.30)
    nat_fp_avx = native_support_gated_fp(x_512, q_512, 16, tau=0.30, require_native=True)
    nat_fp_sc = native_support_gated_fp(
        x_512, q_512, 16, tau=0.30, force_scalar=True, require_native=True
    )
    py_celf = celf_qcover(x_512, q_512, 16, sigma=0.45, tau=0.30)
    nat_celf_avx = native_celf_qcover(x_512, q_512, 16, sigma=0.45, tau=0.30, require_native=True)
    nat_celf_sc = native_celf_qcover(
        x_512, q_512, 16, sigma=0.45, tau=0.30, force_scalar=True, require_native=True
    )
    nat_naive_sc = native_celf_qcover(
        x_512,
        q_512,
        16,
        sigma=0.45,
        tau=0.30,
        naive_mode=True,
        force_scalar=True,
        require_native=True,
    )

    cross_lang_mismatches = {
        "fp_py_vs_native_avx": sum(
            int(a != b) for a, b in zip(py_fp.indices, nat_fp_avx.indices, strict=True)
        ),
        "fp_native_avx_vs_scalar": sum(
            int(a != b) for a, b in zip(nat_fp_avx.indices, nat_fp_sc.indices, strict=True)
        ),
        "celf_py_vs_native_avx": sum(
            int(a != b) for a, b in zip(py_celf.indices, nat_celf_avx.indices, strict=True)
        ),
        "celf_native_avx_vs_scalar": sum(
            int(a != b) for a, b in zip(nat_celf_avx.indices, nat_celf_sc.indices, strict=True)
        ),
        "celf_native_avx_vs_naive": sum(
            int(a != b) for a, b in zip(nat_celf_avx.indices, nat_naive_sc.indices, strict=True)
        ),
    }

    # 2. 100,000-candidate Support-Gated FP parity & interleaved median-of-R timing
    x_100k, q_100k = make_multibasin_pool(n_large, dim, seed=seed + 1)
    fp_avx_times: list[float] = []
    fp_sc_times: list[float] = []
    fp_avx_res = None
    fp_sc_res = None
    # Warmup
    _ = native_support_gated_fp(x_100k, q_100k, k_large, tau=0.30, require_native=True)
    for _ in range(repeats):
        t0 = time.perf_counter()
        fp_avx_res = native_support_gated_fp(x_100k, q_100k, k_large, tau=0.30, require_native=True)
        fp_avx_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        fp_sc_res = native_support_gated_fp(
            x_100k, q_100k, k_large, tau=0.30, force_scalar=True, require_native=True
        )
        fp_sc_times.append(time.perf_counter() - t0)

    assert fp_avx_res is not None and fp_sc_res is not None
    fp_100k_mismatches = sum(
        int(a != b) for a, b in zip(fp_avx_res.indices, fp_sc_res.indices, strict=True)
    )

    # 3. 100,000-candidate CELF Q-Cover against 256 stratified targets (0-mismatch parity!)
    tgt_idx = np.linspace(0, n_large - 1, 256, dtype=np.int64)
    tgts = np.ascontiguousarray(x_100k[tgt_idx], dtype=np.float64)
    tw = np.ascontiguousarray(np.where(q_100k[tgt_idx] >= 0.30, q_100k[tgt_idx], 0.0))
    t0 = time.perf_counter()
    c100_avx = native_celf_qcover(
        x_100k,
        q_100k,
        k_large,
        sigma=0.45,
        tau=0.30,
        targets=tgts,
        target_weights=tw,
        require_native=True,
    )
    t_c100_avx = time.perf_counter() - t0
    t0 = time.perf_counter()
    c100_sc = native_celf_qcover(
        x_100k,
        q_100k,
        k_large,
        sigma=0.45,
        tau=0.30,
        targets=tgts,
        target_weights=tw,
        force_scalar=True,
        require_native=True,
    )
    t_c100_sc = time.perf_counter() - t0
    celf_100k_mismatches = sum(
        int(a != b) for a, b in zip(c100_avx.indices, c100_sc.indices, strict=True)
    )

    # 4. Full self-coverage CELF AVX-512 vs C++ scalar naive & Python naive (N=2048, k=32)
    x_2k, q_2k = make_multibasin_pool(n_celf, dim, seed=seed + 2)
    # Warmup
    _ = native_celf_qcover(x_2k, q_2k, k_celf, sigma=0.45, tau=0.30, require_native=True)

    celf_avx_times: list[float] = []
    celf_sc_times: list[float] = []
    naive_sc_times: list[float] = []
    naive_py_times: list[float] = []
    c2_avx = None
    c2_sc = None
    c2_naive_sc = None
    c2_naive_py = None

    for r_idx in range(repeats):
        t0 = time.perf_counter()
        c2_avx = native_celf_qcover(x_2k, q_2k, k_celf, sigma=0.45, tau=0.30, require_native=True)
        celf_avx_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        c2_sc = native_celf_qcover(
            x_2k, q_2k, k_celf, sigma=0.45, tau=0.30, force_scalar=True, require_native=True
        )
        celf_sc_times.append(time.perf_counter() - t0)

        if r_idx < 3:
            t0 = time.perf_counter()
            c2_naive_sc = native_celf_qcover(
                x_2k,
                q_2k,
                k_celf,
                sigma=0.45,
                tau=0.30,
                naive_mode=True,
                force_scalar=True,
                require_native=True,
            )
            naive_sc_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            c2_naive_py = naive_submodular_qcover(x_2k, q_2k, k_celf, sigma=0.45, tau=0.30)
            naive_py_times.append(time.perf_counter() - t0)

    assert (
        c2_avx is not None
        and c2_sc is not None
        and c2_naive_sc is not None
        and c2_naive_py is not None
    )
    celf_2k_mismatches_sc = sum(
        int(a != b) for a, b in zip(c2_avx.indices, c2_sc.indices, strict=True)
    )
    celf_2k_mismatches_naive = sum(
        int(a != b) for a, b in zip(c2_avx.indices, c2_naive_sc.indices, strict=True)
    )
    celf_2k_mismatches_py = sum(
        int(a != b) for a, b in zip(c2_avx.indices, c2_naive_py.indices, strict=True)
    )

    # 5. Template Match & Voronoi Holes exact scalar vs AVX-512 parity
    tpl_s3, _ = load_certified_spherical_template(4, 16)
    proj_4 = normalize_rows(x_512[:, :4])
    tm_avx = native_template_match(proj_4, q_512, tpl_s3, 16, tau=0.30)
    tm_sc = native_template_match(proj_4, q_512, tpl_s3, 16, tau=0.30, force_scalar=True)
    tm_mismatches = sum(int(a != b) for a, b in zip(tm_avx, tm_sc, strict=True))

    vh_avx = native_voronoi_holes(proj_4, top_k=5, n_random_probes=8192, seed=seed)
    vh_sc = native_voronoi_holes(
        proj_4, top_k=5, n_random_probes=8192, seed=seed, force_scalar=True
    )
    vh_rad_diff = abs(
        float(vh_avx["max_covering_radius_rad"]) - float(vh_sc["max_covering_radius_rad"])
    )

    post_vram = check_ollama_zero_vram()
    if not post_vram["zero_vram_ok"]:
        msg = f"H1 Violation: post-run Ollama size_vram={post_vram['size_vram']} != 0"
        raise RuntimeError(msg)

    med_fp_avx_ms = statistics.median(fp_avx_times) * 1e3
    med_fp_sc_ms = statistics.median(fp_sc_times) * 1e3
    med_celf_avx_ms = statistics.median(celf_avx_times) * 1e3
    med_celf_sc_ms = statistics.median(celf_sc_times) * 1e3
    med_naive_sc_ms = statistics.median(naive_sc_times) * 1e3
    med_naive_py_ms = statistics.median(naive_py_times) * 1e3

    speedup_celf_vs_naive_cpp = med_naive_sc_ms / max(med_celf_avx_ms, 1e-9)
    speedup_celf_vs_naive_py = med_naive_py_ms / max(med_celf_avx_ms, 1e-9)
    speedup_celf_avx_vs_sc = med_celf_sc_ms / max(med_celf_avx_ms, 1e-9)

    gates_passed = (
        all(v == 0 for v in cross_lang_mismatches.values())
        and fp_100k_mismatches == 0
        and celf_100k_mismatches == 0
        and celf_2k_mismatches_sc == 0
        and celf_2k_mismatches_naive == 0
        and celf_2k_mismatches_py == 0
        and tm_mismatches == 0
        and vh_rad_diff <= 1e-15
        and speedup_celf_vs_naive_cpp >= 15.0
    )

    return {
        "schema_version": "cover_ttc_phase1_simd_bench_v1",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "native_info": info,
        "ollama_pre_vram": pre_vram,
        "ollama_post_vram": post_vram,
        "gates_passed": gates_passed,
        "cross_language_512_mismatches": cross_lang_mismatches,
        "fp_100k_parity": {
            "n_candidates": n_large,
            "dim": dim,
            "k": k_large,
            "repeats": repeats,
            "avx512_median_ms": med_fp_avx_ms,
            "scalar_median_ms": med_fp_sc_ms,
            "simd_speedup": med_fp_sc_ms / max(med_fp_avx_ms, 1e-9),
            "selected_index_mismatches": fp_100k_mismatches,
            "trash_count": fp_avx_res.trash_count,
            "covering_radius_plausible_deg": math.degrees(fp_avx_res.covering_radius_plausible),
        },
        "celf_100k_target_parity": {
            "n_candidates": n_large,
            "n_targets": 256,
            "dim": dim,
            "k": k_large,
            "avx512_ms": t_c100_avx * 1e3,
            "scalar_ms": t_c100_sc * 1e3,
            "simd_speedup": t_c100_sc / max(t_c100_avx, 1e-9),
            "selected_index_mismatches": celf_100k_mismatches,
            "n_gain_evals": int(c100_avx.diagnostics["n_gain_evals"]),
            "naive_gain_evals": int(c100_avx.diagnostics["naive_gain_evals"]),
            "celf_eval_ratio": float(c100_avx.diagnostics["celf_eval_ratio"]),
        },
        "celf_self_coverage_speedup": {
            "n_candidates": n_celf,
            "dim": dim,
            "k": k_celf,
            "repeats": repeats,
            "celf_avx512_median_ms": med_celf_avx_ms,
            "celf_scalar_median_ms": med_celf_sc_ms,
            "naive_scalar_median_ms": med_naive_sc_ms,
            "naive_numpy_median_ms": med_naive_py_ms,
            "speedup_celf_avx512_vs_naive_scalar": speedup_celf_vs_naive_cpp,
            "speedup_celf_avx512_vs_naive_numpy": speedup_celf_vs_naive_py,
            "speedup_celf_avx512_vs_celf_scalar": speedup_celf_avx_vs_sc,
            "mismatches_vs_celf_scalar": celf_2k_mismatches_sc,
            "mismatches_vs_naive_scalar": celf_2k_mismatches_naive,
            "mismatches_vs_naive_numpy": celf_2k_mismatches_py,
            "n_gain_evals": int(c2_avx.diagnostics["n_gain_evals"]),
            "naive_gain_evals": int(c2_avx.diagnostics["naive_gain_evals"]),
            "celf_eval_ratio": float(c2_avx.diagnostics["celf_eval_ratio"]),
        },
        "template_and_voronoi_parity": {
            "template_match_mismatches": tm_mismatches,
            "voronoi_max_radius_deg": float(vh_avx["max_covering_radius_deg"]),
            "voronoi_scalar_abs_diff_rad": vh_rad_diff,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1a C++20 SIMD benchmark.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-large", type=int, default=100_000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--k-large", type=int, default=16)
    parser.add_argument("--n-celf", type=int, default=2048)
    parser.add_argument("--k-celf", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args(argv)

    rep = run_simd_benchmark(
        n_large=args.n_large,
        dim=args.dim,
        k_large=args.k_large,
        n_celf=args.n_celf,
        k_celf=args.k_celf,
        repeats=args.repeats,
        seed=args.seed,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    celf_sp = rep["celf_self_coverage_speedup"]["speedup_celf_avx512_vs_naive_scalar"]
    print(
        f"Phase 1a SIMD bench saved to {args.out_json} | gates_passed={rep['gates_passed']} | "
        f"100k FP mismatches={rep['fp_100k_parity']['selected_index_mismatches']} | "
        f"CELF vs naive={celf_sp:.2f}x"
    )
    return 0 if rep["gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
