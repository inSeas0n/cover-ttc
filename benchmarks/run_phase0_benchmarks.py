"""Phase 0 Sealed-Holdout 0 B-GPU Benchmark Runner (Suites A, B, C + Negative Controls).

Enforces all Phase 0 Mechanical Walls (H1-H6):
- H1: CUDA_VISIBLE_DEVICES='-1' + Ollama size_vram == 0 verified before & after
- H3: Support threshold tau and kernel bandwidth sigma calibrated strictly on dev splits;
      reports mandatory isotropic uniform-sphere and unweighted-trash negative controls
- H5: Contiguous non-overlapping holdout manifests sealed to results/holdout_manifests/
      BEFORE fitting PCA, tau, sigma, or coreset selections; n_boot = 5,000 paired cluster CIs
- Anytime checkpoints: supports --stop-file and --wall-budget-sec returning clean rc = 3
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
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
    logdet_dpp,
    normalize_rows,
    pure_gonzalez,
    support_gated_fp,
    top_prm,
    weighted_k_center,
)
from cover_ttc.blindspot_audit import (
    audit_benchmark_blindspots,
    build_sealed_split_manifest,
    check_ollama_zero_vram,
    embed_texts_cpu_ollama,
    evaluate_coreset_methods,
    load_cached_hf_benchmark_texts,
    load_hippo_sqlite_embeddings,
    paired_cluster_bootstrap,
)
from cover_ttc.evo_search_bench import run_evo_search_benchmark
from cover_ttc.verify_z3 import run_all_z3_sympy_checks

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
RESULTS_DIR: Path = REPO_ROOT / "results" / "phase0"
MANIFEST_DIR: Path = REPO_ROOT / "results" / "holdout_manifests"
EMBED_CACHE_DIR: Path = REPO_ROOT / "results" / "cached_embeddings"


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _check_checkpoint(
    stop_file: Path | None,
    start_time: float,
    wall_budget_sec: float | None,
    stage: str,
    partial: dict[str, Any],
    out_json: Path,
) -> None:
    hit_stop = stop_file is not None and stop_file.exists()
    hit_budget = wall_budget_sec is not None and (time.monotonic() - start_time) >= wall_budget_sec
    if hit_stop or hit_budget:
        partial["checkpoint_status"] = {
            "interrupted_at_stage": stage,
            "reason": "stop_file" if hit_stop else "wall_budget_sec",
            "elapsed_sec": time.monotonic() - start_time,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(_to_jsonable(partial), indent=2) + "\n", encoding="utf-8")
        sys.exit(3)


def _generate_suite_a_trial(
    rng: np.random.Generator,
    *,
    pool_size: int = 128,
    dim: int = 16,
    isotropic_null: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one Suite A multi-basin + trash-outlier trial (matching spec §2.2).

    Returns `(embeddings, prm_scores, is_correct, is_trash)`:
    - Non-null: 60% dominant wrong mode (high deceptive PRM), 30% plausible secondary modes
      including a rare true-solution basin (calibrated plausible PRM >= tau, ~15% of pool or
      1-2 concentrated correct clusters so i.i.d. BoN ~72% Pass@8), and 10% far-flung
      q ≈ 0 hallucination trash outliers.
    - Isotropic null: Haar-uniform embeddings with independent quality & correctness.
    """
    if isotropic_null:
        embs = normalize_rows(rng.normal(size=(pool_size, dim)))
        prm = rng.uniform(0.35, 0.90, size=pool_size)
        is_correct = rng.random(pool_size) < 0.15
        is_trash = np.zeros(pool_size, dtype=bool)
        return embs, prm, is_correct, is_trash

    n_dom = round(pool_size * 0.60)
    n_trash = round(pool_size * 0.10)
    n_alt_wrong = round(pool_size * 0.16)
    n_correct = pool_size - n_dom - n_trash - n_alt_wrong

    # 4 orthogonal mode centers: 0=dominant wrong, 1..2=plausible alt wrong, 3=true solution basin
    raw_basis = rng.normal(size=(4, dim))
    q_orth, _ = np.linalg.qr(raw_basis.T)
    c_dom = q_orth[:, 0]
    c_alt1 = q_orth[:, 1]
    c_alt2 = q_orth[:, 2]
    c_true = q_orth[:, 3]

    embs = np.empty((pool_size, dim), dtype=np.float64)
    prm = np.empty(pool_size, dtype=np.float64)
    is_correct = np.zeros(pool_size, dtype=bool)
    is_trash = np.zeros(pool_size, dtype=bool)

    idx = 0
    # 1. Dominant wrong mode (high noisy PRM -> causes Top-PRM mode collapse!)
    for _ in range(n_dom):
        embs[idx] = c_dom + 0.13 * rng.normal(size=dim)
        prm[idx] = float(np.clip(rng.normal(0.86, 0.05), 0.68, 0.99))
        idx += 1

    # 2. Plausible secondary wrong modes
    for j in range(n_alt_wrong):
        center = c_alt1 if (j % 2 == 0) else c_alt2
        embs[idx] = center + 0.16 * rng.normal(size=dim)
        prm[idx] = float(np.clip(rng.normal(0.62, 0.06), 0.45, 0.80))
        idx += 1

    # 3. True solution basin (calibrated plausible PRM >= tau, lower than deceptive dominant mode)
    for _ in range(n_correct):
        embs[idx] = c_true + 0.16 * rng.normal(size=dim)
        prm[idx] = float(np.clip(rng.normal(0.60, 0.06), 0.44, 0.78))
        is_correct[idx] = True
        idx += 1

    # 4. Far-flung hallucination trash outliers (q ≈ 0 -> baits unweighted Gonzalez!)
    for _ in range(n_trash):
        embs[idx] = -c_dom + 1.8 * rng.normal(size=dim)
        prm[idx] = float(np.clip(rng.uniform(0.0, 0.07), 0.0, 0.09))
        is_trash[idx] = True
        idx += 1

    embs = normalize_rows(embs)
    perm = rng.permutation(pool_size)
    return embs[perm], prm[perm], is_correct[perm], is_trash[perm]


def run_suite_a_passk(
    *,
    n_dev_trials: int = 50,
    n_holdout_trials: int = 200,
    pool_size: int = 128,
    dim: int = 16,
    budgets: tuple[int, ...] = (4, 8, 16),
    n_boot: int = 5000,
    seed: int = 20261215,
    isotropic_null: bool = False,
) -> dict[str, Any]:
    """Sealed-holdout Suite A multi-basin + trash-outlier Pass@k sweep."""
    tag = "suite_a_isotropic_null" if isotropic_null else "suite_a_multibasin"
    build_sealed_split_manifest(
        tag,
        n_dev_trials + n_holdout_trials,
        dev_fraction=n_dev_trials / float(n_dev_trials + n_holdout_trials),
        seed=seed,
        manifest_dir=MANIFEST_DIR,
    )

    rng_dev = np.random.default_rng(seed)
    dev_trials = [
        _generate_suite_a_trial(
            rng_dev, pool_size=pool_size, dim=dim, isotropic_null=isotropic_null
        )
        for _ in range(n_dev_trials)
    ]
    dev_q = np.concatenate([t[1] for t in dev_trials])
    dev_y = np.concatenate([t[2] for t in dev_trials])
    dev_e = np.vstack([t[0] for t in dev_trials[:10]])
    tau_cal = calibrate_support_threshold_dev(dev_q, dev_y, target_recall=0.95)
    sigma_cal = calibrate_kernel_bandwidth_dev(dev_e, percentile=25.0, seed=seed)

    rng_hold = np.random.default_rng(seed + 777_777)
    hold_trials = [
        _generate_suite_a_trial(
            rng_hold, pool_size=pool_size, dim=dim, isotropic_null=isotropic_null
        )
        for _ in range(n_holdout_trials)
    ]

    method_names = (
        "top_prm",
        "iid_bon",
        "pure_gonzalez",
        "logdet_dpp",
        "weighted_k_center",
        "certified_template_S3",
        "celf_qcover",
        "support_gated_fp",
    )
    by_k: dict[str, Any] = {}
    cluster_ids = np.arange(n_holdout_trials)

    for k in budgets:
        pass_arr = {m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names}
        trash_arr = {m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names}
        rho_arr = {m: np.zeros(n_holdout_trials, dtype=np.float64) for m in method_names}
        celf_eval_ratios: list[float] = []

        for t_idx, (embs, prm, is_corr, is_tr) in enumerate(hold_trials):
            res_map = {
                "top_prm": top_prm(embs, prm, k, tau=tau_cal),
                "iid_bon": iid_bon(embs, prm, k, tau=tau_cal, seed=seed + 10_000 * k + t_idx),
                "pure_gonzalez": pure_gonzalez(embs, prm, k, tau=tau_cal),
                "logdet_dpp": logdet_dpp(embs, prm, k, sigma=sigma_cal, tau=tau_cal),
                "weighted_k_center": weighted_k_center(embs, prm, k, tau=tau_cal),
                "certified_template_S3": certified_template_steering(
                    embs, prm, k, tau=tau_cal, ambient_dim=4, cert_root=DEFAULT_SPHERICAL_CERT_ROOT
                ),
                "celf_qcover": celf_qcover(embs, prm, k, sigma=sigma_cal, tau=tau_cal),
                "support_gated_fp": support_gated_fp(embs, prm, k, tau=tau_cal),
            }
            celf_eval_ratios.append(float(res_map["celf_qcover"].diagnostics["celf_eval_ratio"]))
            for m, res in res_map.items():
                sel = np.asarray(res.indices, dtype=np.int64)
                pass_arr[m][t_idx] = 1.0 if np.any(is_corr[sel]) else 0.0
                trash_arr[m][t_idx] = float(np.sum(is_tr[sel]))
                rho_arr[m][t_idx] = float(math.degrees(res.covering_radius_plausible))

        k_rows: list[dict[str, Any]] = []
        for m in method_names:
            is_base = m == "iid_bon"
            boot_pass = paired_cluster_bootstrap(
                pass_arr[m],
                cluster_ids,
                baseline_values=None if is_base else pass_arr["iid_bon"],
                stat_fn="mean",
                n_boot=n_boot,
                seed=seed + 50 + k,
                alternative="greater",
            )
            boot_rho = paired_cluster_bootstrap(
                rho_arr[m],
                cluster_ids,
                baseline_values=None if is_base else rho_arr["iid_bon"],
                stat_fn="mean",
                n_boot=n_boot,
                seed=seed + 70 + k,
                alternative="less",
            )
            mean_trash = float(np.mean(trash_arr[m]))
            k_rows.append(
                {
                    "method": m,
                    "k": k,
                    "pass_at_k": float(np.mean(pass_arr[m])),
                    "pass_delta_vs_iid_pp": 100.0
                    * (float(np.mean(pass_arr[m])) - float(np.mean(pass_arr["iid_bon"]))),
                    "mean_trash_picks": mean_trash,
                    "trash_waste_pct": 100.0 * mean_trash / float(k),
                    "plausible_covering_radius_deg": float(np.mean(rho_arr[m])),
                    "boot_pass": _to_jsonable(boot_pass),
                    "boot_rho_deg": _to_jsonable(boot_rho),
                }
            )
        by_k[f"k={k}"] = {
            "methods": k_rows,
            "mean_celf_eval_ratio": float(np.mean(celf_eval_ratios)),
        }

    return {
        "tag": tag,
        "isotropic_null": isotropic_null,
        "n_dev_trials": n_dev_trials,
        "n_holdout_trials": n_holdout_trials,
        "pool_size": pool_size,
        "dim": dim,
        "dev_calibrated_tau": tau_cal,
        "dev_calibrated_sigma": sigma_cal,
        "n_boot": n_boot,
        "budgets": by_k,
    }


def run_suite_c_real_benchmarks(
    *,
    n_boot: int = 5000,
    seed: int = 20261215,
    hippo_max_rows: int = 1200,
) -> dict[str, Any]:
    """Suite C: Stereological blind-spot & sealed-holdout coreset audit on real cached datasets."""
    datasets: dict[str, tuple[np.ndarray, np.ndarray | None, dict[str, Any]]] = {}

    # 1. Real HF cached datasets embedded strictly via CPU Ollama embeddinggemma-2 (size_vram == 0)
    hf_texts = load_cached_hf_benchmark_texts()
    for name, (texts, subgroups) in hf_texts.items():
        cache_file = EMBED_CACHE_DIR / f"{name}_embeddinggemma2_768d.npy"
        embs, emb_meta = embed_texts_cpu_ollama(texts, cache_path=cache_file)
        datasets[name] = (
            embs,
            np.asarray(subgroups),
            {"embed_meta": emb_meta, "n_texts": len(texts)},
        )

    # 2. Real Hippo 768d embeddinggemma-2 SQLite indexes (strictly zero-write temp-dir copy)
    for idx_name, label in (
        ("ai-papers-rag.sqlite", "hippo_ai_papers"),
        ("math-canon-rag.sqlite", "hippo_math_canon"),
    ):
        try:
            embs, paths = load_hippo_sqlite_embeddings(idx_name, max_rows=hippo_max_rows)
            # Subgroup by top-level corpus document file stem
            subgroups_arr = np.asarray([Path(p).stem[:32] for p in paths])
            datasets[label] = (
                embs,
                subgroups_arr,
                {"source": f"hippo_sqlite_ro_tempcopy:{idx_name}", "n_chunks": embs.shape[0]},
            )
        except FileNotFoundError:
            pass

    suite_c_out: dict[str, Any] = {}
    for ds_name, (embs, subgroups, ds_meta) in datasets.items():
        manifest = build_sealed_split_manifest(
            f"suite_c_{ds_name}",
            embs.shape[0],
            dev_fraction=0.5,
            seed=seed,
            manifest_dir=MANIFEST_DIR,
        )
        # Stereological Voronoi-hole audit across S^3 (D=4), S^4 (D=5), S^5 (D=6)
        audit_s3 = audit_benchmark_blindspots(ds_name, embs, pca_dim=4, top_k_holes=5, seed=seed)
        audit_s4 = audit_benchmark_blindspots(
            ds_name, embs, pca_dim=5, top_k_holes=3, seed=seed + 1
        )
        audit_s5 = audit_benchmark_blindspots(
            ds_name, embs, pca_dim=6, top_k_holes=3, seed=seed + 2
        )

        # Sealed blind-holdout coreset evaluation (5%, 10%, 20%) with n_boot = 5,000
        coreset_eval = evaluate_coreset_methods(
            embs,
            subgroup_ids=subgroups,
            dev_fraction=0.5,
            fractions=(0.05, 0.10, 0.20),
            n_boot=n_boot,
            seed=seed,
        )
        suite_c_out[ds_name] = {
            "meta": ds_meta,
            "holdout_manifest": manifest,
            "stereological_audit_S3": _to_jsonable(audit_s3),
            "stereological_audit_S4": _to_jsonable(audit_s4),
            "stereological_audit_S5": _to_jsonable(audit_s5),
            "coreset_blind_holdout": _to_jsonable(coreset_eval),
        }

    return suite_c_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Cover-TTC Phase 0 0B-GPU benchmarks.")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--stop-file", type=Path, default=None)
    parser.add_argument("--wall-budget-sec", type=float, default=None)
    parser.add_argument("--out-json", type=Path, default=RESULTS_DIR / "phase0_benchmarks.json")
    args = parser.parse_args(argv)

    # Enforce H1: strictly 0 B GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    start_time = time.monotonic()

    pre_vram = check_ollama_zero_vram()
    if not pre_vram["zero_vram_ok"]:
        raise RuntimeError(f"H1 Violation: pre-run Ollama size_vram={pre_vram['size_vram']} != 0")

    report: dict[str, Any] = {
        "schema_version": "cover_ttc_phase0_report_v1",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "ollama_pre_vram": pre_vram,
        "n_boot": args.n_boot,
        "seed": args.seed,
    }

    # 1. Z3 & SymPy formal verification checks
    z3_checks = run_all_z3_sympy_checks()
    report["z3_sympy_checks"] = [_to_jsonable(c) for c in z3_checks]
    _check_checkpoint(
        args.stop_file, start_time, args.wall_budget_sec, "after_z3", report, args.out_json
    )

    # 2. Suite A: Multi-basin + trash-outlier Pass@k & isotropic negative control
    report["suite_a_multibasin"] = run_suite_a_passk(
        n_boot=args.n_boot, seed=args.seed, isotropic_null=False
    )
    report["suite_a_isotropic_null"] = run_suite_a_passk(
        n_dev_trials=30,
        n_holdout_trials=120,
        budgets=(8,),
        n_boot=args.n_boot,
        seed=args.seed + 101,
        isotropic_null=True,
    )
    _check_checkpoint(
        args.stop_file, start_time, args.wall_budget_sec, "after_suite_a", report, args.out_json
    )

    # 3. Suite B: Evolutionary search pool diversity + PACE selective verification
    build_sealed_split_manifest(
        "suite_b_evo_search",
        240,
        dev_fraction=40.0 / 240.0,
        seed=args.seed,
        manifest_dir=MANIFEST_DIR,
    )
    report["suite_b_evo_search"] = _to_jsonable(
        run_evo_search_benchmark(n_boot=args.n_boot, seed=args.seed, isotropic_null=False)
    )
    report["suite_b_isotropic_null"] = _to_jsonable(
        run_evo_search_benchmark(
            n_dev_trials=30,
            n_holdout_trials=100,
            n_boot=args.n_boot,
            seed=args.seed + 202,
            isotropic_null=True,
        )
    )
    _check_checkpoint(
        args.stop_file, start_time, args.wall_budget_sec, "after_suite_b", report, args.out_json
    )

    # 4. Suite C: Stereological blind-spot & coreset audit on real cached datasets
    report["suite_c_stereological"] = run_suite_c_real_benchmarks(
        n_boot=args.n_boot, seed=args.seed
    )

    post_vram = check_ollama_zero_vram()
    if not post_vram["zero_vram_ok"]:
        raise RuntimeError(f"H1 Violation: post-run Ollama size_vram={post_vram['size_vram']} != 0")
    report["ollama_post_vram"] = post_vram
    report["elapsed_sec"] = time.monotonic() - start_time

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(_to_jsonable(report), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Phase 0 benchmark report to {args.out_json} in {report['elapsed_sec']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
