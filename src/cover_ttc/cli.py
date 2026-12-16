"""Command-line interface (`cover-ttc`) for Cover-TTC v1.0.0 (strictly 0 B GPU).

Subcommands:
- `cover-ttc select`: run quality-weighted covering selection from JSON or built-in demo
- `cover-ttc audit-blindspots`: run stereological covering-radius & Voronoi-hole audit
- `cover-ttc bench-simd`: run C++20 AVX-512/POSIX parity (100k) & CELF speedup benchmark
- `cover-ttc verify-certs`: verify vendored CC0-1.0 templates, Z3/SymPy proofs, & optional Lean
- `cover-ttc audit-summary`: print self-contained package, ISA, and certificate summary
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np

from cover_ttc.algorithms import normalize_rows
from cover_ttc.native_bridge import (
    native_celf_qcover,
    native_info,
    native_support_gated_fp,
    native_voronoi_holes,
)
from cover_ttc.shim import (
    BackendKind,
    ShimMode,
    assert_certified,
    audit_blindspots,
    select_candidates,
    verify_certificates,
)


def _demo_pool(n: int = 128, d: int = 16, seed: int = 20261216) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = normalize_rows(rng.normal(size=(4, d)))
    n_dom = round(0.60 * n)
    n_trash = round(0.10 * n)
    n_alt = n - n_dom - n_trash
    x_dom = centers[0] + 0.13 * rng.normal(size=(n_dom, d))
    q_dom = np.clip(rng.normal(0.86, 0.04, size=n_dom), 0.70, 0.99)
    modes = rng.integers(1, 4, size=n_alt)
    x_alt = centers[modes] + 0.15 * rng.normal(size=(n_alt, d))
    q_alt = np.clip(rng.normal(0.62, 0.05, size=n_alt), 0.45, 0.78)
    x_tr = -centers[0] + 1.5 * rng.normal(size=(n_trash, d))
    q_tr = rng.uniform(0.0, 0.07, size=n_trash)
    x = normalize_rows(np.vstack([x_dom, x_alt, x_tr]))
    q = np.concatenate([q_dom, q_alt, q_tr])
    return x, q


def _cmd_select(args: argparse.Namespace) -> int:
    if args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        embs = np.asarray(payload["embeddings"], dtype=np.float64)
        quals = np.asarray(payload["qualities"], dtype=np.float64)
    else:
        embs, quals = _demo_pool(n=args.demo_n, d=args.demo_dim, seed=args.seed)

    res = select_candidates(
        embs,
        quals,
        args.k,
        mode=cast(ShimMode, args.mode),
        tau=args.tau,
        sigma=args.sigma,
        backend=cast(BackendKind, args.backend),
        strict=args.strict,
    )
    if args.strict:
        assert_certified(res, embs, quals, tau=args.tau, k=args.k, max_trash=0)

    out = {
        "method": res.method,
        "indices": list(res.indices),
        "covering_radius_plausible_rad": res.covering_radius_plausible,
        "covering_radius_plausible_deg": math.degrees(res.covering_radius_plausible),
        "covering_radius_all_deg": math.degrees(res.covering_radius_all),
        "trash_count": res.trash_count,
        "objective_value": res.objective_value,
        "diagnostics": res.diagnostics,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_audit_blindspots(args: argparse.Namespace) -> int:
    if args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        embs = np.asarray(payload["embeddings"], dtype=np.float64)
        name = str(payload.get("dataset_name", Path(args.input).stem))
    else:
        embs, _ = _demo_pool(n=args.demo_n, d=args.demo_dim, seed=args.seed)
        name = "demo_multibasin"

    rep = audit_blindspots(
        name,
        embs,
        pca_dim=args.pca_dim,
        top_k_holes=args.top_k,
        seed=args.seed,
        backend=cast(BackendKind, args.backend),
    )
    out = {
        "dataset_name": rep.dataset_name,
        "n_items": rep.n_items,
        "raw_dim": rep.raw_dim,
        "pca_dim": rep.pca_dim,
        "empirical_pca_covering_radius_deg": rep.empirical_pca_covering_radius_deg,
        "volume_lower_bound_deg": rep.volume_lower_bound_deg,
        "rogers_upper_bound_deg": rep.rogers_upper_bound_deg,
        "certified_template_ub_deg": rep.certified_template_ub_deg,
        "certified_template_n": rep.certified_template_n,
        "covering_efficiency_vs_vol_lb": rep.covering_efficiency_vs_vol_lb,
        "top_holes": [
            {
                "rank": h.rank,
                "hole_radius_deg": h.hole_radius_deg,
                "nearest_indices": list(h.nearest_indices),
            }
            for h in rep.top_holes
        ],
        "diagnostics": rep.diagnostics,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_bench_simd(args: argparse.Namespace) -> int:
    info = native_info()
    rng = np.random.default_rng(args.seed)

    def _make_clustered(n: int, d: int, n_modes: int = 16) -> tuple[np.ndarray, np.ndarray]:
        centers = normalize_rows(rng.normal(size=(n_modes, d)))
        weights = np.array([1.0 / ((m + 1) ** 1.35) for m in range(n_modes)], dtype=np.float64)
        weights /= float(np.sum(weights))
        n_trash = int(0.10 * n)
        n_plaus = n - n_trash
        modes = rng.choice(n_modes, size=n_plaus, p=weights)
        x_p = centers[modes] + 0.14 * rng.normal(size=(n_plaus, d))
        q_p = np.clip(0.85 - 0.04 * modes + 0.04 * rng.normal(size=n_plaus), 0.35, 0.99)
        x_t = -centers[0] + 1.5 * rng.normal(size=(n_trash, d))
        q_t = rng.uniform(0.0, 0.08, size=n_trash)
        x = normalize_rows(np.vstack([x_p, x_t]))
        q = np.concatenate([q_p, q_t])
        perm = rng.permutation(n)
        return x[perm], q[perm]

    x_big, q_big = _make_clustered(args.n_candidates, args.dim)
    t0 = time.perf_counter()
    fp_fast = native_support_gated_fp(x_big, q_big, args.k, tau=0.30, require_native=False)
    t_fp_fast = time.perf_counter() - t0
    t0 = time.perf_counter()
    fp_sc = native_support_gated_fp(
        x_big, q_big, args.k, tau=0.30, force_scalar=True, require_native=False
    )
    t_fp_sc = time.perf_counter() - t0
    fp_mismatches = sum(int(a != b) for a, b in zip(fp_fast.indices, fp_sc.indices, strict=True))

    x_celf, q_celf = _make_clustered(args.celf_n, args.dim)
    t0 = time.perf_counter()
    c_fast = native_celf_qcover(x_celf, q_celf, args.celf_k, sigma=0.45, tau=0.30)
    t_c_fast = time.perf_counter() - t0
    t0 = time.perf_counter()
    c_naive = native_celf_qcover(
        x_celf, q_celf, args.celf_k, sigma=0.45, tau=0.30, naive_mode=True, force_scalar=True
    )
    t_c_naive = time.perf_counter() - t0
    celf_mismatches = sum(int(a != b) for a, b in zip(c_fast.indices, c_naive.indices, strict=True))

    vh_ok = True
    if info.get("available"):
        vh_a = native_voronoi_holes(x_celf[:256, :4], top_k=3, n_random_probes=2048, seed=7)
        vh_s = native_voronoi_holes(
            x_celf[:256, :4], top_k=3, n_random_probes=2048, seed=7, force_scalar=True
        )
        vh_ok = math.isclose(
            float(vh_a["max_covering_radius_rad"]),
            float(vh_s["max_covering_radius_rad"]),
            abs_tol=1e-15,
        )

    summary: dict[str, Any] = {
        "native_info": info,
        "fp_100k_parity": {
            "n_candidates": args.n_candidates,
            "dim": args.dim,
            "k": args.k,
            "fast_ms": t_fp_fast * 1e3,
            "scalar_ms": t_fp_sc * 1e3,
            "speedup": t_fp_sc / max(t_fp_fast, 1e-9),
            "selected_index_mismatches": fp_mismatches,
        },
        "celf_vs_naive": {
            "n_candidates": args.celf_n,
            "dim": args.dim,
            "k": args.celf_k,
            "celf_fast_ms": t_c_fast * 1e3,
            "naive_scalar_ms": t_c_naive * 1e3,
            "speedup_vs_naive": t_c_naive / max(t_c_fast, 1e-9),
            "selected_index_mismatches": celf_mismatches,
            "celf_eval_ratio": c_fast.diagnostics.get("celf_eval_ratio"),
        },
        "voronoi_bit_parity": vh_ok,
    }
    text = json.dumps(summary, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0 if (fp_mismatches == 0 and celf_mismatches == 0 and vh_ok) else 1


def _cmd_verify_certs(args: argparse.Namespace) -> int:
    cert_root = Path(args.cert_root) if args.cert_root else None
    rep = verify_certificates(
        cert_root=cert_root,
        include_z3=not args.skip_z3,
        include_lean=args.with_lean,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["all_passed"] else 1


def _cmd_audit_summary(args: argparse.Namespace) -> int:
    from cover_ttc import __version__

    cert_rep = verify_certificates(include_z3=False, include_lean=False)
    summary = {
        "package": "cover-ttc",
        "version": __version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "-1"),
        "native_engine": native_info(),
        "vendored_table_entries": cert_rep["table_entries"],
        "vendored_templates_verified": cert_rep["templates_verified"],
        "templates_passed": cert_rep["templates_passed"],
        "source_doi": cert_rep["source_doi"],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"cover-ttc v{summary['version']} | ISA={summary['native_engine']['isa_level']} | "
            f"templates={summary['vendored_templates_verified']}/10 "
            f"(table={summary['vendored_table_entries']}, DOI {summary['source_doi']})"
        )
    return 0 if summary["templates_passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cover-ttc",
        description="Cover-TTC v1.0.0: Quality-Weighted Covering-Radius Packing CLI (0 B GPU).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sel = sub.add_parser("select", help="Select k diverse plausible candidates.")
    p_sel.add_argument("--input", type=str, default=None, help="JSON with embeddings & qualities.")
    p_sel.add_argument("--k", type=int, default=8)
    p_sel.add_argument(
        "--mode",
        type=str,
        default="support_gated_fp",
        choices=[
            "support_gated_fp",
            "celf_qcover",
            "weighted_k_center",
            "certified_template",
            "pure_gonzalez",
            "top_prm",
            "logdet_dpp",
        ],
    )
    p_sel.add_argument("--tau", type=float, default=0.35)
    p_sel.add_argument("--sigma", type=float, default=0.65)
    p_sel.add_argument("--backend", type=str, default="auto", choices=["auto", "native", "python"])
    p_sel.add_argument("--strict", action="store_true")
    p_sel.add_argument("--demo-n", type=int, default=128)
    p_sel.add_argument("--demo-dim", type=int, default=16)
    p_sel.add_argument("--seed", type=int, default=20261216)
    p_sel.set_defaults(func=_cmd_select)

    p_aud = sub.add_parser("audit-blindspots", help="Run stereological Voronoi blind-spot audit.")
    p_aud.add_argument("--input", type=str, default=None, help="JSON with embeddings.")
    p_aud.add_argument("--pca-dim", type=int, default=4)
    p_aud.add_argument("--top-k", type=int, default=5)
    p_aud.add_argument("--backend", type=str, default="auto", choices=["auto", "native", "python"])
    p_aud.add_argument("--demo-n", type=int, default=128)
    p_aud.add_argument("--demo-dim", type=int, default=16)
    p_aud.add_argument("--seed", type=int, default=20261216)
    p_aud.set_defaults(func=_cmd_audit_blindspots)

    p_sim = sub.add_parser("bench-simd", help="Run C++20 SIMD parity & CELF speedup benchmark.")
    p_sim.add_argument("--n-candidates", type=int, default=100_000)
    p_sim.add_argument("--dim", type=int, default=64)
    p_sim.add_argument("--k", type=int, default=16)
    p_sim.add_argument("--celf-n", type=int, default=2048)
    p_sim.add_argument("--celf-k", type=int, default=32)
    p_sim.add_argument("--seed", type=int, default=20261216)
    p_sim.add_argument("--out", type=str, default=None)
    p_sim.set_defaults(func=_cmd_bench_simd)

    p_ver = sub.add_parser("verify-certs", help="Verify vendored spherical certs & Z3/SymPy.")
    p_ver.add_argument("--cert-root", type=str, default=None)
    p_ver.add_argument("--skip-z3", action="store_true")
    p_ver.add_argument("--with-lean", action="store_true")
    p_ver.set_defaults(func=_cmd_verify_certs)

    p_sum = sub.add_parser("audit-summary", help="Print standalone package & certificate summary.")
    p_sum.add_argument("--json", action="store_true")
    p_sum.set_defaults(func=_cmd_audit_summary)

    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
