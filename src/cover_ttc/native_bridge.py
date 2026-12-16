"""Cross-platform C++20 AVX-512/POSIX ctypes bridge with exact-parity NumPy fallback.

Builds and loads `src/cover_ttc/native/cover_ttc_capi.cpp` against `include/cover_ttc/*.hpp`:
- Windows: MSVC `/O2 /arch:AVX512 /std:c++20 /fp:precise /EHsc /LD` via `vcvars64.bat`.
- Linux/POSIX: `g++ -O3 -std=c++20 -ffp-contract=off -fPIC -shared -Wl,-Bsymbolic`,
  gating `-mavx512f -mavx512vl` strictly on `/proc/cpuinfo` feature detection so AVX2-only
  runners never hit `SIGILL`.
- Transparent fallback: when no C++20 compiler/shared library is available and `require_native`
  is False, falls back cleanly to exact-parity pure-Python/NumPy algorithms.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from cover_ttc.algorithms import (
    MetricKind,
    SelectionResult,
    celf_qcover,
    naive_submodular_qcover,
    pure_gonzalez,
    support_gated_fp,
)

_PACKAGE_DIR: Path = Path(__file__).resolve().parent
_NATIVE_DIR: Path = _PACKAGE_DIR / "native"
_CAPI_SOURCE: Path = _NATIVE_DIR / "cover_ttc_capi.cpp"

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_LIB_META: dict[str, Any] = {}


def _find_include_dir() -> Path:
    """Locate `include/` directory (works in repo checkout AND installed wheel)."""
    # 1. Wheel force-include location: cover_ttc/include/cover_ttc/*.hpp
    pkg_inc = _PACKAGE_DIR / "include"
    if (pkg_inc / "cover_ttc" / "metric_fp.hpp").is_file():
        return pkg_inc
    # 2. Editable / source checkout location: <repo>/include/cover_ttc/*.hpp
    repo_inc = _PACKAGE_DIR.parents[1] / "include"
    if (repo_inc / "cover_ttc" / "metric_fp.hpp").is_file():
        return repo_inc
    msg = f"C++20 headers not found under {pkg_inc} or {repo_inc}"
    raise FileNotFoundError(msg)


def _source_fingerprint(include_dir: Path) -> str:
    h = hashlib.sha256()
    files = [_CAPI_SOURCE, *sorted((include_dir / "cover_ttc").glob("*.hpp"))]
    for p in files:
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _default_build_dir() -> Path:
    env_dir = os.environ.get("COVER_TTC_NATIVE_CACHE")
    if env_dir:
        return Path(env_dir)
    local_build = _NATIVE_DIR / "_build"
    try:
        local_build.mkdir(parents=True, exist_ok=True)
        probe = local_build / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return local_build
    except OSError:
        tmp_build = Path(tempfile.gettempdir()) / "cover_ttc_native_cache"
        tmp_build.mkdir(parents=True, exist_ok=True)
        return tmp_build


def _find_msvc_vcvars64() -> Path | None:
    if os.name != "nt":
        return None
    pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        proc = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            cand = Path(proc.stdout.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.is_file():
                return cand
    for base in (pf86, pf):
        for year in ("2022", "2025", "2019"):
            for ed in ("BuildTools", "Community", "Professional", "Enterprise"):
                cand = (
                    Path(base)
                    / "Microsoft Visual Studio"
                    / year
                    / ed
                    / "VC"
                    / "Auxiliary"
                    / "Build"
                    / "vcvars64.bat"
                )
                if cand.is_file():
                    return cand
    return None


def _linux_cpu_supports_avx512() -> bool:
    if sys.platform != "linux":
        return False
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return False
    try:
        txt = cpuinfo.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    for line in txt.splitlines():
        if line.startswith("flags"):
            flags = set(line.split())
            return "avx512f" in flags and "avx512vl" in flags
    return False


def build_native_library(*, force_rebuild: bool = False) -> Path:
    """Compile `cover_ttc_capi.cpp` into a cached shared library and return its path."""
    override = os.environ.get("COVER_TTC_NATIVE_LIB")
    if override:
        p = Path(override)
        if not p.is_file():
            msg = f"COVER_TTC_NATIVE_LIB points to missing file: {p}"
            raise FileNotFoundError(msg)
        return p

    include_dir = _find_include_dir()
    if not _CAPI_SOURCE.is_file():
        msg = f"Missing C++20 C-API source: {_CAPI_SOURCE}"
        raise FileNotFoundError(msg)

    fp = _source_fingerprint(include_dir)
    build_dir = _default_build_dir()
    ext = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    out_lib = build_dir / f"cover_ttc_native_{fp}{ext}"
    if out_lib.is_file() and not force_rebuild:
        return out_lib

    stage_lib = build_dir / f"cover_ttc_native_{fp}.new{ext}"
    if stage_lib.exists():
        stage_lib.unlink()

    if os.name == "nt":
        vcvars = _find_msvc_vcvars64()
        if vcvars is None:
            msg = "MSVC vcvars64.bat not found for Windows native build"
            raise RuntimeError(msg)
        obj_file = build_dir / f"cover_ttc_capi_{fp}.obj"
        bat_file = build_dir / f"build_{fp}.cmd"
        bat_content = (
            "@echo off\r\n"
            f'call "{vcvars}" >nul\r\n'
            f"cl /nologo /O2 /arch:AVX512 /std:c++20 /fp:precise /EHsc /W3 /LD "
            f'/I"{include_dir}" "{_CAPI_SOURCE}" /Fo"{obj_file}" /Fe:"{stage_lib}"\r\n'
        )
        bat_file.write_text(bat_content, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["cmd", "/c", str(bat_file)],
                cwd=str(build_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )
        finally:
            if bat_file.exists():
                bat_file.unlink()
        if proc.returncode != 0 or not stage_lib.is_file():
            msg = f"MSVC native build failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            raise RuntimeError(msg)
        os.replace(stage_lib, out_lib)
        return out_lib

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        msg = "No POSIX C++20 compiler (g++ or clang++) found on PATH"
        raise RuntimeError(msg)

    args = [
        compiler,
        "-O3",
        "-std=c++20",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
    ]
    if sys.platform == "linux":
        args.append("-Wl,-Bsymbolic")
        if _linux_cpu_supports_avx512():
            args.extend(["-mavx512f", "-mavx512vl"])
    args.extend([f"-I{include_dir}", str(_CAPI_SOURCE), "-o", str(stage_lib)])

    proc = subprocess.run(
        args,
        cwd=str(build_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    if proc.returncode != 0 or not stage_lib.is_file():
        msg = f"POSIX C++20 build failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        raise RuntimeError(msg)
    os.replace(stage_lib, out_lib)
    return out_lib


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)

    lib.cover_ttc_abi_version.argtypes = []
    lib.cover_ttc_abi_version.restype = ctypes.c_int32

    lib.cover_ttc_isa_level.argtypes = []
    lib.cover_ttc_isa_level.restype = ctypes.c_int32

    lib.cover_ttc_support_gated_fp.argtypes = [
        c_dp,
        c_dp,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32p,
        c_dp,
        c_dp,
        c_i32p,
        c_i32p,
        c_i32p,
        c_i32p,
    ]
    lib.cover_ttc_support_gated_fp.restype = ctypes.c_int32

    lib.cover_ttc_celf_qcover.argtypes = [
        c_dp,
        c_dp,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_dp,
        c_dp,
        ctypes.c_int32,
        c_i32p,
        c_dp,
        c_dp,
        c_dp,
        c_i32p,
        c_i32p,
        c_i64p,
        c_i64p,
        c_i32p,
        c_i32p,
    ]
    lib.cover_ttc_celf_qcover.restype = ctypes.c_int32

    lib.cover_ttc_template_match.argtypes = [
        c_dp,
        c_dp,
        ctypes.c_int32,
        ctypes.c_int32,
        c_dp,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        c_i32p,
    ]
    lib.cover_ttc_template_match.restype = ctypes.c_int32

    lib.cover_ttc_voronoi_holes.argtypes = [
        c_dp,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_int32,
        c_dp,
        c_i32p,
        c_dp,
        c_dp,
        c_i32p,
        c_i32p,
    ]
    lib.cover_ttc_voronoi_holes.restype = ctypes.c_int32


def load_native_library(*, force_rebuild: bool = False) -> ctypes.CDLL | None:
    """Return loaded ctypes CDLL handle (compiling once on demand), or None if unavailable."""
    if not force_rebuild and "lib" in _LIB_CACHE:
        return _LIB_CACHE["lib"]
    try:
        lib_path = build_native_library(force_rebuild=force_rebuild)
        lib = ctypes.CDLL(str(lib_path))
        _configure_signatures(lib)
        abi = int(lib.cover_ttc_abi_version())
        isa = int(lib.cover_ttc_isa_level())
        _LIB_CACHE["lib"] = lib
        _LIB_META.clear()
        _LIB_META.update(
            {
                "available": True,
                "library_name": lib_path.name,
                "abi_version": abi,
                "isa_level": "avx512" if isa == 1 else "scalar_posix",
                "avx512_active": isa == 1,
                "platform": sys.platform,
            }
        )
        return lib
    except Exception as exc:
        _LIB_META.clear()
        _LIB_META.update(
            {
                "available": False,
                "isa_level": "python_fallback",
                "avx512_active": False,
                "platform": sys.platform,
                "reason": str(exc),
            }
        )
        return None


def native_available() -> bool:
    """Return True if the C++20 native engine is compiled and loadable."""
    return load_native_library() is not None


def native_info() -> dict[str, Any]:
    """Return diagnostic metadata about the active native engine / ISA level."""
    load_native_library()
    return dict(_LIB_META)


def _as_f64_2d(arr: np.ndarray, name: str) -> np.ndarray:
    x = np.ascontiguousarray(arr, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        msg = f"{name} must be non-empty 2D array, got shape {x.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(x)):
        msg = f"{name} contains non-finite values"
        raise ValueError(msg)
    return x


def _as_f64_1d(arr: np.ndarray, expected_len: int, name: str) -> np.ndarray:
    q = np.ascontiguousarray(arr, dtype=np.float64)
    if q.ndim != 1 or q.shape[0] != expected_len:
        msg = f"{name} must have shape ({expected_len},), got {q.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(q)):
        msg = f"{name} contains non-finite values"
        raise ValueError(msg)
    return q


def _metric_code(metric: MetricKind) -> int:
    if metric == "angular":
        return 0
    if metric == "euclidean":
        return 1
    msg = f"Unsupported metric: {metric!r}"
    raise ValueError(msg)


def native_support_gated_fp(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    tau: float,
    metric: MetricKind = "angular",
    unweighted_mode: bool = False,
    seed_idx: int | None = None,
    force_scalar: bool = False,
    require_native: bool = False,
) -> SelectionResult:
    """Run C++20 AVX-512/POSIX support-gated FP (or pure Gonzalez) with NumPy fallback."""
    x = _as_f64_2d(embeddings, "embeddings")
    q = _as_f64_1d(qualities, x.shape[0], "qualities")
    n, d = x.shape
    if k < 1 or k > n:
        msg = f"k must satisfy 1 <= k <= {n}, got {k}"
        raise ValueError(msg)
    if not math.isfinite(tau):
        msg = f"tau must be finite, got {tau}"
        raise ValueError(msg)

    lib = load_native_library()
    if lib is None:
        if require_native:
            msg = f"Native C++20 engine required but unavailable: {_LIB_META.get('reason', '')}"
            raise RuntimeError(msg)
        if unweighted_mode:
            return pure_gonzalez(x, q, k, tau=tau, seed_idx=seed_idx, metric=metric)
        return support_gated_fp(x, q, k, tau=tau, metric=metric)

    out_idx = np.empty(k, dtype=np.int32)
    cov_p = ctypes.c_double(0.0)
    cov_a = ctypes.c_double(0.0)
    trash = ctypes.c_int32(0)
    sup_sz = ctypes.c_int32(0)
    fb = ctypes.c_int32(0)
    avx = ctypes.c_int32(0)

    rc = int(
        lib.cover_ttc_support_gated_fp(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            d,
            k,
            float(tau),
            _metric_code(metric),
            1 if unweighted_mode else 0,
            -1 if seed_idx is None else int(seed_idx),
            1 if force_scalar else 0,
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(cov_p),
            ctypes.byref(cov_a),
            ctypes.byref(trash),
            ctypes.byref(sup_sz),
            ctypes.byref(fb),
            ctypes.byref(avx),
        )
    )
    if rc != 0:
        msg = f"cover_ttc_support_gated_fp failed with native error code {rc}"
        raise RuntimeError(msg)

    method_name = "pure_gonzalez" if unweighted_mode else "support_gated_fp"
    return SelectionResult(
        method=method_name,
        indices=tuple(int(i) for i in out_idx.tolist()),
        covering_radius_plausible=float(cov_p.value),
        covering_radius_all=float(cov_a.value),
        trash_count=int(trash.value),
        objective_value=None,
        diagnostics={
            "tau": float(tau),
            "support_size": int(sup_sz.value),
            "fallback_triggered": bool(fb.value),
            "backend": "native_avx512" if bool(avx.value) else "native_scalar",
            "used_avx512": bool(avx.value),
        },
    )


def native_celf_qcover(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    k: int,
    *,
    sigma: float = 0.65,
    tau: float = 0.0,
    weight_power: float = 1.0,
    metric: MetricKind = "angular",
    naive_mode: bool = False,
    force_scalar: bool = False,
    targets: np.ndarray | None = None,
    target_weights: np.ndarray | None = None,
    require_native: bool = False,
) -> SelectionResult:
    """Run C++20 AVX-512/POSIX matrix-free Lazy CELF (or naive) Q-Cover with NumPy fallback."""
    x = _as_f64_2d(embeddings, "embeddings")
    q = _as_f64_1d(qualities, x.shape[0], "qualities")
    n, d = x.shape
    if k < 1 or k > n:
        msg = f"k must satisfy 1 <= k <= {n}, got {k}"
        raise ValueError(msg)
    if not math.isfinite(sigma) or sigma <= 0.0:
        msg = f"sigma must be strictly positive finite, got {sigma}"
        raise ValueError(msg)
    if not math.isfinite(weight_power) or weight_power <= 0.0:
        msg = f"weight_power must be strictly positive finite, got {weight_power}"
        raise ValueError(msg)
    if not math.isfinite(tau):
        msg = f"tau must be finite, got {tau}"
        raise ValueError(msg)

    t_arr: np.ndarray | None = None
    tw_arr: np.ndarray | None = None
    n_targets = 0
    if targets is not None or target_weights is not None:
        if targets is None or target_weights is None:
            msg = "targets and target_weights must be provided together"
            raise ValueError(msg)
        t_arr = _as_f64_2d(targets, "targets")
        if t_arr.shape[1] != d:
            msg = f"targets dim {t_arr.shape[1]} != embeddings dim {d}"
            raise ValueError(msg)
        tw_arr = _as_f64_1d(target_weights, t_arr.shape[0], "target_weights")
        n_targets = t_arr.shape[0]

    lib = load_native_library()
    if lib is None:
        if require_native:
            msg = f"Native C++20 engine required but unavailable: {_LIB_META.get('reason', '')}"
            raise RuntimeError(msg)
        if n_targets > 0:
            msg = "Custom target-set CELF requires the compiled C++20 native engine"
            raise RuntimeError(msg)
        if naive_mode:
            return naive_submodular_qcover(
                x, q, k, sigma=sigma, tau=tau, weight_power=weight_power, metric=metric
            )
        return celf_qcover(x, q, k, sigma=sigma, tau=tau, weight_power=weight_power, metric=metric)

    out_idx = np.empty(k, dtype=np.int32)
    obj_val = ctypes.c_double(0.0)
    cov_p = ctypes.c_double(0.0)
    cov_a = ctypes.c_double(0.0)
    trash = ctypes.c_int32(0)
    sup_sz = ctypes.c_int32(0)
    n_evals = ctypes.c_int64(0)
    naive_evals = ctypes.c_int64(0)
    fb = ctypes.c_int32(0)
    avx = ctypes.c_int32(0)

    c_dp = ctypes.POINTER(ctypes.c_double)
    t_ptr = t_arr.ctypes.data_as(c_dp) if t_arr is not None else ctypes.cast(0, c_dp)
    tw_ptr = tw_arr.ctypes.data_as(c_dp) if tw_arr is not None else ctypes.cast(0, c_dp)

    rc = int(
        lib.cover_ttc_celf_qcover(
            x.ctypes.data_as(c_dp),
            q.ctypes.data_as(c_dp),
            n,
            d,
            k,
            float(sigma),
            float(tau),
            float(weight_power),
            _metric_code(metric),
            1 if naive_mode else 0,
            1 if force_scalar else 0,
            t_ptr,
            tw_ptr,
            n_targets,
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(obj_val),
            ctypes.byref(cov_p),
            ctypes.byref(cov_a),
            ctypes.byref(trash),
            ctypes.byref(sup_sz),
            ctypes.byref(n_evals),
            ctypes.byref(naive_evals),
            ctypes.byref(fb),
            ctypes.byref(avx),
        )
    )
    if rc != 0:
        msg = f"cover_ttc_celf_qcover failed with native error code {rc}"
        raise RuntimeError(msg)

    nv = max(1, int(naive_evals.value))
    return SelectionResult(
        method="naive_submodular_qcover" if naive_mode else "celf_qcover",
        indices=tuple(int(i) for i in out_idx.tolist()),
        covering_radius_plausible=float(cov_p.value),
        covering_radius_all=float(cov_a.value),
        trash_count=int(trash.value),
        objective_value=float(obj_val.value),
        diagnostics={
            "sigma": float(sigma),
            "tau": float(tau),
            "support_size": int(sup_sz.value),
            "fallback_triggered": bool(fb.value),
            "n_gain_evals": int(n_evals.value),
            "naive_gain_evals": int(naive_evals.value),
            "celf_eval_ratio": float(n_evals.value) / float(nv),
            "backend": "native_avx512" if bool(avx.value) else "native_scalar",
            "used_avx512": bool(avx.value),
        },
    )


def native_template_match(
    proj_embeddings: np.ndarray,
    qualities: np.ndarray,
    template_pts: np.ndarray,
    k: int,
    *,
    tau: float = 0.0,
    quality_tie_weight: float = 0.05,
    force_scalar: bool = False,
) -> tuple[int, ...]:
    """Run C++20 Householder + Hungarian matching between template vertices and candidates."""
    px = _as_f64_2d(proj_embeddings, "proj_embeddings")
    q = _as_f64_1d(qualities, px.shape[0], "qualities")
    tpl = _as_f64_2d(template_pts, "template_pts")
    if px.shape[1] != tpl.shape[1]:
        msg = f"proj_embeddings dim {px.shape[1]} != template_pts dim {tpl.shape[1]}"
        raise ValueError(msg)
    if k < 1 or k > px.shape[0]:
        msg = f"k must satisfy 1 <= k <= {px.shape[0]}, got {k}"
        raise ValueError(msg)

    lib = load_native_library()
    if lib is None:
        msg = f"Native C++20 engine required for native_template_match: {_LIB_META.get('reason')}"
        raise RuntimeError(msg)

    out_idx = np.empty(k, dtype=np.int32)
    c_dp = ctypes.POINTER(ctypes.c_double)
    rc = int(
        lib.cover_ttc_template_match(
            px.ctypes.data_as(c_dp),
            q.ctypes.data_as(c_dp),
            px.shape[0],
            px.shape[1],
            tpl.ctypes.data_as(c_dp),
            tpl.shape[0],
            k,
            float(tau),
            float(quality_tie_weight),
            1 if force_scalar else 0,
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    if rc != 0:
        msg = f"cover_ttc_template_match failed with native error code {rc}"
        raise RuntimeError(msg)
    return tuple(int(i) for i in out_idx.tolist())


def native_voronoi_holes(
    sphere_points: np.ndarray,
    *,
    top_k: int = 5,
    n_random_probes: int = 8192,
    seed: int = 0,
    min_sep_deg: float = 15.0,
    force_scalar: bool = False,
) -> dict[str, Any]:
    """Run C++20 AVX-512/POSIX stereological Voronoi-hole discovery on S^(D-1)."""
    pts = _as_f64_2d(sphere_points, "sphere_points")
    n, d = pts.shape
    if d < 2:
        msg = f"sphere_points dim must be >= 2, got {d}"
        raise ValueError(msg)
    if top_k < 1:
        msg = f"top_k must be >= 1, got {top_k}"
        raise ValueError(msg)

    lib = load_native_library()
    if lib is None:
        msg = f"Native C++20 engine unavailable: {_LIB_META.get('reason', '')}"
        raise RuntimeError(msg)

    max_rad = ctypes.c_double(0.0)
    n_holes = ctypes.c_int32(0)
    radii = np.empty(top_k, dtype=np.float64)
    dirs = np.empty((top_k, d), dtype=np.float64)
    nn_idx = np.empty(top_k, dtype=np.int32)
    avx = ctypes.c_int32(0)

    c_dp = ctypes.POINTER(ctypes.c_double)
    rc = int(
        lib.cover_ttc_voronoi_holes(
            pts.ctypes.data_as(c_dp),
            n,
            d,
            top_k,
            n_random_probes,
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            math.radians(min_sep_deg),
            1 if force_scalar else 0,
            ctypes.byref(max_rad),
            ctypes.byref(n_holes),
            radii.ctypes.data_as(c_dp),
            dirs.ctypes.data_as(c_dp),
            nn_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(avx),
        )
    )
    if rc != 0:
        msg = f"cover_ttc_voronoi_holes failed with native error code {rc}"
        raise RuntimeError(msg)

    nh = int(n_holes.value)
    return {
        "max_covering_radius_rad": float(max_rad.value),
        "max_covering_radius_deg": float(math.degrees(float(max_rad.value))),
        "holes": [
            {
                "rank": i + 1,
                "hole_radius_rad": float(radii[i]),
                "hole_radius_deg": float(math.degrees(float(radii[i]))),
                "nearest_index": int(nn_idx[i]),
                "hole_direction": [float(v) for v in dirs[i].tolist()],
            }
            for i in range(nh)
        ],
        "used_avx512": bool(avx.value),
    }
