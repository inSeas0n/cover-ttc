<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="Cover-TTC v1.0.0: Quality-Weighted Sequential Covering-Radius Packing" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/cover-ttc/releases/tag/v1.0.0"><img src="https://img.shields.io/github/v/release/inSeas0n/cover-ttc?style=flat-square&color=1a73e8&label=Release" alt="Release v1.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25280144"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25280144-1a73e8?style=flat-square" alt="Zenodo v1.0.0 DOI"></a>
  <a href="https://github.com/inSeas0n/cover-ttc/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/cover-ttc/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0-188038?style=flat-square" alt="Licenses: MIT, CC0-1.0"></a>
  <a href="https://jordanendres.com/systems"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="llms.txt"><img src="https://img.shields.io/badge/Agents-llms.txt-0f9d58?style=flat-square" alt="Agent Index"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems#cover-ttc) · Related: [`high-d-spherical-coverings`](https://github.com/inSeas0n/high-d-spherical-coverings) · [`relu-cone-packing`](https://github.com/inSeas0n/relu-cone-packing) · [`grassmann-lora`](https://github.com/inSeas0n/grassmann-lora) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# Cover-TTC (`v1.0.0`): Quality-Weighted Sequential Covering-Radius Packing

**Pure-`Init` Lean 4.37.0 Proofs (`T1`–`T4`) + `5/5` Z3/SymPy + Zero-Dep C++20 `AVX-512`/POSIX Engine + Real `Qwen2.5-0.5B` CPU Prefix Pruning & Voronoi Blind-Spot Auditing (`0 B` GPU)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com))

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., or Springer Nature / Nature Portfolio. Preprints are self-published independent technical reports; any references to Gemini or Google products denote third-party tools used or evaluated, and all trademarks belong to their respective owners.

---

## Why Cover-TTC?

Test-time compute (`Best-of-N`, mid-prefix pruning, evolutionary search) and benchmark coreset curation suffer from twin failure modes: **Top-PRM / greedy selection** collapses onto one high-scoring wrong basin, while **unweighted farthest-point sampling** wastes budget on low-probability gibberish outliers.

**Cover-TTC (`Q-Cover-TTC`)** unifies quality gating with certified covering-radius geometry in one standalone `0 B`-GPU stack:

1. **Formal Core (`lean/`, `src/cover_ttc/verify_z3.py`):** `21` audited Pure-`Init` Lean 4.37.0 theorems (`T1`–`T4`; `0` Mathlib/`sorry`/`native_decide`/`Classical.choice`), `7/7` failing negative controls (`rc = 1`), `5/5` Z3/SymPy proofs, and `10` vendored `CC0-1.0` certified $`S^3/S^4/S^5`$ spherical templates ([DOI 10.5281/zenodo.25108994](https://doi.org/10.5281/zenodo.25108994)).
2. **Zero-Dep C++20 `AVX-512`/POSIX Engine (`include/cover_ttc/`, `src/cover_ttc/native_bridge.py`):** Header-only SoA kernels with `ctypes` bridge and exact-parity NumPy fallback — **`0` index mismatches** vs scalar across `100,000` candidates and **`49.43x` CELF `AVX-512` speedup** vs naive C++.
3. **Drop-In Shim, Prefix Pruner & `cover-ttc` CLI (`src/cover_ttc/{shim,prefix_pruner,cli}.py`):** 1-line fail-closed candidate selection, 48-token mid-prefix pruning, Voronoi blind-spot auditing, and certificate checks (`backend="auto"|"native"|"python"`).

---

## Quickstart (`0 B` GPU)

```bash
export CUDA_VISIBLE_DEVICES=-1
uv sync --extra dev
uv run --no-sync cover-ttc audit-summary --json
uv run --no-sync cover-ttc select --mode support_gated_fp --k 8 --tau 0.35 --strict
uv run --no-sync cover-ttc audit-blindspots --pca-dim 4 --top-k 5
uv run --no-sync cover-ttc verify-certs
```

```python
from cover_ttc import assert_certified, audit_blindspots, prune_prefixes, select_candidates

sel = select_candidates(embs, qualities, k=8, mode="support_gated_fp", tau=0.45, strict=True)
assert_certified(sel, embs, qualities, tau=0.45, k=8, max_trash=0)

pruned = prune_prefixes(prefix_embs, prefix_qualities, k=4, mode="celf_qcover", tau=0.45)
audit = audit_blindspots("my_benchmark", embs, pca_dim=4, top_k_holes=5)
```

---

## Verified Results (`Ryzen 7 9800X3D`, Strictly `0 B` GPU)

Pinned to [`phase1_simd_bench.json`](results/phase1/phase1_simd_bench.json), [`phase1_qwen_results.json`](results/phase1/phase1_qwen_results.json), and [`phase0_benchmarks.json`](results/phase0/phase0_benchmarks.json) (`n_boot = 5,000` paired CIs, sealed holdout manifests); full `k in {2,4,8}` and Suite A/B/C tables live in [`BENCHMARKS.md`](docs/BENCHMARKS.md):

| Benchmark Suite (`0 B` GPU) | Key Metric | Cover-TTC Result | Baseline Comparison |
| :--- | :--- | :---: | :--- |
| **C++20 `AVX-512` Engine (`100k`)** | Parity & CELF Speedup | **`49.43x`** (`0/100k` drift) | `55.1 ms` vs `2,722.5 ms` naive C++ (`29.3 ms` FP) |
| **Suite A Multi-Basin (`k=4, 8`)** | Sealed Holdout `Pass@k` | **`100.0%`** (`0.0%` trash) | `iid_bon` `42.0%` (`+58.0 pp`, `p=0.0002`); `gonz` `46.6%` trash |
| **Suite B Evo + `PACE` (`k=8`)** | Unique Basins & Top-1 | **`4.00 / 4`** (`0.0%` trash) | `iid_bon` `2.04 / 4` (`p=0.0002`); `100%` certified top-1 |
| **Suite C Stereological (`768d`)** | `IFEval` & `Math` Holes | **`35.1°` / `44.8°`** | `Q-Cover CELF` beats random coreset (`p <= 0.0004`) |
| **`Qwen2.5-0.5B` `GSM8K` Prefix** | `48`-tok `M=16 -> k=2,4` | **`46.9%` / `53.1%`** | **`+17.2 pp`** (`p=0.0072`, `67.3%` tok saved) / `+6.2 pp` (`57.9%`) |
| **`Qwen2.5-0.5B` `IFEval` Boundary** | `48`-tok `k=4` (honest) | `35.9%` (`19.9°` $`\hat{\rho}`$) | Beats `top_prm` `31.2%` (`+4.7 pp`); trails `dpp` `43.8%` |

> **Honest Scope (`W4`):** On `Qwen2.5-0.5B` `IFEval`, raw log-prob opposes surface constraints (`ALL CAPS`, no-comma, `<<Title>>`), so `top_prm` (`31.2%`) trails `iid_bon` (`39.1%`, `p = 0.0148`) — proving support gating needs a task-aligned PRM when surface rules oppose fluency. `sm_89` CUDA is reserved for `v1.1.0`; see the 8-page `CC-BY-4.0` [Preprint PDF](https://jordanendres.com/papers/cover-ttc.pdf) ([`paper/main.tex`](paper/main.tex)).

---

## Reproduce (`0 B` GPU)

```bash
export CUDA_VISIBLE_DEVICES=-1 PYTHONUTF8=1
sha256sum -c SHA256SUMS.txt
(cd lean && lake build)
uv sync --extra dev
uv run --no-sync ruff check src benchmarks tests
uv run --no-sync ty check --python-platform linux src benchmarks tests
uv run --no-sync python -m pytest -v
```

## License, AI Disclosure & Citation

- **Licenses:** Code [`MIT`](LICENSE) · Lean proofs, vendored spherical templates & benchmark data [`CC0-1.0`](LICENSE-DATA-CC0) (templates cite DOI [`10.5281/zenodo.25108994`](https://doi.org/10.5281/zenodo.25108994)).
- **AI Disclosure:** Assisted by **Gemini 4 Neon xHigh**; all Lean 4.37.0 proofs, Z3/SymPy checks, C++20 cross-ISA parity checks, and `0 B`-GPU benchmarks were independently machine-verified locally.
- **Citation:** [`CITATION.cff`](CITATION.cff) · [`codemeta.json`](codemeta.json) · Zenodo [`10.5281/zenodo.25280144`](https://doi.org/10.5281/zenodo.25280144) (Concept [`10.5281/zenodo.25280143`](https://doi.org/10.5281/zenodo.25280143)).
