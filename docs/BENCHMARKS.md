# Cover-TTC (`v1.0.0`) — Full Verification & Benchmark Tables (`0 B` GPU)

Complete empirical and formal verification tables offloaded from [`README.md`](../README.md). Every run enforces strictly `0 B` GPU (`CUDA_VISIBLE_DEVICES="-1"`, Ollama `size_vram == 0`), contiguous non-overlapping dev/holdout split manifests sealed under [`results/holdout_manifests/`](../results/holdout_manifests/) before hyperparameter calibration, and `n_boot = 5,000` paired cluster bootstrap 95% confidence intervals.

---

## 1. Pillar I — Pure-`Init` Lean 4.37.0 Proofs (`T1`–`T4`), 7/7 Negative Controls & 5/5 Z3/SymPy

All four positive files pass `lake build` and standalone `lean -D warningAsError=true -D warn.sorry=true` with **`0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` `grind`, and `0` `Classical.choice`**:

| File | Audited Public Theorems (`21` total) | `#print axioms` Footprint |
| :--- | :--- | :--- |
| [`MetricCovering.lean`](../lean/MetricCovering.lean) (`T1`) | `fin_pigeonhole`, `gonzalez_two_approx`, `deterministic_basin_hit`, `gonzalez_deterministic_basin_hit`, `gonzalez_two_approx_sharp` | `⊆ {propext, Quot.sound}` (`[]` on sharpness) |
| [`SupportGateDominance.lean`](../lean/SupportGateDominance.lean) (`T2`) | `supportGated_zero_trash`, `antiTrash_dominance`, `plesnik_weighted_two_approx` | `⊆ {propext, Quot.sound}` (`[]` on dominance) |
| [`SubmodularQCover.lean`](../lean/SubmodularQCover.lean) (`T3`) | `F_cons_eq_add_gain`, `F_monotone`, `submodular_gain_antitone`, `submodular_crossing`, `greedy_finite_k_bound`, `euler_sandwich`, `greedy_universal_euler_bound` | `⊆ {propext, Quot.sound}` |
| [`SphericalBlindSpot.lean`](../lean/SphericalBlindSpot.lean) (`T4`) | `covering_volume_lower_bound`, `exists_uncovered_voronoi_hole`, `abstract_voronoi_hole_obstruction`, `cauchy_schwarz_int`, `polar_polytope_covering_bound`, `s3_cross_polytope_facet_cert` | `⊆ {propext, Quot.sound}` |

- **7/7 Failing Negative Controls (`lean/neg/*.lean`, `rc = 1`):** `neg_triangle_ineq_dropped_gonzalez.lean`, `neg_unweighted_trash_outlier_waste.lean`, `neg_supermodular_kernel_breaks_diminishing.lean`, `neg_negative_weight_breaks_monotonicity.lean`, `neg_basin_smaller_than_covering_radius.lean`, `neg_vol_bound_under_covered.lean`, `neg_polar_convexity_violated.lean`.
- **5/5 Z3 (`QF_LRA`/`QF_NRA`) & SymPy Proofs ([`verify_z3.py`](../src/cover_ttc/verify_z3.py)):** Every proof verifies anti-vacuity `sat(hypotheses)` before `unsat(hypotheses ∧ ¬claim)`, tight sharpness witnesses (`sat`), and dropped-hypothesis counterexamples (`sat`).

---

## 2. Phase 1a — Zero-Dep C++20 `AVX-512` / POSIX Engine (`Ryzen 7 9800X3D`, `0 B` GPU)

Pinned to [`phase1_simd_bench.json`](../results/phase1/phase1_simd_bench.json) (MSVC `/O2 /arch:AVX512 /std:c++20 /fp:precise` on Windows; POSIX `g++ -O3 -std=c++20 -ffp-contract=off -fPIC -shared -Wl,-Bsymbolic` with `/proc/cpuinfo`-gated AVX-512 on Linux):

| Benchmark | Shape | AVX-512 Median | Baseline Median | Speedup | Index Mismatches |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Support-Gated FP (100k)** | `N=100,000, d=64, k=16` | **`29.27 ms`** | `52.09 ms` (C++ scalar) | **`1.78x`** | **`0 / 16`** |
| **CELF Target Q-Cover (100k)** | `N=100,000, M_ref=256, k=16` | **`629.94 ms`** | `992.71 ms` (C++ scalar) | **`1.58x`** | **`0 / 16`** (`11.4%` evals) |
| **CELF Self-Cover vs Naive C++** | `N=2,048, d=64, k=32` | **`55.08 ms`** | `2,722.54 ms` (C++ naive) | **`49.43x`** | **`0 / 32`** (`10.1%` evals) |
| **CELF Self-Cover vs Naive NumPy** | `N=2,048, d=64, k=32` | **`55.08 ms`** | `79.23 ms` (NumPy naive) | **`1.44x`** | **`0 / 32`** |
| **CELF AVX-512 vs CELF Scalar** | `N=2,048, d=64, k=32` | **`55.08 ms`** | `95.29 ms` (C++ CELF scalar) | **`1.73x`** | **`0 / 32`** |
| **Cross-Language Parity & Voronoi** | `N=512` + $`S^3`$ Voronoi | Exact parity | Python / C++ scalar | — | **`0` (`0.0 rad` diff)** |

---

## 3. Phase 0 — Multi-Basin `Pass@k` (Suite A), Evo + `PACE` (Suite B) & Stereological Audit (Suite C)

Pinned to [`phase0_benchmarks.json`](../results/phase0/phase0_benchmarks.json) and [`PHASE0_SUMMARY.md`](../results/phase0/PHASE0_SUMMARY.md) (`n_boot = 5,000`, `0 B` GPU):

### Suite A: Sealed-Holdout Multi-Basin + Trash-Outlier `Pass@k` (`200` Blind Trials, `M = 128, d = 16`)

Dev-calibrated (`50` dev trials): `tau = 0.5074`, `sigma = 1.3734`.

| Policy | `Pass@4` | `Δ@4` vs `iid` | `Pass@8` | `Δ@8` vs `iid` (`p`) | Trash@8 | Plausible $`\hat{\rho}_8`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `0.0%` | `-42.0 pp` | `0.0%` | `-75.5 pp` (`1.0000`) | `0.0%` | `97.0°` |
| `iid_bon` | `42.0%` | baseline | `75.5%` | baseline | `9.2%` | `83.8°` |
| `pure_gonzalez` *(Neg-Control)* | `44.0%` | `+2.0 pp` | `94.5%` | `+19.0 pp` (`0.0002`) | **`54.2%`** | `64.6°` |
| `logdet_dpp` | `94.5%` | `+52.5 pp` | `100.0%` | `+24.5 pp` (`0.0002`) | `0.0%` | `56.1°` |
| `certified_template_S3` | `72.0%` | `+30.0 pp` | `99.5%` | `+24.0 pp` (`0.0002`) | `0.0%` | `64.1°` |
| `weighted_k_center` (Plesník) | `97.5%` | `+55.5 pp` | `100.0%` | `+24.5 pp` (`0.0002`) | `0.0%` | `56.4°` |
| **`celf_qcover` (Mode 2)** | **`98.5%`** | **`+56.5 pp`** | **`100.0%`** | **`+24.5 pp` (`0.0002`)** | **`0.0%`** | `54.1°` |
| **`support_gated_fp` (Mode 1)** | **`100.0%`** | **`+58.0 pp`** | **`100.0%`** | **`+24.5 pp` (`0.0002`)** | **`0.0%`** | **`50.7°`** |

- **Isotropic Uniform-Sphere Negative Control (`k = 8`, `120` blind trials):** `iid_bon = 73.3%`, `support_gated_fp = 73.3%` (`+0.0 pp`, `p = 0.526`), `celf_qcover = 75.0%` (`+1.7 pp`, `p = 0.411`) — clean symmetry collapse with zero hallucinated gain.

### Suite B: Evolutionary Search Pool Diversity + `PACE` Selective Verification (`200` Blind Trials, `k = 8`)

Dev-calibrated (`40` dev trials): `tau = 0.4827`, `sigma = 1.3731`, `4` graded solution basins, `80` verifier tasks, `PACE` $`\alpha = 0.05`$:

| Selector | Hit Any Solution | Unique Basins / `4` (`p`) | Trash Waste | `PACE` Call Savings | `PACE` Certified Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `0.0%` | `0.00` (`1.0000`) | `0.0%` | `0.0%` | `0.0%` |
| `iid_bon` | `95.5%` | `2.04` (baseline) | `10.6%` | `39.9%` | `95.5%` |
| `pure_gonzalez` *(Neg-Control)* | `100.0%` | `3.32` (`0.0002`) | **`46.0%`** | `47.2%` | `100.0%` |
| `q_cover_template_s3` | `100.0%` | `3.56` (`0.0002`) | `0.0%` | `35.3%` | `100.0%` |
| `q_cover_celf` | `100.0%` | `3.99` (`0.0002`) | `0.0%` | `31.0%` | `100.0%` |
| `q_cover_weighted_kcenter` | `100.0%` | `4.00` (`0.0002`) | `0.0%` | `36.7%` | `100.0%` |
| **`q_cover_support_fp`** | **`100.0%`** | **`4.00` (`0.0002`)** | **`0.0%`** | `22.9%` | **`100.0%`** |

### Suite C: Stereological Blind-Spot & Coreset Audit (`768d` `embeddinggemma-2`, `0 B` GPU)

| Dataset (`768d`) | `N` | $`S^3`$ Empirical $`\hat{\rho}`$ | Volume LB | Rogers UB | Certified $`S^3`$ (`N=64`) | Blind-Holdout Coreset Highlight (`n_boot = 5,000`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `gsm8k` | `1,319` | `26.9°` | `8.8°` | `23.5°` | `28.9°` | `10%`: `Q-Cover FP` `40.6°` vs `Random` `43.9°` (`p = 0.075`) |
| `ifeval` | `541` | **`35.1°`** | `11.8°` | `31.9°` | `28.9°` | **`10%`/`20%`:** `Q-Cover CELF` beats `Random` (`p = 0.0002`), `sg_err` `-23%` to `-29%` |
| `arc_challenge` | `1,172` | `28.8°` | `9.1°` | `24.4°` | `28.9°` | `20%`: `Q-Cover FP` `48.1°` vs `Random` `49.4°` (`p = 0.0296`) |
| `hippo_ai_papers` | `1,200` | **`43.1°`** | `9.1°` | `24.2°` | `28.9°` | `5%`: `Q-Cover FP` `49.8°` vs `Random` `51.5°` (`p = 0.0272`) |
| `hippo_math_canon` | `1,200` | **`44.8°`** | `9.1°` | `24.2°` | `28.9°` | **`5%`/`10%`:** `Q-Cover CELF` beats `Random` (`p <= 0.0004`), `sg_err` `-39%` to `-49%` |

---

## 4. Phase 1b — Real `Qwen2.5-0.5B-Instruct` Offline CPU Rollouts (`0 B` GPU)

Pinned to [`phase1_qwen_results.json`](../results/phase1/phase1_qwen_results.json) and [`PHASE1_SUMMARY.md`](../results/phase1/PHASE1_SUMMARY.md): strictly offline (`local_files_only=True`), CPU `bfloat16`, Ollama `size_vram == 0` pre/post, `16` dev calibration + `64` blind holdout problems each on `GSM8K` (exact numeric verifier) and `IFEval` (exact programmatic constraint verifier), `M = 16`, `k in {2, 4, 8}`, `48`-token zero-lookahead prefix pruning, `max_new_tokens = 256`, `n_boot = 5,000`.

### 4.1 `GSM8K` (`64` Blind Holdout; `Pass@1 = 25.2%`, `Oracle@16 = 73.4%`, mean len `210.1` tok)

Dev-calibrated (`16` dev): `tau_full = 0.5540`, `sigma_full = 0.5300`, `tau_prefix = 0.4436`, `sigma_prefix = 0.5916`.

#### Post-Pool Selection (`896d` full hidden states, `k = 2, 4, 8`)

| Policy | `Pass@2` (`Δ` iid, `p`) | `Pass@4` (`Δ` iid, `p`) | `Pass@8` (`Δ` iid, `p`) | Trash@4 | Malformed@4 | Plausible $`\hat{\rho}_4`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `48.4%` (`+18.8`, `0.0004`) | `57.8%` (`+10.9`, `0.0636`) | `67.2%` (`+6.2`, `0.2040`) | `0.4%` | `0.0%` | `21.4°` |
| `iid_bon` | `29.7%` (baseline) | `46.9%` (baseline) | `60.9%` (baseline) | `22.7%` | `1.2%` | `19.7°` |
| `pure_gonzalez` | `40.6%` (`+10.9`, `0.0764`) | `53.1%` (`+6.2`, `0.3491`) | `64.1%` (`+3.1`, `0.5527`) | `29.3%` | `3.1%` | `18.2°` |
| `logdet_dpp` | `42.2%` (`+12.5`, `0.0180`) | `51.6%` (`+4.7`, `0.5023`) | `59.4%` (`-1.6`, `0.8338`) | `16.4%` | `2.3%` | `17.8°` |
| **`support_gated_fp`** | **`45.3%`** (`+15.6`, `0.0056`) | `53.1%` (`+6.2`, `0.3107`) | `65.6%` (`+4.7`, `0.3379`) | **`0.4%`** | **`0.0%`** | **`16.1°`** |
| **`celf_qcover`** | **`42.2%`** (`+12.5`, `0.0492`) | `51.6%` (`+4.7`, `0.4707`) | `65.6%` (`+4.7`, `0.3483`) | **`0.4%`** | **`0.0%`** | `16.8°` |
| **`weighted_k_center`** | **`46.9%`** (`+17.2`, `0.0020`) | **`56.2%`** (`+9.4`, `0.0976`) | **`68.8%`** (`+7.8`, `0.0640`) | **`0.4%`** | **`0.0%`** | `16.5°` |
| **`certified_template_S3`** | **`48.4%`** (`+18.8`, `0.0016`) | **`56.2%`** (`+9.4`, `0.1316`) | `67.2%` (`+6.2`, `0.2503`) | **`0.4%`** | **`0.0%`** | `18.4°` |

#### 48-Token Mid-Prefix Branch Pruning (`M = 16 -> k`, zero lookahead)

| Policy | `Pass@2` (`Δ` iid / `top`, `p` iid) | Sav@2 | `Pass@4` (`Δ` iid / `top`) | Sav@4 | `Pass@8` | Trash@4 | Plausible $`\hat{\rho}_4`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `37.5%` (`+7.8` / `0.0`, `0.0624`) | `67.2%` | `46.9%` (`0.0` / `0.0`) | `56.5%` | `59.4%` | `0.0%` | `24.8°` |
| `iid_bon` | `29.7%` (baseline) | `67.8%` | `46.9%` (baseline) | `57.7%` | `60.9%` | `16.4%` | `22.8°` |
| `pure_gonzalez` | `37.5%` (`+7.8` / `0.0`, `0.1180`) | `69.4%` | `46.9%` (`0.0` / `0.0`) | `60.4%` | `56.2%` | `21.1%` | `18.9°` |
| `logdet_dpp` | `37.5%` (`+7.8` / `0.0`, `0.1124`) | `68.4%` | `43.8%` (`-3.1` / `-3.1`) | `59.9%` | `56.2%` | `11.3%` | `18.6°` |
| **`support_gated_fp`** | **`39.1%`** (`+9.4` / `+1.6`, `0.0596`) | `68.0%` | **`53.1%`** (`+6.2` / `+6.2`) | **`57.9%`** | `57.8%` | **`0.0%`** | **`17.3°`** |
| **`celf_qcover`** | **`46.9%`** (**`+17.2`** / `+9.4`, **`0.0072`**) | **`67.3%`** | **`53.1%`** (`+6.2` / `+6.2`) | **`57.7%`** | **`60.9%`** | **`0.0%`** | `19.2°` |

### 4.2 `IFEval` (`64` Blind Holdout; `Pass@1 = 19.1%`, `Oracle@16 = 50.0%`, mean len `178.7` tok) — Honest Boundary

Dev-calibrated (`16` dev): `tau_full = 0.2176`, `sigma_full = 0.8135`, `tau_prefix = 0.2120`, `sigma_prefix = 0.8623`.

| Stage & Policy (`k = 4`) | `Pass@4` | `Δ` vs `iid` (`p`) | `Δ` vs `top_prm` (`p`) | Sav@4 | Trash@4 | Plausible $`\hat{\rho}_4`$ (`p` vs `iid`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Post-Pool `top_prm` | `34.4%` | `-4.7 pp` (`0.4783`) | `+0.0 pp` | — | `5.5%` | `21.8°` (`0.0008`) |
| Post-Pool `iid_bon` | `39.1%` | baseline | `+4.7 pp` (`0.4407`) | — | `27.0%` | `27.1°` (baseline) |
| Post-Pool `pure_gonzalez` | `42.2%` | `+3.1 pp` (`0.6195`) | `+7.8 pp` (`0.1768`) | — | `27.0%` | `20.6°` (`0.0002`) |
| Post-Pool `logdet_dpp` | `42.2%` | `+3.1 pp` (`0.5891`) | `+7.8 pp` (`0.0712`) | — | `20.3%` | `20.0°` (`0.0002`) |
| Post-Pool `support_gated_fp` | `37.5%` | `-1.6 pp` (`0.8826`) | `+3.1 pp` (`0.5447`) | — | `5.5%` | **`17.4°`** (`0.0002`) |
| Post-Pool `celf_qcover` | `35.9%` | `-3.1 pp` (`0.6167`) | `+1.6 pp` (`0.8218`) | — | `5.5%` | `18.2°` (`0.0002`) |
| Prefix-48 `top_prm` | `31.2%` | `-7.8 pp` (`0.0148`) | `+0.0 pp` | `50.1%` | `5.1%` | `26.7°` (`0.1072`) |
| Prefix-48 `iid_bon` | `39.1%` | baseline | `+7.8 pp` (`0.0120`) | `49.9%` | `24.6%` | `28.6°` (baseline) |
| Prefix-48 `pure_gonzalez` | `42.2%` | `+3.1 pp` (`0.5679`) | `+10.9 pp` (`0.0340`) | `49.9%` | `21.5%` | `22.2°` (`0.0002`) |
| Prefix-48 `logdet_dpp` | `43.8%` | `+4.7 pp` (`0.2388`) | `+12.5 pp` (`0.0008`) | `50.5%` | `16.4%` | `22.0°` (`0.0002`) |
| Prefix-48 `support_gated_fp` | `35.9%` | `-3.1 pp` (`0.5999`) | `+4.7 pp` (`0.3367`) | `50.2%` | `5.1%` | **`19.9°`** (`0.0002`) |
| Prefix-48 `celf_qcover` | `31.2%` | `-7.8 pp` (`0.1712`) | `+0.0 pp` (`1.0000`) | `50.0%` | `5.1%` | `20.7°` (`0.0002`) |

**Honest Interpretation (`W4`):** On `IFEval` with a `0.5B` model, raw sequence log-probability is *negatively* correlated with unusual structural constraints (`ALL CAPS`, no commas, `<<Title>>`, `******`), causing `top_prm` (`31.2%`) to underperform random `iid_bon` (`39.1%`, `p = 0.0148`). Although `support_gated_fp` still delivers the tightest plausible covering radius on every budget (`17.4°` vs `27.1°`, `p = 0.0002`) and improves over `top_prm` (`+4.7 pp` prefix, `+3.1 pp` post-pool), hard likelihood gating filters out valid low-probability constraint-compliant rollouts where unconstrained `logdet_dpp` (`43.8%`) and `pure_gonzalez` (`42.2%`) succeed. This confirms empirically that support gating requires a task-aligned quality scorer (e.g., a trained PRM or verifier signal) rather than raw small-LM perplexity when surface-form constraints oppose natural-language likelihood.
