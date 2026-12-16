# Cover-TTC (`D1` + `D2`) — Phase 0 Verification & Benchmark Summary (Strictly `0 B` GPU)

- **Repository:** `cover-ttc` (standalone Phase 0 verification baseline prior to Phase 1)
- **GPU Wall (`H1`):** `CUDA_VISIBLE_DEVICES="-1"`, Ollama `size_vram == 0` verified before, during, and after all runs
- **Statistical Rigor (`H5`):** Contiguous non-overlapping dev/holdout split manifests sealed under `results/holdout_manifests/` prior to calibrating $\tau$, $\sigma$, PCA bases, or coresets; `n_boot = 5,000` paired cluster bootstrap 95% CIs

---

## 1. Pillar I — Pure `Init`-Only Lean 4.37.0 Proofs (`T1`–`T4`) & 7 Failing Negative Controls

All 4 positive files compile standalone under `lean -D warningAsError=true -D warn.sorry=true` and `lake build` (`17/17` jobs) with **`0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` `grind`, `0` `Classical.choice`**:

| File | Theorems Proved | `#print axioms` Footprint |
| :--- | :--- | :--- |
| `lean/MetricCovering.lean` (`T1`) | `fin_pigeonhole`, `gonzalez_two_approx`, `deterministic_basin_hit`, `gonzalez_deterministic_basin_hit`, `gonzalez_two_approx_sharp` | `⊆ {propext, Quot.sound}` (`[]` on sharpness) |
| `lean/SupportGateDominance.lean` (`T2`) | `supportGated_zero_trash`, `antiTrash_dominance`, `plesnik_weighted_two_approx` | `⊆ {propext, Quot.sound}` (`[]` on dominance) |
| `lean/SubmodularQCover.lean` (`T3`) | `F_cons_eq_add_gain`, `F_monotone`, `submodular_gain_antitone`, `submodular_crossing`, `greedy_finite_k_bound`, `euler_sandwich`, `greedy_universal_euler_bound` | `⊆ {propext, Quot.sound}` |
| `lean/SphericalBlindSpot.lean` (`T4`) | `covering_volume_lower_bound`, `exists_uncovered_voronoi_hole`, `abstract_voronoi_hole_obstruction`, `cauchy_schwarz_int`, `polar_polytope_covering_bound`, `s3_cross_polytope_facet_cert` | `⊆ {propext, Quot.sound}` |

**All 7 Failing Negative Controls (`lean/neg/*.lean`):** `7 / 7` exit `rc = 1` with explicit kernel elaboration refutation (`Tactic 'decide' proved that the proposition ... is false`):
1. `neg_triangle_ineq_dropped_gonzalez.lean`
2. `neg_unweighted_trash_outlier_waste.lean`
3. `neg_supermodular_kernel_breaks_diminishing.lean`
4. `neg_negative_weight_breaks_monotonicity.lean`
5. `neg_basin_smaller_than_covering_radius.lean`
6. `neg_vol_bound_under_covered.lean`
7. `neg_polar_convexity_violated.lean`

**Z3 (`QF_LRA`/`QF_NRA`) & SymPy (`src/cover_ttc/verify_z3.py`):** `5 / 5` checks PASS with anti-vacuity `sat(hypotheses)` verified before `unsat(hypotheses ∧ ¬claim)`, tight sharpness witnesses (`sat`), and dropped-hypothesis negative controls (`sat`).

---

## 2. Suite A — Sealed-Holdout Multi-Basin + Trash-Outlier `Pass@k` (`n_boot = 5,000`)

Calibrated strictly on `50` dev trials (`tau = 0.5074`, `sigma = 1.3734`), evaluated on `200` sealed blind trials (`M = 128`, `d = 16`, `60%` dominant wrong mode, `10%` `q ≈ 0` trash outliers):

| Policy (`k = 8`) | `Pass@8` | `Δ` vs `iid_bon` | `p`-value | Trash Picks / `8` | Plausible $\hat{\rho}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `0.0%` | `-75.5 pp` | `1.0000` | `0.00` (`0.0%`) | `97.0°` |
| `iid_bon` | `75.5%` | baseline | — | `0.74` (`9.2%`) | `83.8°` |
| `pure_gonzalez` *(Neg-Control)* | `94.5%` | `+19.0 pp` | `0.0002` | **`4.34` (`54.2%` wasted)** | `64.6°` |
| `logdet_dpp` | `100.0%` | `+24.5 pp` | `0.0002` | `0.00` (`0.0%`) | `56.1°` |
| `certified_template_S3` | `99.5%` | `+24.0 pp` | `0.0002` | `0.00` (`0.0%`) | `64.1°` |
| `weighted_k_center` (Plesník) | `100.0%` | `+24.5 pp` | `0.0002` | `0.00` (`0.0%`) | `56.4°` |
| **`celf_qcover` (`Q-Cover` Mode 2)** | **`100.0%`** | **`+24.5 pp`** | **`0.0002`** | **`0.00` (`0.0%`)** | `54.1°` |
| **`support_gated_fp` (`Q-Cover` Mode 1)** | **`100.0%`** | **`+24.5 pp`** | **`0.0002`** | **`0.00` (`0.0%`)** | **`50.7°`** |

- At `k = 4`: `support_gated_fp` hits **`100.0%`** vs `iid_bon` `42.0%` (**`+58.0 pp`**, `p = 0.0002`, `0.0%` trash); `celf_qcover` hits **`98.5%`** (**`+56.5 pp`**, `p = 0.0002`, `0.0%` trash); `pure_gonzalez` wastes **`46.6%`** on trash.
- **Isotropic Uniform-Sphere Negative Control (`k = 8`, `120` blind trials):** `iid_bon = 73.3%`, `support_gated_fp = 73.3%` (`+0.0 pp`, `p = 0.526`), `celf_qcover = 75.0%` (`+1.7 pp`, `p = 0.411`) — clean symmetry collapse with zero Goodhart hallucination.

---

## 3. Suite B — Evolutionary Search Pool Diversity + `PACE` Selective Verification

Calibrated on `40` dev trials (`tau = 0.4827`, `sigma = 1.3731`), evaluated on `200` sealed blind trials (`M = 128`, `k = 8`, `4` graded solution basins, `80` verifier tasks, `PACE` $\alpha = 0.05$, `n_boot = 5,000`):

| Selector | Hit Any Solution | Unique Basins / `4` | `p`-val (Basins) | Trash Waste | `PACE` Call Savings | `PACE` Certified Top-1 Solution |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `0.0%` | `0.00` | `1.0000` | `0.0%` | `0.0%` | `0.0%` |
| `iid_bon` | `95.5%` | `2.04` | baseline | `10.6%` | `39.9%` | `95.5%` |
| `pure_gonzalez` *(Neg-Control)* | `100.0%` | `3.32` | `0.0002` | **`46.0%`** | `47.2%` | `100.0%` |
| `q_cover_template_s3` | `100.0%` | `3.56` | `0.0002` | `0.0%` | `35.3%` | `100.0%` |
| `q_cover_celf` | `100.0%` | `3.99` | `0.0002` | `0.0%` | `31.0%` | `100.0%` |
| `q_cover_weighted_kcenter` | `100.0%` | `4.00` | `0.0002` | `0.0%` | `36.7%` | `100.0%` |
| `q_cover_support_fp` | `100.0%` | `4.00` | `0.0002` | `0.0%` | `22.9%` | `100.0%` |

---

## 4. Suite C — Stereological Blind-Spot & Coreset Audit (Real `768d` `embeddinggemma-2` Embeddings)

All HF datasets (`GSM8K` `1,319`, `IFEval` `541`, `ARC-Challenge` `1,172`) were embedded locally at `0 B` GPU (`num_gpu: 0`, `size_vram == 0`), paired with zero-write temp-copy reads of Hippo SQLite indexes (`ai-papers-rag` `1,200`, `math-canon-rag` `1,200`):

| Dataset (`768d`) | $N$ | $S^3$ Empirical $\hat{\rho}$ | Volume LB | Rogers UB | Certified $S^3$ ($N=64$) | Key Blind-Holdout Coreset Result (`n_boot = 5,000`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `gsm8k` | `1,319` | `26.9°` | `8.8°` | `23.5°` | `28.9°` | `10%`: `Q-Cover FP` `40.6°` vs `Random` `43.9°` (`p = 0.075`) |
| `ifeval` | `541` | **`35.1°`** | `11.8°` | `31.9°` | `28.9°` | **`10%` & `20%`: `Q-Cover CELF` beats `Random` (`51.3°` vs `51.6°`, `50.5°` vs `50.8°`, `p = 0.0002 < 0.001`)**; `sg_err` `-23%` to `-29%` |
| `arc_challenge` | `1,172` | `28.8°` | `9.1°` | `24.4°` | `28.9°` | `20%`: `Q-Cover FP` `48.1°` vs `Random` `49.4°` (`p = 0.0296`) |
| `hippo_ai_papers` | `1,200` | **`43.1°`** | `9.1°` | `24.2°` | `28.9°` | `5%`: `Q-Cover FP` `49.8°` vs `Random` `51.5°` (`p = 0.0272`) |
| `hippo_math_canon` | `1,200` | **`44.8°`** | `9.1°` | `24.2°` | `28.9°` | **`5%` & `10%`: `Q-Cover CELF` beats `Random` (`42.1°` vs `43.4°`, `p = 0.0002`; `42.0°` vs `43.8°`, `p = 0.0004 < 0.001`)**; `sg_err` `-39%` to `-49%` |

---

## 5. Final Verification Gate

- `pytest -v`: **31 passed, 0 failed** (includes all 4 Lean positive proofs + axiom checks, all 7 Lean `rc = 1` negative controls, all 5 Z3/SymPy proofs, `rc = 3` checkpoint check, algorithms, Suite B, Suite C, `AgentEvolveCoverAdapter`, and Ollama `size_vram == 0`).
- `ruff check src benchmarks tests`: **0 errors**
- `ruff format --check src benchmarks tests`: **15 files formatted**
- `ty check src benchmarks tests`: **All checks passed**
- `lake build` (`lean/`): **17/17 jobs passed**
- `git rev-list --all --count`: **0 commits** (stopped before `git commit` and Phase 1)
