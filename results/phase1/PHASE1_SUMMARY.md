# Cover-TTC (`D1` + `D2`) — Phase 1 Verification & Qwen2.5-0.5B CPU Summary (`0 B` GPU)

- **Model & Execution:** `Qwen/Qwen2.5-0.5B-Instruct` strictly offline (`local_files_only=True`, `CUDA_VISIBLE_DEVICES='-1'`, CPU `bfloat16`)
- **GPU Telemetry (`W1`):** Ollama `size_vram` pre = `0 B`, post = `0 B`
- **Protocol (`W4`):** `16` dev calibration + `64` blind holdout problems each on `GSM8K` and `IFEval` (`160` total, `M = 16`, `k in {2,4,8}`, `48`-token prefix pruning, `max_new_tokens = 256`, `n_boot = 5000` paired cluster CIs)

## 1. Phase 1a — Zero-Dep C++20 `AVX-512` Native Engine (`0 B` GPU)

- **100,000-Candidate Support-Gated FP Parity:** `0` mismatches (`29.27 ms` AVX-512 vs `52.09 ms` scalar, `1.78x`)
- **100,000-Candidate CELF Parity (`M_ref = 256`):** `0` mismatches
- **CELF AVX-512 Speedup (`N = 2048, k = 32`):** **`49.43x`** vs C++ scalar naive (`55.08 ms` vs `2722.54 ms`; `1.44x` vs NumPy naive; `0` index mismatches across all four implementations)

## 2. Phase 1b — Real `Qwen2.5-0.5B-Instruct` Sealed Blind Holdouts (`64` Each)

### `GSM8K` (`16` dev -> `64` blind holdout; `Pass@1 = 25.2%`, `Oracle@16 = 73.4%`, mean len `210.1` tok)

Dev-calibrated thresholds: `tau_full = 0.5540`, `sigma_full = 0.5300`, `tau_prefix = 0.4436`, `sigma_prefix = 0.5916`.

**Post-Pool Selection (`k = 4`, full `896d` hidden states):**

| Policy | `Pass@4` | `Δ` vs `iid` | `p` vs `iid` | `Δ` vs `top_prm` | Trash Rate | Malformed | Plausible $\hat{\rho}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `57.8%` | `+10.9 pp` | `0.0636` | `+0.0 pp` | `0.4%` | `0.0%` | `21.4°` |
| `iid_bon` | `46.9%` | `+0.0 pp` | `—` | `-10.9 pp` | `22.7%` | `1.2%` | `19.7°` |
| `pure_gonzalez` | `53.1%` | `+6.2 pp` | `0.3491` | `-4.7 pp` | `29.3%` | `3.1%` | `18.2°` |
| `logdet_dpp` | `51.6%` | `+4.7 pp` | `0.5023` | `-6.2 pp` | `16.4%` | `2.3%` | `17.8°` |
| `support_gated_fp` | `53.1%` | `+6.2 pp` | `0.3107` | `-4.7 pp` | `0.4%` | `0.0%` | `16.1°` |
| `celf_qcover` | `51.6%` | `+4.7 pp` | `0.4707` | `-6.2 pp` | `0.4%` | `0.0%` | `16.8°` |
| `weighted_k_center` | `56.2%` | `+9.4 pp` | `0.0976` | `-1.6 pp` | `0.4%` | `0.0%` | `16.5°` |
| `certified_template_S3` | `56.2%` | `+9.4 pp` | `0.1316` | `-1.6 pp` | `0.4%` | `0.0%` | `18.4°` |

**48-Token Mid-Prefix Branch Pruning (`M = 16 -> k = 4`, zero lookahead):**

| Policy | `Pass@4` | `Δ` vs `iid` | `Δ` vs `top_prm` | Realized Token Savings | Trash Rate | Plausible $\hat{\rho}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `46.9%` | `+0.0 pp` | `+0.0 pp` | `56.5%` | `0.0%` | `24.8°` |
| `iid_bon` | `46.9%` | `+0.0 pp` | `+0.0 pp` | `57.7%` | `16.4%` | `22.8°` |
| `pure_gonzalez` | `46.9%` | `+0.0 pp` | `+0.0 pp` | `60.4%` | `21.1%` | `18.9°` |
| `logdet_dpp` | `43.8%` | `-3.1 pp` | `-3.1 pp` | `59.9%` | `11.3%` | `18.6°` |
| `support_gated_fp` | `53.1%` | `+6.2 pp` | `+6.2 pp` | `57.9%` | `0.0%` | `17.3°` |
| `celf_qcover` | `53.1%` | `+6.2 pp` | `+6.2 pp` | `57.7%` | `0.0%` | `19.2°` |

### `IFEVAL` (`16` dev -> `64` blind holdout; `Pass@1 = 19.1%`, `Oracle@16 = 50.0%`, mean len `178.7` tok)

Dev-calibrated thresholds: `tau_full = 0.2176`, `sigma_full = 0.8135`, `tau_prefix = 0.2120`, `sigma_prefix = 0.8623`.

**Post-Pool Selection (`k = 4`, full `896d` hidden states):**

| Policy | `Pass@4` | `Δ` vs `iid` | `p` vs `iid` | `Δ` vs `top_prm` | Trash Rate | Malformed | Plausible $\hat{\rho}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `34.4%` | `-4.7 pp` | `0.4783` | `+0.0 pp` | `5.5%` | `0.0%` | `21.8°` |
| `iid_bon` | `39.1%` | `+0.0 pp` | `—` | `+4.7 pp` | `27.0%` | `0.0%` | `27.1°` |
| `pure_gonzalez` | `42.2%` | `+3.1 pp` | `0.6195` | `+7.8 pp` | `27.0%` | `0.0%` | `20.6°` |
| `logdet_dpp` | `42.2%` | `+3.1 pp` | `0.5891` | `+7.8 pp` | `20.3%` | `0.0%` | `20.0°` |
| `support_gated_fp` | `37.5%` | `-1.6 pp` | `0.8826` | `+3.1 pp` | `5.5%` | `0.0%` | `17.4°` |
| `celf_qcover` | `35.9%` | `-3.1 pp` | `0.6167` | `+1.6 pp` | `5.5%` | `0.0%` | `18.2°` |
| `weighted_k_center` | `34.4%` | `-4.7 pp` | `0.4723` | `+0.0 pp` | `5.5%` | `0.0%` | `18.1°` |
| `certified_template_S3` | `37.5%` | `-1.6 pp` | `0.8830` | `+3.1 pp` | `5.5%` | `0.0%` | `19.8°` |

**48-Token Mid-Prefix Branch Pruning (`M = 16 -> k = 4`, zero lookahead):**

| Policy | `Pass@4` | `Δ` vs `iid` | `Δ` vs `top_prm` | Realized Token Savings | Trash Rate | Plausible $\hat{\rho}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_prm` | `31.2%` | `-7.8 pp` | `+0.0 pp` | `50.1%` | `5.1%` | `26.7°` |
| `iid_bon` | `39.1%` | `+0.0 pp` | `+7.8 pp` | `49.9%` | `24.6%` | `28.6°` |
| `pure_gonzalez` | `42.2%` | `+3.1 pp` | `+10.9 pp` | `49.9%` | `21.5%` | `22.2°` |
| `logdet_dpp` | `43.8%` | `+4.7 pp` | `+12.5 pp` | `50.5%` | `16.4%` | `22.0°` |
| `support_gated_fp` | `35.9%` | `-3.1 pp` | `+4.7 pp` | `50.2%` | `5.1%` | `19.9°` |
| `celf_qcover` | `31.2%` | `-7.8 pp` | `+0.0 pp` | `50.0%` | `5.1%` | `20.7°` |

