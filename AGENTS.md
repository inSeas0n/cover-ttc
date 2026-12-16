# cover-ttc — Agent Build & Verification Invariants
<!-- governance: audience=agent authority=normative lifecycle=current mutation=human-approved -->

- **Strict 0 B GPU Default:** Run all tests, benchmarks, and CLI commands with `CUDA_VISIBLE_DEVICES=-1` and `PYTHONUTF8=1`. Never allocate GPU VRAM in `v1.0.0`.
- **Primary Verification:** Run `CUDA_VISIBLE_DEVICES=-1 uv run --no-sync ruff check src benchmarks tests && uv run --no-sync ty check --python-platform win32 src benchmarks tests && uv run --no-sync ty check --python-platform linux src benchmarks tests && uv run --no-sync python -m pytest -v` before committing.
- **Lean Kernel Gate (`leanprover/lean4:v4.37.0`):** Run `cd lean && lake build` and verify all 4 positive proofs (`T1`–`T4`, 21 audited theorems) pass with `0` `sorry`/`Mathlib`/`native_decide` and all `7/7` `lean/neg/*.lean` controls fail with `rc = 1`.
- **Native Engine Parity:** Keep `include/cover_ttc/*.hpp` zero-dependency C++20 with `/fp:precise` / `-ffp-contract=off` and deterministic lowest-index tie-breaking (`0` mismatches scalar vs AVX-512 across `100,000` candidates).
- **Archival Hygiene:** Keep all tracked text files LF-only (`\n`), exclude `*.npy` and `*.pdf` from git, keep zero machine-local Windows or home-directory paths in tracked files, and regenerate `SHA256SUMS.txt` via `agy-verify.exe publish-audit --write-sha256sums --check-staging-meta --repo cover-ttc`.
- **Zenodo Archival Safety:** Commit README/docs/SVG/DOI polish to `main` only; never mint a new release tag unless shipping a versioned scientific or code release.
- **Machine Index:** See `llms.txt` for epistemic tiers, verified paths, and archival DOI metadata.
