# Swarm Draft PR Integration Matrix — 2026-12-29 (`S2-12` Final — `0` Regressions)

**Domain:** S2 (`bug-and-slop-hunter`, task `S2-12`)
**Base:** `origin/main` = `3ff68a8` (`PR #57` already merged into `origin/main`)
**PRs covered (V1-R3 `17/17 FIX_VERIFIED` + `S2-12` green):** `#64, #62, #63, #61, #65, #66, #67`

## Final Verified Inventory

| PR | Branch | Final Head SHA | Files | Notes |
|---:|---|---|---:|---|
| #64 | `wip/fix-36-triton-hook-guards` | `adc680c0` | 3 | S1 (`#36`, `[NEEDS rima MX150 SMOKE]`; pushed `origin/` PR head) |
| #62 | `wip/fix-37-38-39-40-moe-guards` | `d8b8e8b04524f01459cd68cbd899856096398fe2` | 5 | S2 (`#37–#40`, updated `tests/test_phase4b_moe.py:1418,1421` shape-keyed parity lookup) |
| #63 | `wip/phase5-package-prep` | `6cd2c8a2` | 2 | S1 (Phase 5 `package.py` prep) |
| #61 | `wip/fix-p0-p1-p2-guards` | `6b88d192` | 7 | S2 (`#58, #60, #49, #51, #52, #56`, Bash 3.2 `check_secrets.sh`) |
| #65 | `wip/fix-48-50-53-bench` | `e69af8a1648dc2c7ed53445f9737dbbf207d5d92` | 6 | S2 (`#48, #50, #53`, bench `try/finally`, disjoint 2-doc `tests/test_t0_cache.py` fixture) |
| #66 | `wip/fix-59-54-55-slop` | `d263f91dc9de2e5a6a2d6d879b3d4f0c87ca5162` | 2 | S2 (`#59, #54, #55` + `--force-hashing` removal) |
| #67 | `wip/swarm-s3-fuzz-evals` | `2ca9838fcc54ab077695dc3b939817b23c2e6af4` | 8 | S3 (fuzzing, mutation hardening, `eval_v2+`) |

## Pairwise Conflicts & Exact Resolution

- **Sole conflict across all 7 PRs:** **`#61 × #66`** in `tools/run_phase4b_moe.py` (trivial 1-hunk adjacent line): keep `#61`'s `try/finally` around `stack.restore_unselected(optimizer)` and `#66`'s `completed_step_indices.append(int(local_step))` immediately after `finally:`.
- All other overlapping pairs (`#62 × #63` `package.py`, `#61 × #65` `cl_ruler.py` / `tracer.py`) are **`CLEAN`**.

## Recommended Merge Order

1. **`#64`** (`adc680c0`)
2. **`#62`** (`d8b8e8b0`)
3. **`#63`** (`6cd2c8a2`)
4. **`#61`** (`6b88d192`)
5. **`#65`** (`e69af8a1`)
6. **`#66`** (`d263f91d`, with the trivial 1-hunk `tools/run_phase4b_moe.py` resolution over `#61`)
7. **`#67`** (`2ca9838f`)

## Final Mac M4 Verification (`S2-12` on `origin/main` `3ff68a8`)

| Suite | Passed | Skipped | Failed | Errors | Duration | `check_secrets.sh` (Bash 3.2) |
|---|---:|---:|---:|---:|---:|---|
| **Targeted** (`test_t0_cache.py` + `test_phase4b_moe.py`) | **38** | 0 | **0** | **0** | 42.17s | — |
| **Full 7-PR stack** (`tests/`) | **1,063** | 24 | **4** | **5** | 151.84s | **exit 0** |

- **All 3 `S2-11` failures are now GREEN:** `test_extract_keys_early_exit_parity_and_cache_hit`, `test_real_t0_cold_warm`, and `test_cpu_flash_change_recomputes_exact_uncached_t0`.
- **`0` regressions** remain. The 4 failures + 5 setup errors are exclusively the pre-existing Mac M4 environment baseline (missing MiniLM snapshot, missing `data/wave2_sample`, macOS `ru_maxrss` bytes-vs-KB, `4.7e-7` fp32 diff on arm64).
- All temporary Mac M4 worktrees removed cleanly.
