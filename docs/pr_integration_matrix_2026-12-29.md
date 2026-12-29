# Swarm Draft PR Integration Matrix — 2026-12-29

**Domain:** S2 (`bug-and-slop-hunter`, task `S2-07`)
**Base:** `origin/main` = `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2`
**PRs covered:** `#61, #62, #63, #64, #65, #66` (+ read-only check against `#57`)

## Inventory

| PR | Branch | Head SHA | Files | Status |
|---:|---|---|---:|---|
| #57 | `wip/b2-proto-n-experts` | `319dd005` | 2 | Draft (read-only check) |
| #61 | `wip/fix-p0-p1-p2-guards` | `6b88d192` | 7 | Draft (`S2-03b`, APPROVE) |
| #62 | `wip/fix-37-38-39-40-moe-guards` | `8680386e` | 4 | Draft (`S2-03a`, APPROVE) |
| #63 | `wip/phase5-package-prep` | `6cd2c8a2` | 2 | Draft (S1) |
| #64 | `wip/fix-36-triton-hook-guards` | `adc680c0` | 3 | Draft (S1, `[NEEDS rima MX150 SMOKE]`) |
| #65 | `wip/fix-48-50-53-bench` | `a84d584c` | 5 | Draft (`S2-04`, APPROVE) |
| #66 | `wip/fix-59-54-55-slop` | `e24d5f0e` | 2 | Draft (`S2-05`, fixed + re-verified) |

## Pairwise File Overlaps & `git merge-tree`

| Pair | Overlapping Files | `git merge-tree` | Notes |
|---|---|---|---|
| `#57 × #61` | `tools/run_phase35_upcycle.py` | **CLEAN** | Disjoint hunks |
| `#61 × #65` | `src/tmt3/eval/cl_ruler.py`, `src/tmt3/train/tracer.py` | **CLEAN** | Disjoint hunks |
| `#62 × #63` | `src/tmt3/moe/package.py` | **CLEAN** | Disjoint hunks |
| `#61 × #66` | `tools/run_phase4b_moe.py` | **CONFLICT** | Trivial 1-line adjacent hunk: `#61` moves `stack.restore_unselected(optimizer)` into `finally:`; `#66` appends `completed_step_indices.append(int(local_step))` right after it. Keep both! |

All other pairwise combinations have **zero file overlap**.

## Recommended Merge Order

1. **`#64`** (`wip/fix-36-triton-hook-guards`) — disjoint core Triton guards
2. **`#62`** (`wip/fix-37-38-39-40-moe-guards`) — MoE/router/package safety guards
3. **`#63`** (`wip/phase5-package-prep`) — merges cleanly over `#62` (`package.py`)
4. **`#61`** (`wip/fix-p0-p1-p2-guards`) — P0/P1/P2 guards + Bash 3.2 `check_secrets.sh`
5. **`#65`** (`wip/fix-48-50-53-bench`) — merges cleanly over `#61` (`cl_ruler.py`, `tracer.py`)
6. **`#66`** (`wip/fix-59-54-55-slop`) — rebase onto `#61` with the trivial 1-line `tools/run_phase4b_moe.py` resolution (keep `try/finally` around `restore_unselected` and `completed_step_indices.append(int(local_step))` after `finally:`)
7. **`#57`** (`wip/b2-proto-n-experts`, optional/independent) — merges cleanly over `#61`

## Test Verification

- **Stacked merge (`#64 → #62 → #63 → #61 → #65 → #66` + `#57`) on `archlinux` (pure-Python subset):** **118/118 passed** (`test_s2_p0_p1_p2_guards`, `test_s2_04_eval_bench`, `test_s2_05_phase4b_integrity`, `test_ce_ruler`, `test_cl_ruler`, `test_config`). Worktree removed cleanly.
- **PR `#61` full `Mac M4` `pytest` (`6b88d192`, `S2-06`):** **947 passed, 21 skipped, 4 failed, 5 errors** in 86.6s (0 regressions; Mac env only). `bash tools/check_secrets.sh` on macOS Bash 3.2: **exit 0**.
- **PR `#65` full `Mac M4` `pytest` (`a84d584c`, `S2-07`):** **1,026 passed, 14 skipped, 6 failed, 5 errors** in 111.2s (0 regressions: 4 Mac env failures + 2 `check_secrets.sh` Bash 3.2 failures fixed by `#61`, 5 missing `data/wave2_sample` errors).
- **PR `#66` full `Mac M4` `pytest` (`e24d5f0e`, `S2-07`):** **1,026 passed, 14 skipped, 6 failed, 5 errors** in 99.4s (0 regressions: same 4 Mac env + 2 `check_secrets.sh` Bash 3.2 + 5 missing `data/wave2_sample`).
- **Combined stacked tree (`#64 → #62 → #63 → #61 → #65 → #66`) full `Mac M4` `pytest` (`S2-07`):** **1,080 passed, 14 skipped, 4 failed, 5 errors** in 105.4s (**0 regressions**; both `check_secrets` tests pass once `#61` is in stack!). `bash tools/check_secrets.sh` on macOS Bash 3.2: **exit 0**. Temporary worktree removed cleanly.
