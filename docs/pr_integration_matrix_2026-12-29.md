# Swarm Draft PR Integration Matrix — 2026-12-29 (`S2-11` Final)

**Domain:** S2 (`bug-and-slop-hunter`, task `S2-11`)
**Baseline:** `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` (note: current `origin/main` already includes `#57` `319dd005`)
**PRs covered (V1-R3 `17/17 FIX_VERIFIED` heads):** `#64, #62, #63, #61, #65, #66, #67` + independent `#57`

## Final Inventory

| PR | Branch | Verified Head SHA | Files | Notes |
|---:|---|---|---:|---|
| #64 | `wip/fix-36-triton-hook-guards` | `adc680c0` | 3 | S1 (`#36`, `[NEEDS rima MX150 SMOKE]`; pushed `origin/` PR head — local unpushed `archlinux` ref `3964e089` diverges by 1 test line) |
| #62 | `wip/fix-37-38-39-40-moe-guards` | `e803f4a26171f8aeb0de3f3cb05d68a6aaa98e4d` | 4 | S2 (`#37–#40`, `V1-R3` verified) |
| #63 | `wip/phase5-package-prep` | `6cd2c8a2` | 2 | S1 (Phase 5 `package.py` prep) |
| #61 | `wip/fix-p0-p1-p2-guards` | `6b88d192` | 7 | S2 (`#58, #60, #49, #51, #52, #56`, Bash 3.2 `check_secrets.sh`) |
| #65 | `wip/fix-48-50-53-bench` | `79f0015da9c2fc390d50a2813ac09ffd92faa722` | 5 | S2 (`#48, #50, #53` + bench `try/finally`, `V1-R3` verified) |
| #66 | `wip/fix-59-54-55-slop` | `d263f91dc9de2e5a6a2d6d879b3d4f0c87ca5162` | 2 | S2 (`#59, #54, #55` + `--force-hashing` removal, `V1-R3` verified) |
| #67 | `wip/swarm-s3-fuzz-evals` | `2ca9838fcc54ab077695dc3b939817b23c2e6af4` | 8 | S3 (fuzzing, mutation hardening, `eval_v2+`) |
| #57 | `wip/b2-proto-n-experts` | `319dd005` | 2 vs `90d1e1b` (0 vs `origin/main`) | Already an ancestor of current `origin/main` |

## Pairwise File Overlaps & `git merge-tree`

| Pair | Overlapping Files | `git merge-tree` | Notes |
|---|---|---|---|
| `#62 × #63` | `src/tmt3/moe/package.py` | **CLEAN** | Disjoint hunks |
| `#61 × #65` | `src/tmt3/eval/cl_ruler.py`, `src/tmt3/train/tracer.py` | **CLEAN** | Disjoint hunks |
| `#61 × #66` | `tools/run_phase4b_moe.py` | **CONFLICT** | **Sole conflict across all 8 PRs** — trivial 1-hunk adjacent line |
| `#57 × #61` | `tools/run_phase35_upcycle.py` (when branching from `90d1e1b`) | **CLEAN** | `#57` already in current `origin/main` |

All other pairwise combinations across `#64, #62, #63, #61, #65, #66, #67, #57` have **zero file overlap**.

### Exact `#61 × #66` Resolution (`tools/run_phase4b_moe.py`)
Keep `#61`'s `try/finally` around `stack.restore_unselected(optimizer)` and `#66`'s `completed_step_indices.append(int(local_step))` immediately after `finally:`:
```python
        try:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        finally:
            stack.restore_unselected(optimizer)
        completed_step_indices.append(int(local_step))
```

## Recommended Merge Order

1. **`#64`** (`adc680c0`) — disjoint core Triton hook guards
2. **`#62`** (`e803f4a2`) — MoE/router/package safety guards *(update `tests/test_phase4b_moe.py:1418,1421` key to `(id(model), 1, (4, 32))`)*
3. **`#63`** (`6cd2c8a2`) — clean over `#62` (`package.py`)
4. **`#61`** (`6b88d192`) — P0/P1/P2 guards + macOS Bash 3.2 `check_secrets.sh`
5. **`#65`** (`79f0015d`) — clean over `#61` (`cl_ruler.py`, `tracer.py`)
6. **`#66`** (`d263f91d`) — rebase over `#61` with the 1-hunk `tools/run_phase4b_moe.py` resolution above
7. **`#67`** (`2ca9838f`) — zero file overlap with `#61–#66`
8. **`#57`** (`319dd005`) — already merged in current `origin/main` (clean over `#61` if starting from `90d1e1b`)

## Mac M4 Full `pytest` & Bash 3.2 `check_secrets.sh` Results (`S2-11`)

| Stack | Passed | Skipped | Failed | Errors | Duration | `check_secrets.sh` (Bash 3.2) |
|---|---:|---:|---:|---:|---:|---|
| **7-PR stack** (`#64→#62→#63→#61→#65→#66→#67` on `90d1e1b`) | **1,029** | 21 | 7 | 5 | 93.00s | **exit 0** |
| **8-PR stack** (7-PR stack + `#57` `319dd005`) | **1,076** | 21 | 7 | 5 | 101.98s | **exit 0** |

`#57` added **+47 passing tests** (`2 files changed, 304 insertions(+), 3 deletions(-)`). All temporary Mac M4 worktrees were removed cleanly.

### Failure Classification (Identical Across 7-PR and 8-PR Stacks)

- **Mac M4 environment baseline (4 failed + 5 errors — pre-existing, not regressions):**
  - `tests/test_1a_harness.py::test_select_embedder_minilm_is_locked_or_a_clean_torch_error` (missing MiniLM snapshot)
  - `tests/test_4m_life.py::test_cli_dry_run_writes_the_artefact` + 5 setup errors in `tests/test_4m_life.py` (missing `data/wave2_sample`)
  - `tests/test_contamination.py::test_performance_and_memory_gate` (macOS `ru_maxrss` bytes vs KB)
  - `tests/test_pretrain.py::test_grad_accum_one_is_identical_to_pre_change_and_default` (`4.7e-7` fp32 diff on arm64)
- **Actionable follow-ups surfaced by `S2-11` (3 failures — fix before merging):**
  1. `tests/test_phase4b_moe.py::test_extract_keys_early_exit_parity_and_cache_hit` (`:1418,1421`): test still indexes `stack._early_exit_parity[(id(model), 1)]` after `#62` (`e803f4a`) keyed the dict on `(id(model), int(layer), tuple(int(d) for d in ids.shape))`.
  2. `tests/test_t0_cache.py::test_real_t0_cold_warm` and `tests/test_t0_cache.py::test_cpu_flash_change_recomputes_exact_uncached_t0`: passed in earlier `S2-07` stack before `#62` `e803f4a` / `#65` `79f0015` / `#66` `d263f91` / `#67` `2ca9838`; investigate before merge.
