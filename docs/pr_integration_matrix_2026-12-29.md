# Swarm Draft PR Integration Matrix — 2026-12-29 (`S2-17` Final 8-PR Stack)

**Domain:** S2 (`bug-and-slop-hunter`, task `S2-17`)
**Base:** `origin/main` = `3ff68a86ffc682acd41fef19f2c1dc71016c7e23` (`PR #57` already merged into `origin/main`)
**PRs covered (full verified 8-PR stack):** `#64, #62, #63, #61, #65, #66, #67, #74`

## Final Verified Inventory

| PR | Branch | Exact Pushed Head SHA | Files | Status / Notes |
|---:|---|---|---:|---|
| #64 | `wip/fix-36-triton-hook-guards` | `adc680c096bb679aa6727effcd42f426b40b6bcd` | 3 | S1 (`#36`, Triton FP32 `_forward_hooks` guards) |
| #62 | `wip/fix-37-38-39-40-moe-guards` | `d8b8e8b04524f01459cd68cbd899856096398fe2` | 5 | S2 (`#37–#40`, shape-keyed parity + `tests/test_phase4b_moe.py:1418,1421`) |
| #63 | `wip/phase5-package-prep` | `6cd2c8a20202d9bfa61dac12e10cd3367e1a2dfd` | 2 | S1 (Phase 5 `package.py` prep) |
| #61 | `wip/fix-p0-p1-p2-guards` | `6b88d192639c91fff7a609938ae5bf368ac4193d` | 7 | S2 (`#58, #60, #49, #51, #52, #56`, macOS Bash 3.2 `check_secrets.sh`) |
| #65 | `wip/fix-48-50-53-bench` | `e69af8a1648dc2c7ed53445f9737dbbf207d5d92` | 6 | S2 (`#48, #50, #53`, bench `try/finally`, disjoint 2-doc `tests/test_t0_cache.py`) |
| #66 | `wip/fix-59-54-55-slop` | `0f55efc9370a556ffe006f3e5c05f34e560d07e8` | 2 | S2 (`#59, #54, #55` + `--force-hashing` removal + SHA/CLI regression tests) |
| #67 | `wip/swarm-s3-fuzz-evals` | `2ca9838fcc54ab077695dc3b939817b23c2e6af4` | 8 | S3 (fuzzing, mutation hardening, `eval_v2+`) |
| #74 | `wip/fix-w2-p1-sync-corpus-smoke` | `77105d666fe34e8355c1561d7d9918dd54050f2c` | 5 | S2 (`#68–#71` Wave-2 P1 fixes: sync exit, 2-upload corrupt cap + crash window #5, corpus path containment, atomic `smoke_phase3_resume_hub` dir ownership) |

## Pairwise File Overlaps & `git merge-tree --write-tree`

| Pair | Overlapping Files | `git merge-tree` | Notes |
|---|---|---|---|
| `#62 × #63` | `src/tmt3/moe/package.py` | **CLEAN** | Disjoint hunks |
| `#61 × #65` | `src/tmt3/eval/cl_ruler.py`, `src/tmt3/train/tracer.py` | **CLEAN** | Disjoint hunks |
| `#61 × #66` | `tools/run_phase4b_moe.py` | **CONFLICT** | **Sole conflict across all 8 PRs** (trivial 1-hunk adjacent line) |
| `#74 × #61..#67` | *(none)* | **CLEAN** | Zero file overlap with all 7 other Draft PRs |

All remaining pairwise combinations across `#64, #62, #63, #61, #65, #66, #67, #74` have **zero file overlap**.

### Exact `#61 × #66` Merge Recipe (`tools/run_phase4b_moe.py`)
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

1. **`#64`** (`adc680c096bb679aa6727effcd42f426b40b6bcd`)
2. **`#62`** (`d8b8e8b04524f01459cd68cbd899856096398fe2`)
3. **`#63`** (`6cd2c8a20202d9bfa61dac12e10cd3367e1a2dfd`)
4. **`#61`** (`6b88d192639c91fff7a609938ae5bf368ac4193d`)
5. **`#65`** (`e69af8a1648dc2c7ed53445f9737dbbf207d5d92`)
6. **`#66`** (`0f55efc9370a556ffe006f3e5c05f34e560d07e8`, with the trivial 1-hunk `tools/run_phase4b_moe.py` resolution over `#61`)
7. **`#67`** (`2ca9838fcc54ab077695dc3b939817b23c2e6af4`)
8. **`#74`** (`77105d666fe34e8355c1561d7d9918dd54050f2c`, zero overlap with `#61–#67`)

## Cross-Host Verification Summary

- **Issue Verification (`origin/wip/swarm-v1-issue-verify` @ `5efcf12d`):** **`21/21 FIX_VERIFIED`** (`4/4` on `#74`, `0 FIX_INCOMPLETE`, `0 FP`).
- **MX150 GPU / Triton (`origin/wip/swarm-s1-backlog` @ `a8caa803`, `S1-RIMA-STACK8`):** 8-PR stack on MX150 `sm_61` + Triton `3.3.1` — **`202 passed in 571.91s, 0 fail`**, peak **`92 MiB`**.
- **Mac M4 Full 7-PR Stack (`S2-12` on `3ff68a86`):** targeted `test_t0_cache.py` + `test_phase4b_moe.py` **`38/38 passed`** (`42.17s`); full suite **`1,063 passed, 24 skipped, 4 baseline env fails, 5 wave2_sample errors`** (`151.84s`), **`0` regressions**, stock macOS Bash 3.2 `bash tools/check_secrets.sh` **`exit 0`**.
- **Wave-2 P1 Targeted Suite (`S2-16` on `archlinux`, PR `#74` @ `77105d66`):** `tests/test_w2_p1_sync_corpus_smoke.py` + `tests/test_sync.py` + `tests/test_corpus.py` **`57/57 passed`**, `bash tools/check_secrets.sh` **`exit 0`**.
