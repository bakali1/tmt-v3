# Deferred `rima` MX150 (`sm_61`) Verification Queue

`rima` (`b4d8eed4-9b42-497f-94d5-d5512eb65650`) is **OFFLINE** as of Turn-0 (`2026-12-29T16:21Z`).
All tasks requiring MX150 CUDA/Triton verification or `rima` local-branch inspection are queued here so CPU work proceeds at full speed on `Mac M4`, `archlinux`, and `agroaudit` with `0.00 CU` spent.

When `rima` reconnects on a `45m` heartbeat: verify `nvidia-smi`/RAM/disk, then drain entries **sequentially (strictly 1 GPU job at a time via `flock /tmp/rima_mx150.lock`)**.

| ID | Domain | Status | Branch / SHA | Exact Command | Notes |
|---|---|---|---|---|---|
| RIMA-01 | S1 | pending | `origin/main` `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` | `flock /tmp/rima_mx150.lock .venv/bin/python -m pytest -q tests/test_mixed_rank_dispatch.py tests/test_t0_cache.py tests/test_ce_ruler.py tests/test_phase35_upcycle.py tests/test_run_phase3.py` + MX150 CUDA smoke | Combined `#44–#47` CUDA/SDPA/mixed-rank parity & smoke on `sm_61` (CPU gate on Mac M4: `940 passed, 6 failed [env/macOS], 5 errors [missing wave2_sample], 21 skipped`) |
| RIMA-02 | S1 | pending | `origin/main` `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` | `flock /tmp/rima_mx150.lock .venv/bin/python tools/bench_ce_ngram_cache.py && flock /tmp/rima_mx150.lock .venv/bin/python tools/bench_eval_token_reuse.py && flock /tmp/rima_mx150.lock .venv/bin/python tools/bench_mixed_rank_dispatch.py` | `#45` / `#46` MX150 re-check (CPU Mac M4: `ce_ngram_cache` `3.9620x`, `eval_token_reuse` `0.9923x`, `mixed_rank_dispatch` rank0 `0.010889s/step` vs rank2 `0.010904s/step`, loss `5.5580973625183105`) |
| RIMA-03 | S1 | pending | `wip/fix-36-triton-hook-guards` @ `3964e089ddfba9acb3208ad414a2757542764f11` | `flock /tmp/rima_mx150.lock .venv/bin/python -m pytest -v tests/test_fix_36_triton_hook_guards.py tests/test_fix_34_swiglu_hook_guard.py` | Issue `#36` Triton FP32 `_forward_hooks` guard GPU smoke (`frontend.py`, `delta_block.py`; `RMSNorm` unchanged) |
| RIMA-04 | S2 | pending | `origin/main` `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` | `flock /tmp/rima_mx150.lock .venv/bin/python tools/verify_t4.py --cpu-smoke` + MX150 `fp16-amp`+`compile` mixed-rank parity | S2-01a CUDA-1: `_MixedRankBlockExperts` packed path (`experts.py:402-461,558-592`) zero-pads to `max(rank)` when `min(ranks)>=16`; verify `r32_grads_after_s0`/`r16_grads_after_s1` parity vs grouped loop on `sm_61` |
| RIMA-05 | S6 | pending | `rima` local repo | `git branch -vv && git worktree list && git status -sb` (read-only) | Refresh `rima` section of `docs/cleanup_plan_2026-12-29.md` |
